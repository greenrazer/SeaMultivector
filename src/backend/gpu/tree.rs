//! The tree kernel, which runs the tree form of a product plan: output leaves, their leaf-pair
//! tasks, and the 6D leaf plans the tasks run, compiled as the cases of one `switch` in a shader
//! per signature.
//!
//! A workgroup takes [`TILE`] elements and a staging group, copies the input leaves the group reads
//! into workgroup memory, and each of its [`ROWS`] rows takes output leaves in turn: it keeps the
//! leaf's sums in registers, walks the leaf's tasks, and writes each output once. Tasks are read
//! 32 per load and handed out with `subgroupShuffle` when the adapter runs 32-wide subgroups, and
//! one at a time with the next one prefetched otherwise.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::shaders::{self, ROWS, TILE, WORKGROUP};
use super::staged::{self, Inputs, Reduction};
use crate::plan::{LeafPlan, LeafPlanKey, TreePlan};

/// The most leaf plans one shader holds: a task names its leaf plan with 10 bits.
pub(super) const MAX_LEAF_PLANS: usize = 1 << 10;

/// The leaf plans of one signature, numbered in the order the backend meets them. Numbers never
/// change, so a tree plan's buffer stays valid when the library grows.
#[derive(Debug, Default)]
pub(super) struct Library {
    pub(super) plans: Vec<LeafPlan>,
    ids: HashMap<LeafPlanKey, u32>,
}

impl Library {
    /// Whether the leaf plans of all of `plans` fit together within [`MAX_LEAF_PLANS`].
    pub(super) fn fits<'plans>(&self, plans: impl IntoIterator<Item = &'plans TreePlan>) -> bool {
        let missing: HashSet<LeafPlanKey> = plans
            .into_iter()
            .flat_map(|plan| &plan.leaf_plans)
            .map(|p| p.key)
            .filter(|key| !self.ids.contains_key(key))
            .collect();
        self.plans.len() + missing.len() <= MAX_LEAF_PLANS
    }

    /// The library numbers of a tree plan's leaf plans, adding the ones the library lacks; `None`
    /// if the library would pass [`MAX_LEAF_PLANS`].
    pub(super) fn ids(&mut self, plan: &TreePlan) -> Option<Vec<u32>> {
        let missing = plan
            .leaf_plans
            .iter()
            .filter(|p| !self.ids.contains_key(&p.key))
            .count();
        if self.plans.len() + missing > MAX_LEAF_PLANS {
            return None;
        }
        Some(
            plan.leaf_plans
                .iter()
                .map(|p| {
                    *self.ids.entry(p.key).or_insert_with(|| {
                        self.plans.push(p.clone());
                        self.plans.len() as u32 - 1
                    })
                })
                .collect(),
        )
    }
}

/// A unit of work of the tree kernel: an output leaf, or a piece of one whose input leaves do not
/// fit the budget together.
#[derive(Debug, Clone)]
struct Unit {
    /// The first output plane, or the first partial row.
    dest: u32,
    partial: bool,
    count: u32,
    /// The unit's tasks are `plan.tasks[start..end]`, the first `one_blade` of them one-blade
    /// pairs.
    start: u32,
    end: u32,
    one_blade: u32,
    inputs: Inputs,
}

/// A tree plan laid out for the tree kernel.
#[derive(Debug, Clone)]
pub(super) struct TreeLayout {
    pub(super) words: Vec<u32>,
    pub(super) groups: u32,
    /// The most planes one group stages.
    pub(super) staged: u32,
    pub(super) partial_rows: u32,
    pub(super) reductions: Vec<Reduction>,
}

/// The input planes of an input leaf: its first slot and blade count.
fn planes((first, count): (u32, u32)) -> impl Iterator<Item = u32> {
    first..first + count
}

/// The input leaves a run of tasks reads.
fn task_inputs(plan: &TreePlan, start: u32, end: u32) -> (Vec<u32>, Vec<u32>) {
    let mut lhs: Vec<u32> = Vec::new();
    let mut rhs: Vec<u32> = Vec::new();
    for task in &plan.tasks[start as usize..end as usize] {
        lhs.push(task.lhs_leaf);
        rhs.push(task.rhs_leaf);
    }
    lhs.sort_unstable();
    lhs.dedup();
    rhs.sort_unstable();
    rhs.dedup();
    (lhs, rhs)
}

/// The planes of input leaves.
fn leaf_planes(plan: &TreePlan, lhs: &[u32], rhs: &[u32]) -> Inputs {
    Inputs {
        a: lhs
            .iter()
            .flat_map(|&k| planes(plan.lhs_leaves[k as usize]))
            .collect(),
        b: rhs
            .iter()
            .flat_map(|&k| planes(plan.rhs_leaves[k as usize]))
            .collect(),
    }
}

/// The buffer of the tree kernel, in `u32` words:
///
/// * `[0..5]`: output planes, then the word offsets of the groups, the records and the tasks, and
///   the index of the last task word;
/// * six per group: first foot word, `a` planes, `b` planes, first and end record, 0;
/// * the foot, the planes each group stages;
/// * three per record, and a closing one: first output plane (or partial row), first task with
///   `(outputs - 1) << 24` and `partial << 31`, and the first general task, after the one-blade
///   pairs; a record's tasks end where the next record's begin;
/// * one word per task: the local slots of its two leaves, `lhs | rhs << 10`, its sign at bit 20,
///   its involution at bit 21 and its leaf plan's library number from bit 22.
///
/// Within a group, records keep the order of their output leaves and are dealt to the rows in
/// turn. Sorting them by descending task count measured slower on an RTX 3090: 116 against 121
/// M/s for 18D bivector × vector, 21.1 against 21.9 M/s for bivector × bivector.
pub(super) fn layout(plan: &TreePlan, ids: &[u32], outputs: u32, budget: u32) -> TreeLayout {
    let mut units = Vec::with_capacity(plan.leaves.len());
    let mut reductions = Vec::new();
    let mut partial_rows = 0;
    for leaf in &plan.leaves {
        let (lhs, rhs) = task_inputs(plan, leaf.start, leaf.end);
        let inputs = leaf_planes(plan, &lhs, &rhs);
        let general = leaf.start + leaf.one_blade;
        if inputs.a.len() + inputs.b.len() <= budget as usize {
            units.push(Unit {
                dest: leaf.first,
                partial: false,
                count: leaf.count,
                start: leaf.start,
                end: leaf.end,
                one_blade: leaf.one_blade,
                inputs,
            });
            continue;
        }
        // Split-K: cut the leaf's tasks into pieces whose input leaves fit, each writing partial
        // sums of every output of the leaf.
        let first_row = partial_rows;
        let mut pieces = 0;
        let mut start = leaf.start;
        while start < leaf.end {
            let mut end = start + 1;
            while end < leaf.end {
                let (l, r) = task_inputs(plan, start, end + 1);
                let staged = leaf_planes(plan, &l, &r);
                if staged.a.len() + staged.b.len() > budget as usize {
                    break;
                }
                end += 1;
            }
            let (l, r) = task_inputs(plan, start, end);
            units.push(Unit {
                dest: partial_rows,
                partial: true,
                count: leaf.count,
                start,
                end,
                one_blade: general.clamp(start, end) - start,
                inputs: leaf_planes(plan, &l, &r),
            });
            partial_rows += leaf.count;
            pieces += 1;
            start = end;
        }
        for k in 0..leaf.count {
            reductions.push(Reduction {
                output: leaf.first + k,
                first_row: first_row + k,
                pieces,
                stride: leaf.count,
            });
        }
    }
    let inputs: Vec<Inputs> = units.iter().map(|u| u.inputs.clone()).collect();
    let groups = staged::group(&inputs, budget);

    let header = 5;
    let groups_at = header;
    let foot_at = groups_at + 6 * groups.len();
    let foot_len: usize = groups.iter().map(|(_, i)| i.a.len() + i.b.len()).sum();
    let records_at = foot_at + foot_len;
    let tasks_at = records_at + 3 * (units.len() + 1);
    let mut words = vec![0_u32; tasks_at];
    words[0] = outputs;
    words[1] = groups_at as u32;
    words[2] = records_at as u32;
    words[3] = tasks_at as u32;
    let mut foot = foot_at;
    let mut record = 0;
    let mut tasks = Vec::with_capacity(plan.tasks.len());
    for (g, (range, planes)) in groups.iter().enumerate() {
        let local_a: HashMap<u32, u32> = planes
            .a
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u32))
            .collect();
        let offset = planes.a.len() as u32;
        let local_b: HashMap<u32, u32> = planes
            .b
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, offset + i as u32))
            .collect();
        let at = groups_at + 6 * g;
        words[at] = foot as u32;
        words[at + 1] = planes.a.len() as u32;
        words[at + 2] = planes.b.len() as u32;
        words[at + 3] = record;
        for &p in planes.a.iter().chain(&planes.b) {
            words[foot] = p;
            foot += 1;
        }
        for unit in &units[range.clone()] {
            let r = records_at + 3 * record as usize;
            words[r] = unit.dest;
            words[r + 1] =
                tasks.len() as u32 | (unit.count - 1) << 24 | u32::from(unit.partial) << 31;
            words[r + 2] = (tasks.len() as u32) + unit.one_blade;
            for task in &plan.tasks[unit.start as usize..unit.end as usize] {
                let (a_first, _) = plan.lhs_leaves[task.lhs_leaf as usize];
                let (b_first, _) = plan.rhs_leaves[task.rhs_leaf as usize];
                tasks.push(
                    local_a[&a_first]
                        | local_b[&b_first] << 10
                        | u32::from(task.negative) << 20
                        | u32::from(task.involute) << 21
                        | ids[task.plan as usize] << 22,
                );
            }
            record += 1;
        }
        words[at + 4] = record;
    }
    // The closing record: where the last record's tasks end.
    let r = records_at + 3 * record as usize;
    words[r + 1] = tasks.len() as u32;
    words[4] = tasks.len().saturating_sub(1) as u32;
    words.extend(tasks);
    TreeLayout {
        words,
        groups: groups.len() as u32,
        staged: groups
            .iter()
            .map(|(_, i)| (i.a.len() + i.b.len()) as u32)
            .max()
            .unwrap_or(0),
        partial_rows,
        reductions,
    }
}

/// The tree kernel for a signature's leaf-plan library, for plans that stage at most `budget`
/// planes per element, with or without subgroup loads.
pub(super) fn shader(library: &[LeafPlan], budget: u32, subgroups: bool) -> String {
    let sums = library
        .iter()
        .flat_map(|p| p.entries.iter().map(|e| u32::from(e.output) + 1))
        .max()
        .unwrap_or(1);
    let staged = budget * TILE;
    let copies = budget.div_ceil(ROWS);
    let mut s = String::new();
    // naga rejects `enable subgroups;`: the device feature turns the builtins on.
    s.push_str(&bindings_u32());
    let _ = writeln!(
        s,
        "@group(0) @binding(4) var<storage, read_write> part: array<f32>;"
    );
    let _ = writeln!(s, "var<workgroup> s: array<f32, {staged}>;");
    let builtins = if subgroups {
        ", @builtin(subgroup_invocation_id) sl: u32"
    } else {
        ""
    };
    let _ = write!(
        s,
        "@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) t: u32{builtins}) {{
    let n = arrayLength(&o) / plan[0];
    let lane = t % {TILE}u;
    let row = t / {TILE}u;
    let i = (wg.x + wg.z * groups.x) * {TILE}u + lane;
    let src = min(i, n - 1u);
    let g = plan[1] + 6u * wg.y;
    let foot = plan[g];
    let la = plan[g + 1u];
    let staged = la + plan[g + 2u];
    for (var q = 0u; q < {copies}u; q++) {{
        let p = q * {ROWS}u + row;
        if (p < la) {{
            s[p * {TILE}u + lane] = a[plan[foot + p] * n + src];
        }} else if (p < staged) {{
            s[p * {TILE}u + lane] = b[plan[foot + p] * n + src];
        }}
    }}
    workgroupBarrier();
    let store = i < n;
    let tasks = plan[3];
    let last = tasks + plan[4];
    for (var l = plan[g + 3u] + row; l < plan[g + 4u]; l += {ROWS}u) {{
        let r = plan[2] + 3u * l;
        let dest = plan[r];
        let head = plan[r + 1u];
        let start = tasks + (head & 0xffffffu);
        let general = tasks + plan[r + 2u];
        let end = tasks + (plan[r + 4u] & 0xffffffu);
        let count = ((head >> 24u) & 63u) + 1u;
"
    );
    for k in 0..sums {
        let _ = writeln!(s, "        var acc{k} = 0.0;");
    }
    // One-blade pairs: one signed product into the leaf's first output each.
    let one_blade = format!(
        "                let x = s[(w & 1023u) * {TILE}u + lane] * s[((w >> 10u) & 1023u) * {TILE}u + lane];
                acc0 += select(x, -x, (w & 0x100000u) != 0u);
"
    );
    let mut body = format!(
        "                let ab = (w & 1023u) * {TILE}u + lane;
                let bb = ((w >> 10u) & 1023u) * {TILE}u + lane;
                let s0 = select(1.0, -1.0, (w & 0x100000u) != 0u);
                let s1 = select(s0, -s0, (w & 0x200000u) != 0u);
                let n0 = -s0;
                let n1 = -s1;
                switch (w >> 22u) {{
"
    );
    for (id, plan) in library.iter().enumerate() {
        let _ = writeln!(body, "                    case {id}u: {{");
        for e in &plan.entries {
            let factor = match (e.negative, e.rhs_odd) {
                (false, false) => "s0",
                (false, true) => "s1",
                (true, false) => "n0",
                (true, true) => "n1",
            };
            let _ = writeln!(
                body,
                "                        acc{o} = fma(s[ab + {a}u] * {factor}, s[bb + {b}u], acc{o});",
                o = e.output,
                a = u32::from(e.lhs) * TILE,
                b = u32::from(e.rhs) * TILE,
            );
        }
        body.push_str("                    }\n");
    }
    body.push_str("                    default: {}\n                }\n");
    if subgroups {
        // Each lane loads one task of 32, and the row hands them out in turn. The leaf's bounds
        // are the same for every lane of the row, so every lane takes part in each shuffle.
        let _ = write!(
            s,
            "        for (var base = start; base < general; base += {TILE}u) {{
            let mine = plan[min(base + sl, last)];
            for (var j = 0u; j < min({TILE}u, general - base); j++) {{
                let w = subgroupShuffle(mine, j);
{one_blade}            }}
        }}
        for (var base = general; base < end; base += {TILE}u) {{
            let mine = plan[min(base + sl, last)];
            for (var j = 0u; j < min({TILE}u, end - base); j++) {{
                let w = subgroupShuffle(mine, j);
{body}            }}
        }}
"
        );
    } else {
        let _ = write!(
            s,
            "        for (var j = start; j < general; j++) {{
            let w = plan[j];
{one_blade}        }}
        var next = plan[min(general, last)];
        for (var j = general; j < end; j++) {{
            let w = next;
            next = plan[min(j + 1u, last)];
{body}        }}
"
        );
    }
    s.push_str("        if (store) {\n            if ((head >> 31u) != 0u) {\n");
    for k in 0..sums {
        let _ = writeln!(
            s,
            "                if (count > {k}u) {{ part[(dest + {k}u) * n + i] = acc{k}; }}"
        );
    }
    s.push_str("            } else {\n");
    for k in 0..sums {
        let _ = writeln!(
            s,
            "                if (count > {k}u) {{ o[(dest + {k}u) * n + i] = acc{k}; }}"
        );
    }
    s.push_str("            }\n        }\n    }\n}\n");
    s
}

/// The bindings of the tree kernel, whose plan is an array of `u32`.
fn bindings_u32() -> String {
    let mut s = shaders::bindings(/* with_plan= */ false);
    s.push_str("@group(0) @binding(3) var<storage, read> plan: array<u32>;\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blade::sealed::Sealed;
    use crate::blade::{BladeIndex, BladeSet, BladeTree, Grades};
    use crate::plan::{ENTRY_CAP, Op};

    fn bivectors() -> BladeTree<18> {
        BladeTree::from_sorted(
            (0..1 << 18_u32)
                .filter(|b: &u32| b.count_ones() == 2)
                .map(BladeIndex::new),
        )
    }

    /// Every task and output of a tree plan appears once in its layout, at every budget, and a
    /// small budget splits the leaves that read the most.
    #[test]
    fn layouts_hold_every_task_once() {
        let b = bivectors();
        let plan =
            TreePlan::build(Op::Geometric, Grades::ALL, [17, 1, 0], &b, &b, ENTRY_CAP).unwrap();
        let ids: Vec<u32> = (0..plan.leaf_plans.len() as u32).collect();
        let outputs = plan.leaves.iter().map(|l| l.count).sum();
        for budget in [128, 256, 384] {
            let layout = layout(&plan, &ids, outputs, budget);
            let words = &layout.words;
            let tasks = words.len() - words[3] as usize;
            assert_eq!(tasks, plan.tasks.len(), "budget {budget}");
            let split = layout.reductions.len();
            assert_eq!(split > 0, budget < 306, "budget {budget}: split outputs");
            // Groups stage at most the budget and cover the records in order, once each.
            let mut next = 0;
            for g in 0..layout.groups as usize {
                let at = words[1] as usize + 6 * g;
                assert!(
                    words[at + 1] + words[at + 2] <= budget,
                    "budget {budget}: group {g}"
                );
                assert_eq!(
                    words[at + 3],
                    next,
                    "budget {budget}: group {g} starts in order"
                );
                next = words[at + 4];
            }
            let records = (words[3] - words[2]) / 3 - 1;
            assert_eq!(next, records, "budget {budget}: every record in a group");
            // Every output leaf is written once: its whole outputs, or reduced from pieces.
            let written: u32 = (0..records as usize)
                .map(|r| words[words[2] as usize + 3 * r + 1])
                .filter(|head| head >> 31 == 0)
                .map(|head| (head >> 24 & 63) + 1)
                .sum();
            assert_eq!(written + split as u32, outputs, "budget {budget}: outputs");
        }
    }

    #[test]
    fn libraries_number_leaf_plans_once() {
        let b = bivectors();
        let plan =
            TreePlan::build(Op::Geometric, Grades::ALL, [17, 1, 0], &b, &b, ENTRY_CAP).unwrap();
        let mut library = Library::default();
        let first = library.ids(&plan).unwrap();
        assert_eq!(library.plans.len(), plan.leaf_plans.len());
        assert_eq!(library.ids(&plan).unwrap(), first);
        let source = shader(&library.plans, 384, /* subgroups= */ true);
        assert!(source.contains("case 13u"));
        assert!(!b.is_empty());
    }
}
