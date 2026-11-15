//! The staged interpreter, which runs any flat plan from a buffer, and the staging groups and
//! split sums it shares with the tree kernel.
//!
//! A workgroup takes [`TILE`] elements, one per lane, and copies the input planes its outputs read
//! into workgroup memory once; its [`ROWS`] rows then sum their outputs from there. When a plan's
//! inputs do not fit, its outputs are cut into groups whose inputs do, one group per workgroup
//! along the second dispatch dimension. An output whose inputs alone do not fit is cut by input
//! into pieces that write partial sums, which a second pass adds up.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::Range;

use super::shaders::{self, ROWS, TILE, WORKGROUP};
use crate::blade::BladeSet;
use crate::plan::{PlanEntry, PlanTerm, ProductPlan, SandwichPlan, Slot, ValueMatrix};

/// Where a unit of work writes its sums: output planes, or rows of the partial-sum buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Dest {
    Output(u32),
    Partial(u32),
}

/// A split output: its output plane is the sum of `pieces` partial rows from `first_row`, `stride`
/// rows apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Reduction {
    pub(super) output: u32,
    pub(super) first_row: u32,
    pub(super) pieces: u32,
    pub(super) stride: u32,
}

/// The input planes a unit of work reads: of the left operand (or versor) and of the right.
#[derive(Debug, Clone, Default)]
pub(super) struct Inputs {
    pub(super) a: Vec<u32>,
    pub(super) b: Vec<u32>,
}

impl Inputs {
    fn len(&self) -> usize {
        self.a.len() + self.b.len()
    }
}

/// Groups units of work in order while their inputs fit `budget` planes together. A unit whose
/// inputs alone pass the budget must have been split already. Returns each group's units as a
/// range, with its sorted input planes.
pub(super) fn group(units: &[Inputs], budget: u32) -> Vec<(Range<usize>, Inputs)> {
    let mut groups = Vec::new();
    let mut start = 0;
    let mut a: Vec<u32> = Vec::new();
    let mut b: Vec<u32> = Vec::new();
    let merged = |into: &[u32], from: &[u32]| {
        let mut out: Vec<u32> = into.iter().chain(from).copied().collect();
        out.sort_unstable();
        out.dedup();
        out
    };
    for (k, unit) in units.iter().enumerate() {
        let (na, nb) = (merged(&a, &unit.a), merged(&b, &unit.b));
        if k > start && (na.len() + nb.len()) as u32 > budget {
            groups.push((start..k, Inputs { a, b }));
            start = k;
            a = merged(&[], &unit.a);
            b = merged(&[], &unit.b);
        } else {
            (a, b) = (na, nb);
        }
    }
    if start < units.len() {
        groups.push((start..units.len(), Inputs { a, b }));
    }
    groups
}

/// The unique planes of `planes`, sorted.
fn unique(planes: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut out: Vec<u32> = planes.collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// One term of a flat plan as the interpreter reads it: planes of `a` (and a second one for a
/// sandwich) and of `b`, and its sign or coefficient bits (a matrix's `f32` coefficient).
#[derive(Debug, Clone, Copy)]
pub(super) struct FlatTerm {
    a: u32,
    b: u32,
    second: u32,
    code: u32,
}

/// What kind of terms a flat plan has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    /// `± a[lhs] b[rhs]`: a word is `lhs | rhs << 15 | negative << 31`.
    Product,
    /// `c m[first] x[operand] m[second]`: a word is
    /// `first | operand << 10 | second << 20 | negative << 30 | doubled << 31`.
    Sandwich,
    /// `c x[slot]`, a matrix row's entry with the other operand fixed: two words, the slot and
    /// the bits of `c`.
    Matrix,
}

/// The terms of each output of a product plan.
pub(super) fn product_terms<B: BladeSet>(plan: &ProductPlan<B>) -> Vec<Vec<FlatTerm>> {
    plan.outputs()
        .map(|entries| {
            entries
                .iter()
                .map(|e| FlatTerm {
                    a: e.lhs().index() as u32,
                    b: e.rhs().index() as u32,
                    second: 0,
                    code: u32::from(e.negative()),
                })
                .collect()
        })
        .collect()
}

/// The terms of each output of a sandwich plan.
pub(super) fn sandwich_terms<B: BladeSet>(plan: &SandwichPlan<B>) -> Vec<Vec<FlatTerm>> {
    plan.outputs()
        .map(|terms| {
            terms
                .iter()
                .map(|t| FlatTerm {
                    a: t.first().index() as u32,
                    b: t.operand().index() as u32,
                    second: t.second().index() as u32,
                    code: u32::from(t.coefficient() < 0)
                        | u32::from(t.coefficient().abs() == 2) << 1,
                })
                .collect()
        })
        .collect()
}

/// The terms of each row of a matrix.
pub(super) fn matrix_terms<B: BladeSet>(matrix: &ValueMatrix<f32, B>) -> Vec<Vec<FlatTerm>> {
    matrix
        .rows()
        .map(|row| {
            row.iter()
                .map(|&(slot, c)| FlatTerm {
                    a: 0,
                    b: slot,
                    second: 0,
                    code: c.to_bits(),
                })
                .collect()
        })
        .collect()
}

/// The planes a term reads.
fn term_inputs(kind: Kind, terms: &[FlatTerm]) -> Inputs {
    let a = terms.iter().map(|t| t.a);
    let a = match kind {
        Kind::Product => unique(a),
        Kind::Sandwich => unique(a.chain(terms.iter().map(|t| t.second))),
        Kind::Matrix => Vec::new(),
    };
    Inputs {
        a,
        b: unique(terms.iter().map(|t| t.b)),
    }
}

/// A plan laid out for a staged kernel: its buffer, its dispatch's group count, and the partial
/// rows and reductions of its split outputs.
#[derive(Debug, Clone)]
pub(super) struct Layout {
    pub(super) words: Vec<[u32; 4]>,
    pub(super) groups: u32,
    /// The most planes one group stages.
    pub(super) staged: u32,
    pub(super) partial_rows: u32,
    pub(super) reductions: Vec<Reduction>,
}

/// Cuts the terms of an output whose inputs pass `budget` into pieces whose inputs fit.
fn split(kind: Kind, terms: &[FlatTerm], budget: u32) -> Vec<Range<usize>> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < terms.len() {
        let mut end = start + 1;
        while end < terms.len() && term_inputs(kind, &terms[start..=end]).len() as u32 <= budget {
            end += 1;
        }
        pieces.push(start..end);
        start = end;
    }
    pieces
}

/// The buffer of the staged interpreter for a flat plan's outputs, in `vec4<u32>` units:
///
/// * `[0]`: `(outputs, groups, partial rows, 0)`;
/// * three per group: `(first foot word, a planes, b planes, row 0's first record)`, then the
///   first record of rows 1 to 8, the last being the group's end;
/// * one record per unit of work, `(destination plane, first word, end word, partial)`;
/// * the foot: the planes each group stages, `a`'s then `b`'s;
/// * the words, each unit's starting on a whole `vec4`.
///
/// Within a group the units are dealt to rows by their word count, the longest first and each to
/// the row with the least work so far, so that the rows finish together.
pub(super) fn layout(kind: Kind, outputs: &[Vec<FlatTerm>], budget: u32) -> Layout {
    // Units of work: whole outputs, or the pieces of outputs too wide to stage.
    let mut units: Vec<(Dest, &[FlatTerm])> = Vec::new();
    let mut reductions = Vec::new();
    let mut partial_rows = 0;
    for (k, terms) in outputs.iter().enumerate() {
        if term_inputs(kind, terms).len() as u32 <= budget {
            units.push((Dest::Output(k as u32), terms));
            continue;
        }
        let pieces = split(kind, terms, budget);
        reductions.push(Reduction {
            output: k as u32,
            first_row: partial_rows,
            pieces: pieces.len() as u32,
            stride: 1,
        });
        for piece in pieces {
            units.push((Dest::Partial(partial_rows), &terms[piece]));
            partial_rows += 1;
        }
    }
    let inputs: Vec<Inputs> = units.iter().map(|(_, t)| term_inputs(kind, t)).collect();
    let groups = group(&inputs, budget);

    let rows = ROWS as usize;
    let first_record = 1 + 3 * groups.len();
    let foot_planes: usize = groups.iter().map(|(_, i)| i.len()).sum();
    let first_foot = 4 * (first_record + units.len());
    let first_word = 4 * (first_record + units.len() + foot_planes.div_ceil(4));
    let mut headers = Vec::with_capacity(3 * groups.len());
    let mut records = Vec::with_capacity(units.len());
    let mut foot: Vec<u32> = Vec::with_capacity(foot_planes);
    let mut words: Vec<u32> = Vec::new();
    for (range, planes) in &groups {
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
        let foot_start = (first_foot + foot.len()) as u32;
        foot.extend(&planes.a);
        foot.extend(&planes.b);

        let mut order: Vec<usize> = range.clone().collect();
        order.sort_by_key(|&u| Reverse(units[u].1.len()));
        let mut dealt: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new()); rows];
        for u in order {
            let (load, row) = dealt
                .iter_mut()
                .min_by_key(|(load, _)| *load)
                .expect("a workgroup has rows");
            // A unit costs its words plus the store.
            *load += units[u].1.len() + 1;
            row.push(u);
        }
        let mut bounds = Vec::with_capacity(rows + 1);
        for (_, mut row) in dealt {
            row.sort_unstable();
            bounds.push((first_record + records.len()) as u32);
            for u in row {
                let (dest, terms) = units[u];
                let start = (first_word + words.len()) as u32;
                for t in terms {
                    let b = local_b[&t.b];
                    match kind {
                        Kind::Product => words.push(local_a[&t.a] | b << 15 | t.code << 31),
                        Kind::Sandwich => words.push(
                            local_a[&t.a] | b << 10 | local_a[&t.second] << 20 | t.code << 30,
                        ),
                        Kind::Matrix => words.extend([b, t.code]),
                    }
                }
                let (plane, partial) = match dest {
                    Dest::Output(k) => (k, 0),
                    Dest::Partial(r) => (r, 1),
                };
                records.push([plane, start, (first_word + words.len()) as u32, partial]);
                words.resize(words.len().next_multiple_of(4), 0);
            }
        }
        bounds.push((first_record + records.len()) as u32);
        headers.push([
            foot_start,
            planes.a.len() as u32,
            planes.b.len() as u32,
            bounds[0],
        ]);
        headers.push([bounds[1], bounds[2], bounds[3], bounds[4]]);
        headers.push([bounds[5], bounds[6], bounds[7], bounds[8]]);
    }
    let mut buffer = vec![[outputs.len() as u32, groups.len() as u32, partial_rows, 0]];
    buffer.extend(headers);
    buffer.extend(records);
    foot.resize(foot.len().next_multiple_of(4), 0);
    buffer.extend(foot.chunks_exact(4).map(|q| [q[0], q[1], q[2], q[3]]));
    buffer.extend(words.chunks_exact(4).map(|q| [q[0], q[1], q[2], q[3]]));
    Layout {
        words: buffer,
        groups: groups.len() as u32,
        staged: groups
            .iter()
            .map(|(_, i)| i.len() as u32)
            .max()
            .unwrap_or(0),
        partial_rows,
        reductions,
    }
}

/// The staged interpreter of `kind`'s plans that stage at most `budget` planes per element. A
/// kernel declares only the workgroup memory its plans need, so that more workgroups fit a
/// compute unit at once.
pub(super) fn interpreter(kind: Kind, budget: u32) -> String {
    let term = match kind {
        Kind::Product => format!(
            "fn term(p: u32, lane: u32) -> f32 {{
    let x = s[(p & 0x7fffu) * {TILE}u + lane] * s[((p >> 15u) & 0xffffu) * {TILE}u + lane];
    return bitcast<f32>(bitcast<u32>(x) ^ (p & 0x80000000u));
}}
"
        ),
        Kind::Sandwich => format!(
            "fn term(p: u32, lane: u32) -> f32 {{
    let first = s[(p & 1023u) * {TILE}u + lane];
    let second = s[((p >> 20u) & 1023u) * {TILE}u + lane];
    let x = first * s[((p >> 10u) & 1023u) * {TILE}u + lane] * second;
    let scaled = select(x, x + x, (p & 0x80000000u) != 0u);
    return bitcast<f32>(bitcast<u32>(scaled) ^ ((p << 1u) & 0x80000000u));
}}
"
        ),
        Kind::Matrix => format!(
            "fn term(p: u32, c: u32, lane: u32) -> f32 {{
    return bitcast<f32>(c) * s[p * {TILE}u + lane];
}}
"
        ),
    };
    // A record's words, four at a time into two running sums; a matrix entry takes two words.
    let sums = match kind {
        Kind::Product | Kind::Sandwich => {
            "        for (; w + 4u <= record.z; w += 4u) {
            let q = plan[w / 4u];
            s0 += term(q.x, lane) + term(q.y, lane);
            s1 += term(q.z, lane) + term(q.w, lane);
        }
        if (w < record.z) {
            let q = plan[w / 4u];
            s0 += term(q.x, lane);
            if (w + 1u < record.z) { s1 += term(q.y, lane); }
            if (w + 2u < record.z) { s0 += term(q.z, lane); }
        }"
        }
        Kind::Matrix => {
            "        for (; w + 4u <= record.z; w += 4u) {
            let q = plan[w / 4u];
            s0 += term(q.x, q.y, lane);
            s1 += term(q.z, q.w, lane);
        }
        if (w < record.z) {
            let q = plan[w / 4u];
            s0 += term(q.x, q.y, lane);
        }"
        }
    };
    let staged = budget * TILE;
    let copies = budget.div_ceil(ROWS);
    let mut s = shaders::bindings(/* with_plan= */ true);
    let _ = writeln!(
        s,
        "@group(0) @binding(4) var<storage, read_write> part: array<f32>;"
    );
    let _ = writeln!(s, "var<workgroup> s: array<f32, {staged}>;");
    s.push_str(&term);
    let _ = write!(
        s,
        "fn word(w: u32) -> u32 {{
    return plan[w / 4u][w % 4u];
}}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = arrayLength(&o) / plan[0].x;
    let lane = t % {TILE}u;
    let row = t / {TILE}u;
    let i = (wg.x + wg.z * groups.x) * {TILE}u + lane;
    let src = min(i, n - 1u);
    let h0 = plan[1u + 3u * wg.y];
    let h1 = plan[2u + 3u * wg.y];
    let h2 = plan[3u + 3u * wg.y];
    let staged = h0.y + h0.z;
    for (var q = 0u; q < {copies}u; q++) {{
        let p = q * {ROWS}u + row;
        if (p < h0.y) {{
            s[p * {TILE}u + lane] = a[word(h0.x + p) * n + src];
        }} else if (p < staged) {{
            s[p * {TILE}u + lane] = b[word(h0.x + p) * n + src];
        }}
    }}
    workgroupBarrier();
    if (i >= n) {{ return; }}
    var bounds = array<u32, 9>(h0.w, h1.x, h1.y, h1.z, h1.w, h2.x, h2.y, h2.z, h2.w);
    for (var r = bounds[row]; r < bounds[row + 1u]; r++) {{
        let record = plan[r];
        var s0 = 0.0;
        var s1 = 0.0;
        var w = record.y;
{sums}
        if (record.w != 0u) {{
            part[record.x * n + i] = s0 + s1;
        }} else {{
            o[record.x * n + i] = s0 + s1;
        }}
    }}
}}
"
    );
    s
}

/// The buffer of the reduction pass: `[0]` is `(reductions, output planes, 0, 0)`, then one
/// `(output plane, first row, pieces, stride)` per split output.
pub(super) fn reduction_words(reductions: &[Reduction], outputs: u32) -> Vec<[u32; 4]> {
    let mut words = vec![[reductions.len() as u32, outputs, 0, 0]];
    words.extend(
        reductions
            .iter()
            .map(|r| [r.output, r.first_row, r.pieces, r.stride]),
    );
    words
}

/// The pass that adds the partial sums of split outputs: one thread per element, each output's
/// pieces in order.
pub(super) fn reduction() -> String {
    format!(
        "@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<storage, read> plan: array<vec4<u32>>;
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{
    let i = gid.x + gid.y * groups.x * {WORKGROUP}u;
    let n = arrayLength(&o) / plan[0].y;
    if (i >= n) {{ return; }}
    for (var r = 1u; r <= plan[0].x; r++) {{
        let reduction = plan[r];
        var sum = 0.0;
        for (var j = 0u; j < reduction.z; j++) {{
            sum += part[(reduction.y + j * reduction.w) * n + i];
        }}
        o[reduction.x * n + i] = sum;
    }}
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(a: u32, b: u32) -> FlatTerm {
        FlatTerm {
            a,
            b,
            second: 0,
            code: 0,
        }
    }

    #[test]
    fn groups_keep_their_inputs_within_the_budget() {
        let units: Vec<Inputs> = (0..10)
            .map(|k| Inputs {
                a: vec![k, k + 1],
                b: vec![2 * k],
            })
            .collect();
        let groups = group(&units, 6);
        let mut next = 0;
        for (range, inputs) in &groups {
            assert_eq!(
                range.start, next,
                "groups cover the units in order, without gaps"
            );
            next = range.end;
            assert!(
                inputs.len() <= 6,
                "group {range:?} stages {} inputs, over the budget of 6",
                inputs.len()
            );
        }
        assert_eq!(next, units.len());
    }

    #[test]
    fn wide_outputs_are_split_into_partial_sums() {
        // One output reading 40 planes of each operand, with a budget of 16.
        let outputs: Vec<Vec<_>> = vec![(0..40).map(|k| term(k, k)).collect()];
        let layout = layout(Kind::Product, &outputs, 16);
        assert_eq!(layout.partial_rows, 5);
        assert_eq!(
            layout.reductions,
            [Reduction {
                output: 0,
                first_row: 0,
                pieces: 5,
                stride: 1
            }]
        );
        assert_eq!(layout.groups, 5);
    }
}
