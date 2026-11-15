//! The tree form of a product plan, which the GPU runs: the output leaves in slot order with their
//! leaf-pair tasks, and the distinct 6D leaf plans those tasks run.
//!
//! A flat plan lists every multiply-add. The tree form keeps what the planner finds at the leaf
//! line instead of flattening it: per output leaf, its tasks, each a pair of input leaves with a
//! leaf plan, a sign and an involution flag. Products of low-grade 18D values run a few dozen
//! distinct leaf plans, so a shader that compiles the leaf plans has a size set by the 6D algebra,
//! not by the product.

use std::collections::HashMap;
use std::mem;

use super::tree::{self, Task};
use super::{Op, PlanBytes, PlanEntry};
use crate::blade::{BladeIndex, BladeSet, BladeTree, Grades};
use crate::error::PlanError;
use crate::metric::Chunks;

/// What a leaf plan depends on: the product, chunk 0's sub-signature, the two leaf words, the
/// output leaf's word (whose ranks name the leaf's outputs), whether the plan leaves out the
/// scalar output, as the inner product's right contraction does at the output's lowest leaf, and
/// whether it reverses its rhs leaf, as the second product of a sandwich does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LeafPlanKey {
    pub(crate) op: Op,
    pub(crate) signature: [u8; 3],
    pub(crate) lhs: u64,
    pub(crate) rhs: u64,
    pub(crate) output: u64,
    pub(crate) skip_scalar: bool,
    pub(crate) reverse_rhs: bool,
}

/// One multiply-add of a leaf plan, between ranks in the two input leaves and the output leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafEntry {
    pub(crate) lhs: u8,
    pub(crate) rhs: u8,
    pub(crate) output: u8,
    pub(crate) negative: bool,
    /// Whether the rhs blade has odd grade, which a task that involutes its rhs leaf negates.
    pub(crate) rhs_odd: bool,
}

/// A 6D leaf plan with its outputs named by rank in the output leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafPlan {
    pub(crate) key: LeafPlanKey,
    pub(crate) entries: Vec<LeafEntry>,
}

/// One task: the first slots of its input leaves, the leaf plan it runs, its sign, and whether it
/// involutes its rhs leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TreeTask {
    /// The lhs input leaf, by number in the lhs tree.
    pub(crate) lhs_leaf: u32,
    /// The rhs input leaf, by number in the rhs tree.
    pub(crate) rhs_leaf: u32,
    /// The leaf plan, by index into [`TreePlan::leaf_plans`].
    pub(crate) plan: u32,
    pub(crate) negative: bool,
    pub(crate) involute: bool,
}

/// An output leaf: its first output slot and output count, and its tasks, the one-blade pairs
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TreeLeaf {
    pub(crate) first: u32,
    pub(crate) count: u32,
    /// The leaf's tasks are `tasks[start..end]`.
    pub(crate) start: u32,
    pub(crate) end: u32,
    /// The leading tasks whose input leaves each hold one blade, the leaf's scalar: each adds one
    /// signed product to the leaf's first output.
    pub(crate) one_blade: u32,
}

/// A product plan in the form the GPU runs: the output leaves in slot order, each with its
/// leaf-pair tasks, and the distinct leaf plans the tasks run.
#[derive(Debug, Clone)]
pub struct TreePlan {
    pub(crate) leaves: Vec<TreeLeaf>,
    pub(crate) tasks: Vec<TreeTask>,
    pub(crate) leaf_plans: Vec<LeafPlan>,
    /// The first slot and blade count of every lhs and rhs input leaf.
    pub(crate) lhs_leaves: Vec<(u32, u32)>,
    pub(crate) rhs_leaves: Vec<(u32, u32)>,
}

/// The ranks, in `word`, of its blades whose grade is in `grades`.
fn ranks_of(word: u64, grades: Grades) -> u64 {
    let mut out = 0;
    for (rank, blade) in word.iter().enumerate() {
        if grades.contains(blade.grade()) {
            out |= 1 << rank;
        }
    }
    out
}

/// The ranks, in `word`, of its blades of odd grade.
fn odd_ranks(word: u64) -> u64 {
    ranks_of(word, Grades::ODD)
}

impl TreePlan {
    /// The tree form of the plan of `op` keeping the grades `kept` for two trees, from the same
    /// walk as the flat plan.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if the flat plan would have more than `cap` entries.
    pub(crate) fn build<const N: u8>(
        op: Op,
        kept: Grades,
        signature: [u8; 3],
        lhs: &BladeTree<N>,
        rhs: &BladeTree<N>,
        cap: usize,
    ) -> Result<Self, PlanError>
    where
        BladeTree<N>: BladeSet,
    {
        Self::build_within(op, kept, signature, (lhs, rhs), None, cap)
    }

    /// [`build`](Self::build), computing only the outputs in `within` when it is given: the
    /// others are left out of the output leaves, and so are the tasks with no output left.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if the flat plan would have more than `cap` entries.
    pub(crate) fn build_within<const N: u8>(
        op: Op,
        kept: Grades,
        signature: [u8; 3],
        (lhs, rhs): (&BladeTree<N>, &BladeTree<N>),
        within: Option<&BladeTree<N>>,
        cap: usize,
    ) -> Result<Self, PlanError>
    where
        BladeTree<N>: BladeSet,
    {
        let (tasks, _) = tree::tasks(op, kept, signature, lhs, rhs, cap)?;
        let leaf_signature = Chunks::of(N, signature).signatures[0];
        let words = tree::output_leaves(&tasks);
        let (lhs_words, rhs_words) = (lhs.leaf_words(), rhs.leaf_words());
        let mut ids: HashMap<LeafPlanKey, u32> = HashMap::new();
        let mut leaf_plans = Vec::new();
        let mut out_tasks = Vec::with_capacity(tasks.len());
        let mut leaves = Vec::with_capacity(words.len());
        let mut first = 0;
        for (group, &(upper, word)) in tasks.chunk_by(|a, b| a.upper == b.upper).zip(&words) {
            let word = within.map_or(word, |within| word & within.leaf_word(upper));
            if word == 0 {
                continue;
            }
            // One-blade pairs first, keeping visiting order within each kind.
            let one_blade = |task: &&Task| {
                lhs_words[task.lhs as usize] == 1 && rhs_words[task.rhs as usize] == 1
            };
            let (singles, general): (Vec<&Task>, Vec<&Task>) = group.iter().partition(one_blade);
            let start = out_tasks.len() as u32;
            let mut kept_singles = 0;
            for (k, task) in singles.iter().chain(&general).enumerate() {
                let key = LeafPlanKey {
                    op: task.op,
                    signature: leaf_signature,
                    lhs: lhs_words[task.lhs as usize],
                    rhs: rhs_words[task.rhs as usize],
                    output: word,
                    skip_scalar: task.skip_scalar && task.upper == 0,
                    reverse_rhs: false,
                };
                let plan = match ids.get(&key) {
                    Some(&plan) => plan,
                    None => {
                        let entries = leaf_entries(task, key);
                        // Every output of the task is outside `within`.
                        if entries.is_empty() {
                            continue;
                        }
                        leaf_plans.push(LeafPlan { key, entries });
                        ids.insert(key, leaf_plans.len() as u32 - 1);
                        leaf_plans.len() as u32 - 1
                    }
                };
                kept_singles += u32::from(k < singles.len());
                out_tasks.push(TreeTask {
                    lhs_leaf: task.lhs,
                    rhs_leaf: task.rhs,
                    plan,
                    negative: task.negative,
                    involute: task.involute,
                });
            }
            let count = word.count_ones();
            leaves.push(TreeLeaf {
                first,
                count,
                start,
                end: out_tasks.len() as u32,
                one_blade: kept_singles,
            });
            first += count;
        }
        let input_leaves = |tree: &BladeTree<N>| {
            tree.leaf_offsets()
                .windows(2)
                .map(|w| (w[0], w[1] - w[0]))
                .collect()
        };
        Ok(Self {
            leaves,
            tasks: out_tasks,
            leaf_plans,
            lhs_leaves: input_leaves(lhs),
            rhs_leaves: input_leaves(rhs),
        })
    }
}

impl TreePlan {
    /// The plan of `(M X) reverse(M)` from this plan of `(M X) M`, where `rhs` is M's blades: the
    /// second product of a sandwich run as two products.
    ///
    /// A blade of M of grade G + g, G from the chunks above its leaf and g from the leaf, has the
    /// reversion sign rev(G) ⊕ rev(g) ⊕ (G g odd), since (G + g)(G + g - 1)/2 = G(G - 1)/2 +
    /// g(g - 1)/2 + G g. So each task takes rev(G) into its sign and G's parity into its
    /// involution, and each leaf plan becomes a variant with rev(g) folded into its entries.
    pub(crate) fn with_rhs_reversed<const N: u8>(mut self, rhs: &BladeTree<N>) -> Self
    where
        BladeTree<N>: BladeSet,
    {
        let grades: Vec<u32> = rhs.leaves().map(|(upper, _)| upper.count_ones()).collect();
        for task in &mut self.tasks {
            let g = grades[task.rhs_leaf as usize];
            task.negative ^= Grades::REVERSION.contains(g);
            task.involute ^= g % 2 == 1;
        }
        for plan in &mut self.leaf_plans {
            let reversed = ranks_of(plan.key.rhs, Grades::REVERSION);
            plan.key.reverse_rhs = true;
            for e in &mut plan.entries {
                e.negative ^= reversed >> e.rhs & 1 == 1;
            }
        }
        self
    }
}

impl PlanBytes for TreePlan {
    fn bytes(&self) -> usize {
        let entries: usize = self.leaf_plans.iter().map(|p| p.entries.len()).sum();
        self.leaves.len() * mem::size_of::<TreeLeaf>()
            + self.tasks.len() * mem::size_of::<TreeTask>()
            + entries * mem::size_of::<LeafEntry>()
            + (self.lhs_leaves.len() + self.rhs_leaves.len()) * mem::size_of::<(u32, u32)>()
    }
}

/// The entries of a task's leaf plan for the outputs in the output leaf `key.output`, named by
/// rank in it.
fn leaf_entries(task: &Task, key: LeafPlanKey) -> Vec<LeafEntry> {
    let odd = odd_ranks(key.rhs);
    let rank = |blade: BladeIndex| (key.output & ((1 << blade.bits()) - 1)).count_ones() as u8;
    let mut out = Vec::new();
    for (blade, entries) in task.plan.output().iter().zip(task.plan.outputs()) {
        if key.skip_scalar && blade == BladeIndex::SCALAR || key.output >> blade.bits() & 1 == 0 {
            continue;
        }
        for e in entries {
            out.push(LeafEntry {
                lhs: e.lhs(),
                rhs: e.rhs(),
                output: rank(blade),
                negative: e.negative(),
                rhs_odd: odd >> e.rhs() & 1 == 1,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::blade::sealed::Sealed;
    use crate::plan::{ENTRY_CAP, Slot};

    /// The tree plan's multiply-adds, entry by entry: per output slot, the signed pairs of slots.
    fn expand<const N: u8>(plan: &TreePlan) -> BTreeMap<u32, Vec<(u32, u32, bool)>> {
        let mut out: BTreeMap<u32, Vec<(u32, u32, bool)>> = BTreeMap::new();
        for leaf in &plan.leaves {
            for task in &plan.tasks[leaf.start as usize..leaf.end as usize] {
                let (a, _) = plan.lhs_leaves[task.lhs_leaf as usize];
                let (b, _) = plan.rhs_leaves[task.rhs_leaf as usize];
                for e in &plan.leaf_plans[task.plan as usize].entries {
                    let negative = e.negative ^ task.negative ^ (task.involute && e.rhs_odd);
                    let pair = (a + u32::from(e.lhs), b + u32::from(e.rhs), negative);
                    out.entry(leaf.first + u32::from(e.output))
                        .or_default()
                        .push(pair);
                }
            }
        }
        for pairs in out.values_mut() {
            pairs.sort_unstable();
        }
        out
    }

    /// A random set of blades of grade at most 3, from a small deterministic generator.
    fn random_set<const N: u8>(state: &mut u64) -> BladeTree<N>
    where
        BladeTree<N>: BladeSet,
    {
        let mut next = || {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };
        let mut blades = BTreeSet::new();
        for _ in 0..1 + next() % 25 {
            let mut bits = 0_u32;
            for _ in 0..next() % 4 {
                bits |= 1 << (next() % u64::from(N));
            }
            blades.insert(bits);
        }
        BladeTree::from_sorted(blades.into_iter().map(BladeIndex::new))
    }

    fn check_expansion<const N: u8>(cases: usize)
    where
        BladeTree<N>: BladeSet,
    {
        let mut state = 0x1f83_d9ab_fb41_bd6b ^ u64::from(N);
        let ops = [
            Op::Geometric,
            Op::Outer,
            Op::Inner,
            Op::LeftContraction,
            Op::RightContraction,
        ];
        for case in 0..cases {
            let (a, b) = (random_set::<N>(&mut state), random_set::<N>(&mut state));
            let p = (state % (u64::from(N) + 1)) as u8;
            let q = ((state >> 8) % (u64::from(N - p) + 1)) as u8;
            let signature = [p, q, N - p - q];
            for op in ops {
                let flat =
                    tree::plan_product(op, Grades::ALL, signature, &a, &b, ENTRY_CAP).unwrap();
                let tree = TreePlan::build(op, Grades::ALL, signature, &a, &b, ENTRY_CAP).unwrap();
                let mut expected: BTreeMap<u32, Vec<(u32, u32, bool)>> = BTreeMap::new();
                for (slot, entries) in flat.outputs().enumerate() {
                    let mut pairs: Vec<_> = entries
                        .iter()
                        .map(|e| (e.lhs().index() as u32, e.rhs().index() as u32, e.negative()))
                        .collect();
                    pairs.sort_unstable();
                    expected.insert(slot as u32, pairs);
                }
                let what = format!("{op:?} in {signature:?} case {case}");
                assert_eq!(expand::<N>(&tree), expected, "{what}");
                let outputs: u32 = tree.leaves.iter().map(|l| l.count).sum();
                assert_eq!(outputs, flat.output().count_ones(), "{what}: outputs");
            }
        }
    }

    /// The tree plan, expanded entry by entry, has the flat plan's outputs and the same multiset
    /// of signed pairs per output.
    #[test]
    fn tree_plans_expand_to_the_flat_plans() {
        check_expansion::<7>(40);
        check_expansion::<10>(40);
        check_expansion::<12>(40);
        check_expansion::<13>(40);
        check_expansion::<16>(40);
        check_expansion::<18>(40);
    }

    /// The blades of grades `grades` of an 18D algebra.
    fn grades_18(grades: &[u32]) -> BladeTree<18> {
        BladeTree::from_sorted(
            (0..1 << 18_u32)
                .filter(|b: &u32| grades.contains(&b.count_ones()))
                .map(BladeIndex::new),
        )
    }

    /// The reversed form of a plan expands to the flat plan of the second product of a sandwich
    /// run as two products, whose rhs signs the reverse flips.
    #[test]
    fn reversed_tree_plans_expand_to_the_second_product_of_a_sandwich() {
        fn check<const N: u8>(cases: usize)
        where
            BladeTree<N>: BladeSet,
        {
            let mut state = 0x6a09_e667_f3bc_c909 ^ u64::from(N);
            for case in 0..cases {
                let (a, b) = (random_set::<N>(&mut state), random_set::<N>(&mut state));
                let signature = [N - 1, 1, 0];
                let reversed: Vec<bool> = b
                    .iter()
                    .map(|blade| Grades::REVERSION.contains(blade.grade()))
                    .collect();
                let flat =
                    tree::plan_product(Op::Geometric, Grades::ALL, signature, &a, &b, ENTRY_CAP)
                        .unwrap()
                        .with_rhs_signs_flipped(&reversed);
                let tree =
                    TreePlan::build(Op::Geometric, Grades::ALL, signature, &a, &b, ENTRY_CAP)
                        .unwrap()
                        .with_rhs_reversed(&b);
                let mut expected: BTreeMap<u32, Vec<(u32, u32, bool)>> = BTreeMap::new();
                for (slot, entries) in flat.outputs().enumerate() {
                    let mut pairs: Vec<_> = entries
                        .iter()
                        .map(|e| (e.lhs().index() as u32, e.rhs().index() as u32, e.negative()))
                        .collect();
                    pairs.sort_unstable();
                    expected.insert(slot as u32, pairs);
                }
                assert_eq!(expand::<N>(&tree), expected, "case {case}");

                // Within a random half of the outputs, the slots are those of the half.
                let within = BladeTree::<N>::from_sorted(
                    flat.output()
                        .iter()
                        .filter(|blade| blade.bits().wrapping_mul(0x9e37) & 4 == 0),
                );
                let tree = TreePlan::build_within(
                    Op::Geometric,
                    Grades::ALL,
                    signature,
                    (&a, &b),
                    Some(&within),
                    ENTRY_CAP,
                )
                .unwrap()
                .with_rhs_reversed(&b);
                let expected: BTreeMap<u32, Vec<(u32, u32, bool)>> = flat
                    .output()
                    .iter()
                    .zip(expected.into_values())
                    .filter(|(blade, _)| within.has(*blade))
                    .enumerate()
                    .map(|(slot, (_, pairs))| (slot as u32, pairs))
                    .collect();
                assert_eq!(expand::<N>(&tree), expected, "case {case} within half");
                let outputs: u32 = tree.leaves.iter().map(|l| l.count).sum();
                assert_eq!(
                    outputs,
                    within.count_ones(),
                    "case {case}: outputs within half"
                );
            }
        }
        check::<9>(20);
        check::<14>(10);
        check::<18>(10);
    }

    /// The counts `gpu_plans.py` reports for five 18D products in (17, 1, 0): output leaves,
    /// tasks, and distinct leaf plans.
    #[test]
    fn tree_plans_reproduce_the_measured_counts() {
        let (v, b2, b3) = (grades_18(&[1]), grades_18(&[2]), grades_18(&[3]));
        let cases = [
            ("vector × vector", &v, &v, 79, 169, 5),
            ("bivector × vector", &b2, &v, 299, 1_027, 8),
            ("bivector × bivector", &b2, &b2, 794, 6_241, 14),
            ("trivector × vector", &b3, &v, 794, 3_887, 11),
            ("trivector × trivector", &b3, &b3, 2_510, 89_401, 30),
        ];
        for (name, a, b, leaves, tasks, plans) in cases {
            let tree =
                TreePlan::build(Op::Geometric, Grades::ALL, [17, 1, 0], a, b, ENTRY_CAP).unwrap();
            assert_eq!(
                (tree.leaves.len(), tree.tasks.len(), tree.leaf_plans.len()),
                (leaves, tasks, plans),
                "{name}"
            );
        }
    }
}
