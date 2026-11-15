//! The planner for products of blade trees.
//!
//! By the graded tensor product identity, the product of two blades of a tree is the product of
//! their chunk blades in each chunk's own algebra, times a sign that depends only on chunk grades:
//! walking down the levels, a chunk blade of odd grade on the left grade-involutes the right
//! operand's subtree below it. So the planner walks the levels from the top with the word tricks
//! of [`WordSet`], each level with its chunk's constants, and at the leaves takes the cached 6D
//! plan of the two leaf words. Pass 1 collects the leaf-pair tasks, which give the output tree and
//! the entry count; pass 2 copies each task's entries into the flat plan, output by output.
//!
//! A product that keeps only some grades prunes as it walks: an output chunk blade of grade g
//! leaves the kept grades shifted down by g to the levels below, a node with none left is
//! skipped, and each leaf plan keeps the leaf blades of the grades that remain.

use std::rc::Rc;

use super::{EntryOf, Op, PlanEntry, ProductPlan, Slot, lookup};
use crate::blade::{BladeIndex, BladeSet, BladeTree, Grades, WordSet};
use crate::error::PlanError;
use crate::metric::{Chunks, ProductConstants};

/// One leaf-pair task: the product of a lhs leaf and a rhs leaf, with the sign and the involution
/// the levels above give it, landing in the output leaf of `upper`.
#[derive(Debug, Clone)]
pub(crate) struct Task {
    /// The product of the leaf words: the inner product's tasks are left and right contractions.
    pub(crate) op: Op,
    /// The output leaf's upper chunk blades, `chunk2 << 6 | chunk1`.
    pub(crate) upper: u32,
    /// The lhs leaf, by number.
    pub(crate) lhs: u32,
    /// The rhs leaf, by number.
    pub(crate) rhs: u32,
    /// The 6D plan of the two leaf words, in chunk 0's sub-signature, shared with the 6D plan
    /// cache and with the other tasks of the same leaf pair.
    pub(crate) plan: Rc<ProductPlan<u64>>,
    /// Whether every entry of the task is negated.
    pub(crate) negative: bool,
    /// Whether the rhs leaf is grade-involuted, negating the entries whose rhs blade is odd.
    pub(crate) involute: bool,
    /// Whether the task leaves out the entries of the scalar output: the inner product's right
    /// contraction, whose scalar pairs the left contraction already counts.
    pub(crate) skip_scalar: bool,
}

impl Task {
    /// Whether the task's leaf output `blade` is the global scalar it leaves out.
    fn skips(&self, blade: BladeIndex) -> bool {
        self.skip_scalar && self.upper == 0 && blade == BladeIndex::SCALAR
    }
}

/// The blades of a word with index below `k`.
fn below(k: BladeIndex) -> u64 {
    (1 << k.bits()) - 1
}

/// Whether a chunk blade has odd grade.
fn odd(blade: BladeIndex) -> bool {
    blade.grade() % 2 == 1
}

/// The ranks, in `word`, of its blades of odd grade.
fn odd_ranks(word: u64) -> u64 {
    let mut out = 0;
    for (rank, blade) in word.iter().enumerate() {
        if odd(blade) {
            out |= 1 << rank;
        }
    }
    out
}

/// One level of a walk: the output chunk blades of a pair of node words, the left chunk blades of
/// the pairs that land on one, and their signs, for one of the four per-chunk products.
#[derive(Debug, Clone, Copy)]
struct Level {
    op: Op,
    constants: ProductConstants,
}

impl Level {
    /// The chunk blades the product of the two words' blades can land on.
    fn structure(self, a: u64, b: u64) -> u64 {
        let non_null = self.constants.non_null_count;
        match self.op {
            Op::Geometric => a.geometric_structure(b, non_null),
            Op::Outer => a.outer_structure(b),
            Op::LeftContraction => a.left_contraction_structure(b, non_null),
            Op::RightContraction => a.right_contraction_structure(b, non_null),
            Op::Inner | Op::Sandwich => unreachable!("walked as other products"),
        }
    }

    /// The left blades whose pairs land on `z`, from the right word `b` (bit-reversed for the
    /// outer product).
    fn pairs(self, b: u64, z: BladeIndex) -> u64 {
        let non_null = self.constants.non_null;
        match self.op {
            Op::Geometric => b.geometric_pairs(z, non_null),
            Op::Outer => b.outer_pairs(z),
            Op::LeftContraction => b.left_contraction_pairs(z, non_null),
            Op::RightContraction => b.right_contraction_pairs(z, non_null),
            Op::Inner | Op::Sandwich => unreachable!("walked as other products"),
        }
    }

    /// The right word as [`pairs`](Self::pairs) takes it.
    fn right(self, b: u64) -> u64 {
        if self.op == Op::Outer {
            b.reverse_bits()
        } else {
            b
        }
    }

    /// The left blades whose pairs onto `z` are negative in the chunk's own algebra.
    fn signs(self, z: BladeIndex) -> u64 {
        match self.op {
            Op::Outer => u64::reorder_signs(z),
            _ => u64::product_signs(z, self.constants.negative),
        }
    }
}

/// Pass 1: the tasks of a product, found level by level.
struct Walk<'trees, const N: u8> {
    lhs: &'trees BladeTree<N>,
    rhs: &'trees BladeTree<N>,
    kept: Grades,
    chunks: Chunks,
    tasks: Vec<Task>,
    entries: usize,
    cap: usize,
}

impl<const N: u8> Walk<'_, N>
where
    BladeTree<N>: BladeSet,
{
    /// Adds the tasks of `op`, one of the four products that split over chunks.
    fn run(&mut self, op: Op, skip_scalar: bool) -> Result<(), PlanError> {
        let constants = self.chunks.constants;
        let level = |c: usize| Level {
            op,
            constants: constants[c],
        };
        if N <= 12 {
            return self.level1(
                level(1),
                (self.lhs.top(), 0),
                (self.rhs.top(), 0),
                (0, 0),
                false,
                false,
                skip_scalar,
            );
        }
        let top = level(2);
        let (a, b) = (self.lhs.top(), top.right(self.rhs.top()));
        for z in top.structure(a, self.rhs.top()).iter() {
            if self.kept.shifted_down(z.grade()).is_empty() {
                continue;
            }
            let signs = top.signs(z);
            for x in (a & top.pairs(b, z)).iter() {
                let y = x ^ z;
                let lhs = self
                    .lhs
                    .middle(x.bits())
                    .expect("a pair's blades are stored");
                let rhs = self
                    .rhs
                    .middle(y.bits())
                    .expect("a pair's blades are stored");
                self.level1(
                    level(1),
                    lhs,
                    rhs,
                    (z.bits() << 6, z.grade()),
                    signs.has(x),
                    odd(x),
                    skip_scalar,
                )?;
            }
        }
        Ok(())
    }

    /// The tasks under a pair of chunk-1 words, `(word, leaves before it)` on each side, landing
    /// under output chunk-2 blades `upper` of grade `grade`, with the sign and involution from
    /// the level above.
    #[allow(clippy::too_many_arguments)] // The state the recursion carries down one level.
    fn level1(
        &mut self,
        level: Level,
        (a, a_before): (u64, u32),
        (b, b_before): (u64, u32),
        (upper, grade): (u32, u32),
        negative: bool,
        involute: bool,
        skip_scalar: bool,
    ) -> Result<(), PlanError> {
        let reversed = level.right(b);
        for z in level.structure(a, b).iter() {
            let kept = self.kept.of_leaf(grade + z.grade());
            if kept.is_empty() {
                continue;
            }
            let signs = level.signs(z);
            for x in (a & level.pairs(reversed, z)).iter() {
                let y = x ^ z;
                // The Koszul sign: the involution above negates odd chunk blades on the right.
                let negative = negative ^ signs.has(x) ^ (involute && odd(y));
                let task = (
                    a_before + (a & below(x)).count_ones(),
                    b_before + (b & below(y)).count_ones(),
                );
                let leaf = Level {
                    op: level.op,
                    constants: self.chunks.constants[0],
                };
                self.leaf(
                    leaf,
                    task,
                    (upper | z.bits(), kept),
                    negative,
                    involute ^ odd(x),
                    skip_scalar,
                )?;
            }
        }
        Ok(())
    }

    /// Records the task of a leaf pair landing in the output leaf `upper`, whose blades of the
    /// grades `kept` are kept, unless every pair of its blades vanishes or lands outside them.
    fn leaf(
        &mut self,
        level: Level,
        (lhs, rhs): (u32, u32),
        (upper, kept): (u32, Grades),
        negative: bool,
        involute: bool,
        skip_scalar: bool,
    ) -> Result<(), PlanError> {
        let a = self.lhs.leaf_words()[lhs as usize];
        let b = self.rhs.leaf_words()[rhs as usize];
        let plan = lookup::shared_product_plan(level.op, kept, self.chunks.signatures[0], &a, &b)?;
        let task = Task {
            op: level.op,
            upper,
            lhs,
            rhs,
            plan,
            negative,
            involute,
            skip_scalar,
        };
        let count: usize = task
            .plan
            .output()
            .iter()
            .zip(task.plan.outputs())
            .filter(|(blade, _)| !task.skips(*blade))
            .map(|(_, entries)| entries.len())
            .sum();
        if count == 0 {
            return Ok(());
        }
        self.entries += count;
        if self.entries > self.cap {
            return Err(PlanError::TooLarge {
                entries: self.entries,
                cap: self.cap,
            });
        }
        self.tasks.push(task);
        Ok(())
    }
}

/// Pass 1 of a product keeping the grades `kept`: its leaf-pair tasks, sorted by output leaf,
/// and their entry count.
///
/// # Errors
///
/// [`PlanError::TooLarge`] as soon as the entries counted pass `cap`.
pub(crate) fn tasks<const N: u8>(
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: &BladeTree<N>,
    rhs: &BladeTree<N>,
    cap: usize,
) -> Result<(Vec<Task>, usize), PlanError>
where
    BladeTree<N>: BladeSet,
{
    let mut walk = Walk {
        lhs,
        rhs,
        kept,
        chunks: Chunks::of(N, signature),
        tasks: Vec::new(),
        entries: 0,
        cap,
    };
    match op {
        // "One blade inside the other" does not split over chunks, so the inner product is the
        // left contraction's pairs and then the right contraction's, the scalar counted once.
        Op::Inner => {
            walk.run(Op::LeftContraction, /* skip_scalar= */ false)?;
            walk.run(Op::RightContraction, /* skip_scalar= */ true)?;
        }
        Op::Sandwich => unreachable!("sandwiches are built from two products"),
        _ => walk.run(op, false)?,
    }
    // A stable sort keeps each output leaf's tasks in visiting order, which is ascending order of
    // their lhs blades, and the inner product's left contractions before its right ones.
    walk.tasks.sort_by_key(|task| task.upper);
    Ok((walk.tasks, walk.entries))
}

/// The output leaves of sorted tasks: each output leaf's upper chunk blades and word.
pub(crate) fn output_leaves(tasks: &[Task]) -> Vec<(u32, u64)> {
    tasks
        .chunk_by(|a, b| a.upper == b.upper)
        .map(|group| {
            let word = group
                .iter()
                .fold(0, |word, task| word | *task.plan.output());
            (group[0].upper, word)
        })
        .collect()
}

/// The plan of `op` for two trees, in the metric `signature`, keeping the output blades whose
/// grade is in `kept`.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if the plan would have more than `cap` entries, found before any entry
/// is copied.
pub(crate) fn plan_product<const N: u8>(
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: &BladeTree<N>,
    rhs: &BladeTree<N>,
    cap: usize,
) -> Result<ProductPlan<BladeTree<N>>, PlanError>
where
    BladeTree<N>: BladeSet,
{
    let (tasks, count) = tasks(op, kept, signature, lhs, rhs, cap)?;
    let leaves = output_leaves(&tasks);
    let output = BladeTree::<N>::from_leaves(leaves.iter().copied());

    // Pass 2: each output leaf's entries, output by output, each output's in task order.
    let (lhs_offsets, rhs_offsets) = (lhs.leaf_offsets(), rhs.leaf_offsets());
    let mut offsets = Vec::with_capacity(output.count_ones() as usize + 1);
    let mut entries: Vec<EntryOf<BladeTree<N>>> = Vec::with_capacity(count);
    offsets.push(0);
    for (group, &(_, word)) in tasks.chunk_by(|a, b| a.upper == b.upper).zip(&leaves) {
        let rank = |blade: BladeIndex| (word & below(blade)).count_ones() as usize;
        let mut ends = [0_usize; 64];
        for task in group {
            for (blade, outputs) in task.plan.output().iter().zip(task.plan.outputs()) {
                if !task.skips(blade) {
                    ends[rank(blade)] += outputs.len();
                }
            }
        }
        let base = entries.len();
        let mut next = [0_usize; 64];
        let mut total = base;
        for k in 0..word.count_ones() as usize {
            next[k] = total;
            total += ends[k];
            offsets.push(total as u32);
        }
        entries.resize(
            total,
            EntryOf::<BladeTree<N>>::new(0, 0, /* negative= */ false),
        );
        for task in group {
            let a = lhs_offsets[task.lhs as usize] as usize;
            let b = rhs_offsets[task.rhs as usize] as usize;
            let odd = if task.involute {
                odd_ranks(rhs.leaf_words()[task.rhs as usize])
            } else {
                0
            };
            for (blade, outputs) in task.plan.output().iter().zip(task.plan.outputs()) {
                if task.skips(blade) {
                    continue;
                }
                let slot = &mut next[rank(blade)];
                for e in outputs {
                    let rhs = e.rhs().index();
                    let negative = e.negative() ^ task.negative ^ (odd >> rhs & 1 == 1);
                    entries[*slot] =
                        EntryOf::<BladeTree<N>>::new(a + e.lhs().index(), b + rhs, negative);
                    *slot += 1;
                }
            }
        }
    }
    debug_assert_eq!(entries.len(), count, "pass 2 copies what pass 1 counted");
    Ok(ProductPlan::from_parts(output, offsets, entries))
}

#[cfg(test)]
mod tests {
    use std::hint;
    use std::time::Instant;

    use super::*;
    use crate::metric::Dynamic;
    use crate::multivector::Multivector;
    use crate::plan::ENTRY_CAP;

    /// The median over 101 samples of the nanoseconds one call of `f` takes.
    fn median_ns(mut f: impl FnMut()) -> f64 {
        let mut reps = 1;
        loop {
            let start = Instant::now();
            for _ in 0..reps {
                f();
            }
            if start.elapsed().as_secs_f64() > 1e-3 {
                break;
            }
            reps *= 2;
        }
        let mut samples: Vec<f64> = (0..101)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..reps {
                    f();
                }
                start.elapsed().as_secs_f64() * 1e9 / f64::from(reps)
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        samples[50]
    }

    /// The plan cache hides plan builds from outside, so the build is timed by calling the planner
    /// directly, with the 6D leaf plans it reuses already cached, as they are after the first 18D
    /// product of a program.
    #[test]
    #[ignore = "a timing check, meaningful only in release: cargo test --release --lib -- --ignored"]
    fn vector_times_vector_in_18d_builds_in_under_50_us_and_runs_in_under_1_us() {
        let signature = [17, 1, 0];
        let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
        let vector = Multivector::from_blades(
            metric,
            (0..18).map(|k| (BladeIndex::new(1 << k), 1.0 + f64::from(k))),
        )
        .unwrap();
        let blades = vector.blades();
        let build = median_ns(|| {
            hint::black_box(
                plan_product(
                    Op::Geometric,
                    Grades::ALL,
                    signature,
                    blades,
                    blades,
                    ENTRY_CAP,
                )
                .unwrap(),
            );
        });
        let run = median_ns(|| {
            hint::black_box(&vector * hint::black_box(&vector));
        });
        assert!(build < 50_000.0, "the plan builds in {build:.0} ns");
        assert!(run < 1_000.0, "the product runs in {run:.0} ns");
    }

    /// The build times `BENCHMARKS.md` lists for the 18D products of its tables, in (17, 1, 0),
    /// with the 6D leaf plans already cached.
    #[test]
    #[ignore = "prints timings: cargo test --release --lib -- --ignored --nocapture plan_build"]
    fn plan_build_times_in_18d() {
        use crate::blade::sealed::Sealed;
        let grade = |k: u32| {
            BladeTree::<18>::from_sorted(
                (0..1_u32 << 18)
                    .filter(|bits| bits.count_ones() == k)
                    .map(BladeIndex::new),
            )
        };
        let (v, b2, b3) = (grade(1), grade(2), grade(3));
        let cases = [
            ("vector × vector", &v, &v, Grades::ALL),
            ("bivector × vector", &b2, &v, Grades::ALL),
            ("bivector × bivector", &b2, &b2, Grades::ALL),
            (
                "bivector × bivector, grade 2 kept",
                &b2,
                &b2,
                Grades::only(2),
            ),
            ("trivector × vector", &b3, &v, Grades::ALL),
            ("trivector × trivector", &b3, &b3, Grades::ALL),
        ];
        for (name, a, b, kept) in cases {
            let build = || plan_product(Op::Geometric, kept, [17, 1, 0], a, b, ENTRY_CAP).unwrap();
            let entries: usize = build().outputs().map(<[_]>::len).sum();
            let ns = median_ns(|| {
                hint::black_box(build());
            });
            println!("| {name} | {entries} | {:.1} µs |", ns / 1e3);
        }
    }
}
