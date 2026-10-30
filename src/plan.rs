//! Product plans: the structure of a product, worked out once per pair of operand blade sets.
//!
//! The bitset tricks of [`WordSet`] find, for each output blade, which blade pairs land on it and
//! with which sign; the tree planner runs the same tricks on every level of a [`BladeTree`]. A
//! plan records the result as a list of multiply-adds between coefficient slots, so a product
//! with the same operand blade sets skips the bit work, the popcounts and the mask building, and
//! runs one tight loop. Plans are cached per thread and per blade-set type.
//!
//! [`BladeTree`]: crate::BladeTree

use std::rc::Rc;

use smallvec::SmallVec;

use crate::blade::sealed::Sealed;
use crate::blade::{BladeIndex, BladeSet, Grades, WordSet};
use crate::coefficient::Coefficient;
use crate::error::PlanError;
use crate::metric::{Metric, ProductConstants, signature};

mod cache;
pub(crate) mod matrix;
mod slot;
pub(crate) mod tree;
pub(crate) mod tree_plan;

pub(crate) use cache::Caches;
pub(crate) use cache::PlanBytes;
pub(crate) use slot::{Entry, PlanEntry, PlanTerm, Slot};

/// Coefficient storage: up to 16 coefficients inline, so values up to 4D never allocate.
pub(crate) type Coefficients<T> = SmallVec<[T; 16]>;

/// The entry type of `B`'s plans.
pub(crate) type EntryOf<B> = <<B as Sealed>::Slot as Slot>::Entry;

/// The sandwich term type of `B`'s plans.
pub(crate) type TermOf<B> = <<B as Sealed>::Slot as Slot>::Term;

/// Raw sandwich triples above which a sandwich runs as two products instead of merged terms: 16
/// MiB of triples to sort while merging. Every 3D to 6D sandwich has at most 64³ = 262,144.
const SANDWICH_TRIPLES: usize = 1 << 20;

/// The most entries a product plan may have: 2²⁴, 128 MiB of 8-byte entries. Plans of 3D to 6D
/// products have at most 64² = 4,096.
pub(crate) const ENTRY_CAP: usize = 1 << 24;

/// The products that have plans. The regressive product is the outer product of duals, which
/// are cheap sign flips, and the scalar product touches at most one pair per blade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// The geometric product.
    Geometric,
    /// The outer product.
    Outer,
    /// The inner product: the left plus the right contraction, the scalar pair counted once.
    Inner,
    /// The left contraction.
    LeftContraction,
    /// The right contraction.
    RightContraction,
    /// The sandwich `M X reverse(M)`.
    Sandwich,
}

/// Runs `run` with the cached plan of `op` for these operand blade sets, keeping the output
/// blades whose grade is in `kept`, building it first if needed.
///
/// # Panics
///
/// Panics with the entry count if the plan would pass the entry cap.
#[inline]
pub(crate) fn with_product_plan<M: Metric, R>(
    op: Op,
    kept: Grades,
    metric: &M,
    lhs: &M::Bits,
    rhs: &M::Bits,
    run: impl FnOnce(&ProductPlan<M::Bits>) -> R,
) -> R {
    let signature = signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.product.borrow_mut();
        // The result is not wrapped in a `Result`: a product of small values is a few dozen
        // nanoseconds, and moving the value through one costs a measurable share of that.
        let plan = cache.get(op, kept, signature, lhs, rhs, || {
            M::Bits::plan_product(op, kept, signature, lhs, rhs)
        });
        run(plan.unwrap_or_else(|err| refuse(&err)))
    })
}

/// Panics with the planner's error, for the operators, which have no way to return it.
#[cold]
#[inline(never)]
fn refuse(err: &PlanError) -> ! {
    panic!("{err}")
}

/// [`with_product_plan`], returning the planner's error instead of panicking.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if the plan would pass the entry cap.
#[inline]
pub(crate) fn try_with_product_plan<M: Metric, R>(
    op: Op,
    kept: Grades,
    metric: &M,
    lhs: &M::Bits,
    rhs: &M::Bits,
    run: impl FnOnce(&ProductPlan<M::Bits>) -> R,
) -> Result<R, PlanError> {
    let signature = signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.product.borrow_mut();
        let plan = cache.get(op, kept, signature, lhs, rhs, || {
            M::Bits::plan_product(op, kept, signature, lhs, rhs)
        })?;
        Ok(run(plan))
    })
}

/// The cached plan of `op`, shared, for callers that hold plans while building others.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if the plan would pass the entry cap.
pub(crate) fn shared_product_plan<B: BladeSet>(
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: &B,
    rhs: &B,
) -> Result<Rc<ProductPlan<B>>, PlanError> {
    B::with_caches(|caches| {
        caches
            .product
            .borrow_mut()
            .get_shared(op, kept, signature, lhs, rhs, || {
                B::plan_product(op, kept, signature, lhs, rhs)
            })
    })
}

/// Runs `run` with the cached sandwich plan for a versor and an operand with these blade sets,
/// keeping the output blades whose grade is in `kept`.
///
/// # Panics
///
/// Panics with the entry count if one of its product plans would pass the entry cap.
#[inline]
pub(crate) fn with_sandwich_plan<M: Metric, R>(
    kept: Grades,
    metric: &M,
    versor: &M::Bits,
    operand: &M::Bits,
    run: impl FnOnce(&Sandwich<M::Bits>) -> R,
) -> R {
    let signature = signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.sandwich.borrow_mut();
        let plan = cache.get(Op::Sandwich, kept, signature, versor, operand, || {
            Sandwich::build(kept, signature, versor, operand, SANDWICH_TRIPLES)
        });
        run(plan.unwrap_or_else(|err| refuse(&err)))
    })
}

/// [`with_sandwich_plan`], returning the planner's error instead of panicking.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if one of the sandwich's product plans would pass the entry cap.
#[inline]
pub(crate) fn try_with_sandwich_plan<M: Metric, R>(
    kept: Grades,
    metric: &M,
    versor: &M::Bits,
    operand: &M::Bits,
    run: impl FnOnce(&Sandwich<M::Bits>) -> R,
) -> Result<R, PlanError> {
    let signature = signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.sandwich.borrow_mut();
        let plan = cache.get(Op::Sandwich, kept, signature, versor, operand, || {
            Sandwich::build(kept, signature, versor, operand, SANDWICH_TRIPLES)
        })?;
        Ok(run(plan))
    })
}

/// A bilinear product with fixed operand blade sets, as multiply-adds between coefficient slots.
///
/// Every output coefficient is a fixed sum that no other output touches: the entries of output
/// slot k are `entries[offsets[k]..offsets[k + 1]]`, in ascending order of their lhs blade.
#[derive(Debug, Clone)]
pub struct ProductPlan<B: Sealed> {
    output: B,
    offsets: Box<[u32]>,
    entries: Box<[EntryOf<B>]>,
    #[cfg(feature = "simd")]
    by_sign: BySign<EntryOf<B>>,
}

impl<W: WordSet> ProductPlan<W> {
    /// Works out the product structure with the bit tricks of [`WordSet`], keeping the output
    /// blades whose grade is in `kept`. Each output's entries are listed in the order the
    /// per-call loop visits its pairs, so a plan sums in the same order and gives the same bits.
    pub(crate) fn build_words(
        op: Op,
        kept: Grades,
        constants: ProductConstants,
        lhs: W,
        rhs: W,
    ) -> Self {
        let structure = match op {
            Op::Geometric => lhs.geometric_structure(rhs, constants.non_null_count),
            Op::Outer => lhs.outer_structure(rhs),
            Op::Inner => lhs.inner_structure(rhs, constants.non_null_count),
            Op::LeftContraction => lhs.left_contraction_structure(rhs, constants.non_null_count),
            Op::RightContraction => lhs.right_contraction_structure(rhs, constants.non_null_count),
            Op::Sandwich => unreachable!("sandwiches have their own plan type"),
        };
        let output = structure & W::of_grades(kept);
        let reversed_rhs = rhs.reverse_bits();

        let mut offsets = Vec::with_capacity(output.count_ones() as usize + 1);
        let mut entries = Vec::new();
        offsets.push(0);
        for o in output.iter() {
            let mut push_pairs = |pairs: W, signs: W| {
                for x in pairs.iter() {
                    entries.push(Entry::new(
                        lhs.count_below(x) as usize,
                        rhs.count_below(x ^ o) as usize,
                        signs.has(x),
                    ));
                }
            };
            let signs = W::product_signs(o, constants.negative);
            match op {
                Op::Geometric => {
                    push_pairs(lhs & rhs.geometric_pairs(o, constants.non_null), signs)
                }
                Op::Outer => push_pairs(lhs & reversed_rhs.outer_pairs(o), W::reorder_signs(o)),
                Op::LeftContraction => {
                    push_pairs(
                        lhs & rhs.left_contraction_pairs(o, constants.non_null),
                        signs,
                    );
                }
                Op::RightContraction => {
                    push_pairs(
                        lhs & rhs.right_contraction_pairs(o, constants.non_null),
                        signs,
                    );
                }
                Op::Inner => {
                    push_pairs(
                        lhs & rhs.left_contraction_pairs(o, constants.non_null),
                        signs,
                    );
                    // Scalar pairs are counted once, by the left contraction.
                    if o != BladeIndex::SCALAR {
                        push_pairs(
                            lhs & rhs.right_contraction_pairs(o, constants.non_null),
                            signs,
                        );
                    }
                }
                Op::Sandwich => unreachable!("sandwiches have their own plan type"),
            }
            offsets.push(entries.len() as u32);
        }
        Self::from_parts(output, offsets, entries)
    }
}

impl<B: BladeSet> ProductPlan<B> {
    /// The plan with these output blades, and the entries of output slot k at
    /// `entries[offsets[k]..offsets[k + 1]]`.
    pub(crate) fn from_parts(output: B, offsets: Vec<u32>, entries: Vec<EntryOf<B>>) -> Self {
        debug_assert_eq!(offsets.len(), output.count_ones() as usize + 1);
        Self {
            output,
            #[cfg(feature = "simd")]
            by_sign: BySign::new(&offsets, &entries),
            offsets: offsets.into(),
            entries: entries.into(),
        }
    }

    /// The output blade set.
    #[inline]
    pub(crate) fn output(&self) -> &B {
        &self.output
    }

    /// The entries of each output slot, in slot order.
    pub(crate) fn outputs(&self) -> impl ExactSizeIterator<Item = &[EntryOf<B>]> + '_ {
        self.offsets
            .windows(2)
            .map(|range| &self.entries[range[0] as usize..range[1] as usize])
    }

    /// The entries of output slot `slot`.
    #[inline]
    pub(crate) fn output_entries(&self, slot: usize) -> &[EntryOf<B>] {
        &self.entries[self.offsets[slot] as usize..self.offsets[slot + 1] as usize]
    }

    /// The number of multiply-adds.
    #[cfg(feature = "gpu")]
    pub(crate) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// The same plan with the sign of every entry whose rhs slot is in `flip` flipped.
    pub(crate) fn with_rhs_signs_flipped(&self, flip: &[bool]) -> Self {
        let entries = self
            .entries
            .iter()
            .map(|e| e.flipped(flip[e.rhs().index()]))
            .collect();
        Self::from_parts(self.output.clone(), self.offsets.to_vec(), entries)
    }

    /// The same entries with each output's negative ones first.
    #[cfg(feature = "simd")]
    pub(crate) fn by_sign(&self) -> &BySign<EntryOf<B>> {
        &self.by_sign
    }

    /// The output coefficients for operands with the plan's blade sets.
    #[inline]
    pub(crate) fn run<T: Coefficient>(&self, lhs: &[T], rhs: &[T]) -> Coefficients<T> {
        let mut out = Coefficients::from_elem(T::zero(), self.offsets.len() - 1);
        let mut start = 0;
        for (slot, &end) in out.iter_mut().zip(&self.offsets[1..]) {
            let mut sum = T::zero();
            for entry in &self.entries[start..end as usize] {
                let product = lhs[entry.lhs().index()] * rhs[entry.rhs().index()];
                if entry.negative() {
                    sum -= product;
                } else {
                    sum += product;
                }
            }
            *slot = sum;
            start = end as usize;
        }
        out
    }
}

impl<B: Sealed> PlanBytes for ProductPlan<B> {
    fn bytes(&self) -> usize {
        let entries = std::mem::size_of_val(&*self.entries);
        // The sign-grouped copy holds the same entries again.
        let copies = if cfg!(feature = "simd") { 2 } else { 1 };
        copies * (entries + std::mem::size_of_val(&*self.offsets))
    }
}

/// A sandwich `M X reverse(M)` with fixed blade sets, as its cached plan has it.
#[derive(Debug)]
pub(crate) enum Sandwich<B: Sealed> {
    /// Merged trilinear terms.
    Merged(SandwichPlan<B>),
    /// The two products `M X` and `(M X) M`, with the reverse of M folded into the signs of the
    /// second, for sandwiches whose terms would pass the triple budget.
    Split {
        /// The plan of `M X`.
        first: Rc<ProductPlan<B>>,
        /// The plan of `(M X) reverse(M)`.
        second: ProductPlan<B>,
    },
}

impl<B: BladeSet> Sandwich<B> {
    /// The sandwich plan from the two product plans of `M X` and `(M X) M`, merged into terms
    /// unless they would expand to more than `budget` triples. The second product keeps the
    /// output blades whose grade is in `kept`.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if one of the product plans would pass the entry cap.
    pub(crate) fn build(
        kept: Grades,
        signature: [u8; 3],
        versor: &B,
        operand: &B,
        budget: usize,
    ) -> Result<Self, PlanError> {
        let first = shared_product_plan(Op::Geometric, Grades::ALL, signature, versor, operand)?;
        let second = shared_product_plan(Op::Geometric, kept, signature, first.output(), versor)?;
        let reversed: Vec<bool> = versor
            .iter()
            .map(|m| Grades::REVERSION.contains(m.grade()))
            .collect();
        if Self::triples(&first, &second) > budget {
            return Ok(Self::Split {
                second: second.with_rhs_signs_flipped(&reversed),
                first,
            });
        }
        Ok(Self::Merged(SandwichPlan::build(
            &first, &second, &reversed,
        )))
    }

    /// The triples `m[i] x[j] m[k]` that expanding `second` applied to `first` gives, before they
    /// are merged.
    pub(crate) fn triples(first: &ProductPlan<B>, second: &ProductPlan<B>) -> usize {
        second
            .outputs()
            .flatten()
            .map(|e| first.output_entries(e.lhs().index()).len())
            .sum()
    }

    /// The output blade set.
    #[inline]
    pub(crate) fn output(&self) -> &B {
        match self {
            Self::Merged(plan) => plan.output(),
            Self::Split { second, .. } => second.output(),
        }
    }

    /// The output coefficients for a versor `m` and operand `x` with the plan's blade sets.
    #[inline]
    pub(crate) fn run<T: Coefficient>(&self, m: &[T], x: &[T]) -> Coefficients<T> {
        match self {
            Self::Merged(plan) => plan.run(m, x),
            Self::Split { first, second } => Self::run_split(first, second, m, x),
        }
    }

    /// The two products of a split sandwich, out of line: they are large, and a sandwich small
    /// enough to be fast is merged.
    #[inline(never)]
    fn run_split<T: Coefficient>(
        first: &ProductPlan<B>,
        second: &ProductPlan<B>,
        m: &[T],
        x: &[T],
    ) -> Coefficients<T> {
        second.run(&first.run(m, x), m)
    }
}

impl<B: Sealed> PlanBytes for Sandwich<B> {
    fn bytes(&self) -> usize {
        match self {
            Self::Merged(plan) => {
                std::mem::size_of_val(&*plan.terms) + std::mem::size_of_val(&*plan.offsets)
            }
            // The first plan belongs to the product cache.
            Self::Split { second, .. } => second.bytes(),
        }
    }
}

/// The sandwich `M X reverse(M)` with fixed blade sets, flattened to trilinear terms.
///
/// Built from the plans of the two geometric products `M X` and `(M X) M`, with the reverse sign
/// of each blade of M folded into the second product's entries. Expanding both products gives
/// terms `± m[i] x[j] m[k]`; since coefficients commute, the terms for (i, j, k) and (k, j, i) are
/// merged, and terms that cancel are dropped, along with output blades whose terms all cancel.
/// For a PGA3D motor applied to a point that leaves 40 terms where the two products have 68
/// pairs.
#[derive(Debug, Clone)]
pub(crate) struct SandwichPlan<B: Sealed> {
    output: B,
    offsets: Box<[u32]>,
    terms: Box<[TermOf<B>]>,
}

impl<B: BladeSet> SandwichPlan<B> {
    /// Merges the terms of `second` applied to `first`, where `reversed[k]` says whether the
    /// reverse of M negates the versor blade in slot k.
    pub(crate) fn build(
        first: &ProductPlan<B>,
        second: &ProductPlan<B>,
        reversed: &[bool],
    ) -> Self {
        // (output slot, i, j, k) with i <= k, and the sign of one triple.
        let mut triples: Vec<([u32; 4], i32)> = Vec::new();
        for (o, entries) in second.outputs().enumerate() {
            for outer in entries {
                let (t, k) = (outer.lhs().index(), outer.rhs().index());
                let outer_negative = outer.negative() ^ reversed[k];
                for inner in first.output_entries(t) {
                    let i = inner.lhs().index();
                    let sign = if outer_negative ^ inner.negative() {
                        -1
                    } else {
                        1
                    };
                    let key = [
                        o as u32,
                        i.min(k) as u32,
                        inner.rhs().index() as u32,
                        i.max(k) as u32,
                    ];
                    triples.push((key, sign));
                }
            }
        }
        triples.sort_unstable_by_key(|(key, _)| *key);

        let mut kept = Vec::new();
        let mut offsets = vec![0_u32];
        let mut terms = Vec::new();
        let mut current = None;
        let mut start = 0;
        while start < triples.len() {
            let key = triples[start].0;
            let mut end = start;
            let mut coefficient = 0;
            while end < triples.len() && triples[end].0 == key {
                coefficient += triples[end].1;
                end += 1;
            }
            start = end;
            if coefficient == 0 {
                continue;
            }
            let [o, first, operand, second] = key;
            if current.is_some_and(|c| c != o) {
                offsets.push(terms.len() as u32);
            }
            if current != Some(o) {
                kept.push(o as usize);
            }
            current = Some(o);
            // Each ordered (i, j, k) lands on exactly one output blade, so a merged term sums at
            // most two of them: the coefficient is -2, -1, 1 or 2.
            let coefficient = i8::try_from(coefficient).expect("a merged term sums two triples");
            terms.push(TermOf::<B>::new(
                first as usize,
                operand as usize,
                second as usize,
                coefficient,
            ));
        }
        if current.is_some() {
            offsets.push(terms.len() as u32);
        }
        let mut kept = kept.into_iter().peekable();
        let output = B::from_sorted(
            second
                .output()
                .iter()
                .enumerate()
                .filter_map(|(slot, o)| kept.next_if_eq(&slot).map(|_| o)),
        );
        Self {
            output,
            offsets: offsets.into(),
            terms: terms.into(),
        }
    }

    /// The output blade set: the blades with at least one term that does not cancel.
    #[inline]
    pub(crate) fn output(&self) -> &B {
        &self.output
    }

    /// The number of terms.
    #[cfg(feature = "gpu")]
    pub(crate) fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// The terms of each output slot, in slot order.
    pub(crate) fn outputs(&self) -> impl ExactSizeIterator<Item = &[TermOf<B>]> + '_ {
        self.offsets
            .windows(2)
            .map(|range| &self.terms[range[0] as usize..range[1] as usize])
    }

    /// The output coefficients for a versor `m` and operand `x` with the plan's blade sets.
    #[inline]
    pub(crate) fn run<T: Coefficient>(&self, m: &[T], x: &[T]) -> Coefficients<T> {
        let mut out = Coefficients::from_elem(T::zero(), self.offsets.len().saturating_sub(1));
        let mut start = 0;
        for (slot, &end) in out
            .iter_mut()
            .zip(self.offsets.get(1..).unwrap_or_default())
        {
            let mut sum = T::zero();
            let terms = &self.terms[start..end as usize];
            start = end as usize;
            for term in terms {
                let product =
                    m[term.first().index()] * x[term.operand().index()] * m[term.second().index()];
                sum += match term.coefficient() {
                    1 => product,
                    -1 => -product,
                    c => T::from(c).expect("small integers are representable") * product,
                };
            }
            *slot = sum;
        }
        out
    }
}

/// A product plan's entries with each output's negative entries first, keeping plan order within
/// a sign, for kernels that sum each sign without branching on it: output k's negative entries
/// are `entries[bounds[2 k]..bounds[2 k + 1]]` and its positive ones
/// `entries[bounds[2 k + 1]..bounds[2 k + 2]]`.
#[cfg(feature = "simd")]
#[derive(Debug, Clone)]
pub(crate) struct BySign<E> {
    bounds: Box<[u32]>,
    entries: Box<[E]>,
}

#[cfg(feature = "simd")]
impl<E: PlanEntry> BySign<E> {
    fn new(offsets: &[u32], entries: &[E]) -> Self {
        let mut bounds = Vec::with_capacity(2 * offsets.len() - 1);
        let mut grouped = Vec::with_capacity(entries.len());
        for range in offsets.windows(2) {
            let output = &entries[range[0] as usize..range[1] as usize];
            bounds.push(grouped.len() as u32);
            grouped.extend(output.iter().filter(|entry| entry.negative()));
            bounds.push(grouped.len() as u32);
            grouped.extend(output.iter().filter(|entry| !entry.negative()));
        }
        bounds.push(grouped.len() as u32);
        Self {
            bounds: bounds.into(),
            entries: grouped.into(),
        }
    }

    /// The `[negative, positive]` entries of each output slot, in slot order.
    pub(crate) fn outputs(&self) -> impl ExactSizeIterator<Item = [&[E]; 2]> + '_ {
        self.bounds.windows(3).step_by(2).map(|bounds| {
            let [start, middle, end] = [bounds[0], bounds[1], bounds[2]].map(|b| b as usize);
            [&self.entries[start..middle], &self.entries[middle..end]]
        })
    }
}
