//! Sandwich plans: `M X reverse(M)` with fixed blade sets, as merged trilinear terms or as two
//! product plans.

use std::mem;
use std::rc::Rc;

use super::{Op, PlanBytes, PlanEntry, PlanTerm, ProductPlan, Slot, TermOf, lookup};
use crate::blade::sealed::Sealed;
use crate::blade::{BladeSet, Grades};
use crate::coefficient::{self, Coefficient};
use crate::error::PlanError;

/// A sandwich `M X reverse(M)` with fixed blade sets, as its cached plan has it.
#[derive(Debug)]
pub(crate) enum Sandwich<B: Sealed> {
    /// Merged trilinear terms.
    Merged(SandwichPlan<B>),
    /// The two products `M X` and `(M X) M`, with the reverse of M folded into the signs of the
    /// second, for sandwiches whose terms would pass the triple budget.
    Split {
        /// The plan of `M X`, shared with the product cache that built it.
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
        let first =
            lookup::shared_product_plan(Op::Geometric, Grades::ALL, signature, versor, operand)?;
        let second =
            lookup::shared_product_plan(Op::Geometric, kept, signature, first.output(), versor)?;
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

    /// Writes the output coefficients for a versor `m` and operand `x` with the plan's blade sets
    /// to `out`, which has one slot per output blade.
    #[inline]
    pub(crate) fn run_into<T: Coefficient>(&self, m: &[T], x: &[T], out: &mut [T]) {
        match self {
            Self::Merged(plan) => plan.run_into(m, x, out),
            Self::Split { first, second } => Self::run_split(first, second, (m, x), out),
        }
    }

    /// The two products of a split sandwich, out of line: they are large, and a sandwich small
    /// enough to be fast is merged.
    #[inline(never)]
    fn run_split<T: Coefficient>(
        first: &ProductPlan<B>,
        second: &ProductPlan<B>,
        (m, x): (&[T], &[T]),
        out: &mut [T],
    ) {
        let mut middle = coefficient::zeros(first.output().count_ones() as usize);
        first.run_into(m, x, &mut middle);
        second.run_into(&middle, m, out);
    }
}

impl<B: Sealed> PlanBytes for Sandwich<B> {
    fn bytes(&self) -> usize {
        match self {
            Self::Merged(plan) => mem::size_of_val(&*plan.terms) + mem::size_of_val(&*plan.offsets),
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

    /// Writes the output coefficients for a versor `m` and operand `x` with the plan's blade sets
    /// to `out`, which has one slot per output blade.
    #[inline]
    pub(crate) fn run_into<T: Coefficient>(&self, m: &[T], x: &[T], out: &mut [T]) {
        debug_assert_eq!(
            out.len(),
            self.output.count_ones() as usize,
            "a plan writes one coefficient per output blade"
        );
        let mut start = 0;
        let ends = self.offsets.get(1..).unwrap_or_default();
        for (slot, &end) in out.iter_mut().zip(ends) {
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
    }
}
