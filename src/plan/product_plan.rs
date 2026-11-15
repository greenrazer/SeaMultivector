//! Product plans: a bilinear product with fixed operand blade sets, as multiply-adds between
//! coefficient slots.

use std::mem;

#[cfg(feature = "simd")]
use super::BySign;
use super::{Entry, EntryOf, Op, PlanBytes, PlanEntry, Slot};
use crate::blade::sealed::Sealed;
use crate::blade::{BladeIndex, BladeSet, Grades, WordSet};
use crate::coefficient::{Coefficient, Coefficients};
use crate::metric::ProductConstants;

/// The most entries a product plan may have: 2²⁴, 128 MiB of 8-byte entries. Plans of 3D to 6D
/// products have at most 64² = 4,096.
pub(crate) const ENTRY_CAP: usize = 1 << 24;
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
        debug_assert_eq!(
            offsets.len(),
            output.count_ones() as usize + 1,
            "a plan has an offset per output slot plus one for the end"
        );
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
        let entries = mem::size_of_val(&*self.entries);
        // The sign-grouped copy holds the same entries again.
        let copies = if cfg!(feature = "simd") { 2 } else { 1 };
        copies * (entries + mem::size_of_val(&*self.offsets))
    }
}
