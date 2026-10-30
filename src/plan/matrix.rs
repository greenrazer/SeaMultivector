//! Products and sandwiches with one operand fixed: linear maps of the other operand.
//!
//! When every element of a batch meets the same value, the plan's multiply-adds can be summed
//! with that value once, leaving a matrix from the batch's coefficients to the output's. A
//! product's matrix has one nonzero per plan entry and halves the input traffic; a sandwich's sums
//! its terms, so an 18D rotor on vectors keeping grade 1 is an 18 × 18 matrix in place of 7,974
//! terms.

use super::{EntryOf, PlanEntry, PlanTerm, ProductPlan, Sandwich, Slot};
use crate::blade::BladeSet;
use crate::coefficient::Coefficient;

/// A product or sandwich with one operand fixed, as a sparse matrix with one row per output
/// blade: `out[k] = Σ c x[slot]` over row k's `(slot, c)` pairs.
#[derive(Debug, Clone)]
pub(crate) struct ValueMatrix<T, B> {
    output: B,
    /// Row k is `entries[offsets[k]..offsets[k + 1]]`.
    offsets: Vec<u32>,
    entries: Vec<(u32, T)>,
}

impl<T: Coefficient, B: BladeSet> ValueMatrix<T, B> {
    /// `op(value, x)` for operands with the plan's rhs blades: each entry `± value[lhs] x[rhs]`
    /// becomes the pair `(rhs, ± value[lhs])`, in plan order.
    pub(crate) fn of_lhs(plan: &ProductPlan<B>, value: &[T]) -> Self {
        Self::of_product(plan, |e| (e.rhs().index(), value[e.lhs().index()]))
    }

    /// `op(x, value)` for operands with the plan's lhs blades.
    pub(crate) fn of_rhs(plan: &ProductPlan<B>, value: &[T]) -> Self {
        Self::of_product(plan, |e| (e.lhs().index(), value[e.rhs().index()]))
    }

    fn of_product(plan: &ProductPlan<B>, pair: impl Fn(&EntryOf<B>) -> (usize, T)) -> Self {
        let mut offsets = vec![0];
        let mut entries = Vec::new();
        for row in plan.outputs() {
            for e in row {
                let (slot, c) = pair(e);
                entries.push((slot as u32, if e.negative() { -c } else { c }));
            }
            offsets.push(entries.len() as u32);
        }
        Self {
            output: plan.output().clone(),
            offsets,
            entries,
        }
    }

    /// The sandwich `m x reverse(m)` for a versor `m` and operands with `operand_slots` blades:
    /// row k sums, per operand slot, the versor factors of output k's terms.
    pub(crate) fn of_sandwich(plan: &Sandwich<B>, m: &[T], operand_slots: usize) -> Self {
        let mut row = Row::new(operand_slots);
        let mut offsets = vec![0];
        let mut entries = Vec::new();
        match plan {
            Sandwich::Merged(plan) => {
                for terms in plan.outputs() {
                    for t in terms {
                        let c = T::from(t.coefficient()).expect("small integers are representable");
                        row.add(
                            t.operand().index(),
                            c * m[t.first().index()] * m[t.second().index()],
                        );
                    }
                    row.drain_into(&mut entries);
                    offsets.push(entries.len() as u32);
                }
            }
            // `(M X) reverse(M)`: an entry of the second plan times the first plan's entries of
            // its lhs slot, each `± m[i] x[j]`.
            Sandwich::Split { first, second } => {
                for outer_entries in second.outputs() {
                    for outer in outer_entries {
                        let k = m[outer.rhs().index()];
                        let k = if outer.negative() { -k } else { k };
                        for inner in first.output_entries(outer.lhs().index()) {
                            let i = m[inner.lhs().index()];
                            let i = if inner.negative() { -i } else { i };
                            row.add(inner.rhs().index(), k * i);
                        }
                    }
                    row.drain_into(&mut entries);
                    offsets.push(entries.len() as u32);
                }
            }
        }
        Self {
            output: plan.output().clone(),
            offsets,
            entries,
        }
    }

    /// The output blades.
    pub(crate) fn output(&self) -> &B {
        &self.output
    }

    /// Each output's `(slot, coefficient)` pairs.
    pub(crate) fn rows(&self) -> impl ExactSizeIterator<Item = &[(u32, T)]> + '_ {
        self.offsets
            .windows(2)
            .map(|range| &self.entries[range[0] as usize..range[1] as usize])
    }

    /// The number of nonzeros: stored pairs, whatever their value.
    #[cfg(any(test, feature = "gpu"))]
    pub(crate) fn nonzeros(&self) -> usize {
        self.entries.len()
    }
}

/// One matrix row being summed: a dense accumulator over the operand's slots, and the slots
/// touched so far.
struct Row<T> {
    sums: Vec<T>,
    seen: Vec<bool>,
    touched: Vec<u32>,
}

impl<T: Coefficient> Row<T> {
    fn new(slots: usize) -> Self {
        Self {
            sums: vec![T::zero(); slots],
            seen: vec![false; slots],
            touched: Vec::new(),
        }
    }

    fn add(&mut self, slot: usize, c: T) {
        if !self.seen[slot] {
            self.seen[slot] = true;
            self.touched.push(slot as u32);
        }
        self.sums[slot] += c;
    }

    /// Appends the row's pairs in slot order and clears it.
    fn drain_into(&mut self, entries: &mut Vec<(u32, T)>) {
        self.touched.sort_unstable();
        for &slot in &self.touched {
            let slot_index = slot as usize;
            entries.push((
                slot,
                std::mem::replace(&mut self.sums[slot_index], T::zero()),
            ));
            self.seen[slot_index] = false;
        }
        self.touched.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::blade::sealed::Sealed;
    use crate::blade::{BladeIndex, BladeTree, Grades};

    /// Every 18D blade whose grade is in `grades`.
    fn grades_18(grades: &[u32]) -> BladeTree<18> {
        BladeTree::from_sorted(
            (0..1_u32 << 18)
                .filter(|bits| grades.contains(&bits.count_ones()))
                .map(BladeIndex::new),
        )
    }

    /// Coefficients that vary and never vanish.
    fn values(blades: &BladeTree<18>) -> Vec<f64> {
        (0..blades.count_ones())
            .map(|k| 0.5 + f64::from(k % 13) / 8.0)
            .collect()
    }

    /// The matrix as a map from (output blade, operand slot) to coefficient.
    fn entries(matrix: &ValueMatrix<f64, BladeTree<18>>) -> BTreeMap<(u32, u32), f64> {
        matrix
            .output()
            .iter()
            .zip(matrix.rows())
            .flat_map(|(blade, row)| row.iter().map(move |&(slot, c)| ((blade.bits(), slot), c)))
            .collect()
    }

    /// The nonzeros of `research.md` 8.5 for the rotor scalar plus bivector in (17, 1, 0), and the
    /// same matrices from merged terms and from two products. Merging drops the pairs whose terms
    /// cancel, which the two products keep as sums near zero.
    #[test]
    fn sandwich_matrices_reproduce_the_measured_nonzeros() {
        let signature = [17, 1, 0];
        let (vector, bivector, rotor) = (grades_18(&[1]), grades_18(&[2]), grades_18(&[0, 2]));
        let m = values(&rotor);
        let matrix = |operand: &BladeTree<18>, kept, budget| {
            let plan = Sandwich::build(kept, signature, &rotor, operand, budget).unwrap();
            ValueMatrix::of_sandwich(&plan, &m, operand.count_ones() as usize)
        };
        let cases = [
            (&vector, Grades::ALL, 43_164),
            (&vector, Grades::only(1), 324),
            (&bivector, Grades::only(2), 23_409),
        ];
        for (operand, kept, nonzeros) in cases {
            let merged = matrix(operand, kept, usize::MAX);
            assert_eq!(merged.nonzeros(), nonzeros, "{kept:?}");
            let (merged, split) = (entries(&merged), entries(&matrix(operand, kept, 0)));
            for key in merged.keys().chain(split.keys()) {
                let (x, y) = (
                    merged.get(key).copied().unwrap_or(0.0),
                    split.get(key).copied().unwrap_or(0.0),
                );
                assert!(
                    (x - y).abs() <= 1e-9 * x.abs().max(1.0),
                    "{kept:?} at {key:?}: {x} != {y}"
                );
            }
        }
    }
}
