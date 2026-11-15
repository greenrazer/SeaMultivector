//! The regressive (vee) product: the undual of the outer product of duals.

use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::traits::RegressiveProduct;

impl<T: Coefficient, M: Metric> RegressiveProduct for Multivector<T, M> {
    type Output = Self;

    /// The outer product of the duals, undualized.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    fn regressive_product(&self, rhs: &Self) -> Self {
        use crate::traits::OuterProduct;

        self.assert_same_metric(rhs);
        let mut out = self.dual().outer_product(&rhs.dual());
        out.undualize();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blade::{BladeIndex, BladeSet, BladeTree};
    use crate::metric::Dynamic;
    use crate::multivector::reference;
    use crate::plan::Op;

    /// A small deterministic generator, so failures reproduce.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The regressive product is the undual of the outer product of the duals, here with the
    /// plain outer product of the reference, in signatures with and without null vectors.
    fn check<const N: u8>()
    where
        BladeTree<N>: BladeSet,
    {
        let mut state = 0x1656_67b1_9e37_79f9 ^ u64::from(N);
        let all = (1_u32 << N) - 1;
        for [p, q, r] in [[N, 0, 0], [N - 2, 1, 1], [N - 4, 3, 1]] {
            let metric = Dynamic::<BladeTree<N>>::try_new(p, q, r).unwrap();
            for case in 0..10 {
                let value = |state: &mut u64| {
                    let blades: Vec<_> = (0..12)
                        .map(|k| {
                            // Mostly blades of high grade, which meet in low grades.
                            let bits = all & !(1 << (next(state) % u64::from(N)));
                            (
                                BladeIndex::new(bits & (next(state) as u32 | !0xf)),
                                f64::from(k) - 5.5,
                            )
                        })
                        .collect();
                    Multivector::from_blades(metric, blades).unwrap()
                };
                let (a, b) = (value(&mut state), value(&mut state));
                let mut expected = reference::plain_product(Op::Outer, &a.dual(), &b.dual());
                expected.undualize();
                assert_eq!(
                    a.regressive_product(&b),
                    expected,
                    "({p},{q},{r}) case {case}"
                );
            }
        }
    }

    #[test]
    fn regressive_products_in_high_dimensions_are_undual_outer_dual() {
        check::<7>();
        check::<12>();
        check::<16>();
        check::<18>();
    }
}
