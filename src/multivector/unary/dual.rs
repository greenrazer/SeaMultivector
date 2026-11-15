//! Duals and complements.

use crate::blade::BladeSet;
use crate::blade::sealed::{Complement, Sealed};
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

/// Duals and complements are a bit reversal plus a sign mask.
///
/// Blade i's complement has index `2^n - 1 - i`, every bit flipped, and since the bitset holds
/// exactly 2^n bits, `reverse_bits` sends position i there. Coefficients are packed in index
/// order, so reversing them puts each in its complement's slot. No product with the
/// pseudoscalar is involved, which is why the dual also works when the pseudoscalar has no
/// inverse, as in projective geometric algebra.
impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The metric-free dual: every blade moved to its complement, with no sign changes.
    #[must_use]
    pub fn poincare_dual(&self) -> Self {
        let mut out = self.clone();
        out.poincare_dualize();
        out
    }

    /// Replaces the value with its [`poincare_dual`](Self::poincare_dual).
    pub fn poincare_dualize(&mut self) {
        self.blades = self.blades.reverse_bits();
        self.coefficients.reverse();
    }

    /// The right complement r of each blade x, defined by `r ^ x = I`.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{BladeIndex, Multivector, Pga3};
    ///
    /// let e1 = Multivector::<f64, Pga3>::basis(Pga3::default(), BladeIndex::E1);
    /// let r = e1.right_complemented();
    /// assert_eq!(r.to_string(), "3,0,1>-e234");
    /// assert_eq!((&r ^ &e1).to_string(), "3,0,1>e1234");
    /// ```
    #[must_use]
    pub fn right_complemented(&self) -> Self {
        let mut out = self.poincare_dual();
        out.negate_complement(Complement::Right);
        out
    }

    /// Replaces the value with its [`right_complemented`](Self::right_complemented) form.
    pub fn right_complement(&mut self) {
        self.poincare_dualize();
        self.negate_complement(Complement::Right);
    }

    /// The left complement l of each blade x, defined by `x ^ l = I`.
    #[must_use]
    pub fn left_complemented(&self) -> Self {
        let mut out = self.poincare_dual();
        out.negate_complement(Complement::Left);
        out
    }

    /// Replaces the value with its [`left_complemented`](Self::left_complemented) form.
    pub fn left_complement(&mut self) {
        self.poincare_dualize();
        self.negate_complement(Complement::Left);
    }

    /// The dual. Without null vectors it is `self * I⁻¹`; with null vectors, where I has no
    /// inverse, it is the [right complement](Self::right_complemented).
    #[must_use]
    pub fn dual(&self) -> Self {
        let mut out = self.poincare_dual();
        out.apply_dual_signs(/* inverse= */ false);
        out
    }

    /// Replaces the value with its [`dual`](Self::dual).
    pub fn dualize(&mut self) {
        self.poincare_dualize();
        self.apply_dual_signs(/* inverse= */ false);
    }

    /// The inverse of [`dual`](Self::dual): `self * I` without null vectors, the left complement
    /// with them.
    #[must_use]
    pub fn undual(&self) -> Self {
        let mut out = self.poincare_dual();
        out.apply_dual_signs(/* inverse= */ true);
        out
    }

    /// Replaces the value with its [`undual`](Self::undual).
    pub fn undualize(&mut self) {
        self.poincare_dualize();
        self.apply_dual_signs(/* inverse= */ true);
    }

    fn apply_dual_signs(&mut self, inverse: bool) {
        let complement = match (self.metric.zero() > 0, inverse) {
            (true, false) => Complement::Right,
            (true, true) => Complement::Left,
            (false, _) => Complement::Dual { inverse },
        };
        self.negate_complement(complement);
    }

    /// Negates the coefficients that `complement` negates after the bit reversal.
    fn negate_complement(&mut self, complement: Complement) {
        let signature = self.signature();
        self.blades
            .negate_complement(&mut self.coefficients, complement, signature);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blade::{BladeIndex, BladeTree};
    use crate::metric::Dynamic;
    use crate::traits::{GeometricProduct, OuterProduct};

    /// A small deterministic generator, so failures reproduce.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// The complements and duals of random blades of random signatures agree with their
    /// definitions through the products, which step 4 tests against the plain reference. The
    /// pseudoscalar differs between dimensions, so a 6D value embedded higher up is no check here.
    fn check<const N: u8>(cases: usize)
    where
        BladeTree<N>: BladeSet,
    {
        let mut rng = XorShift(0xc2b2_ae3d_27d4_eb4f ^ u64::from(N));
        let all = (1_u32 << N) - 1;
        for case in 0..cases {
            let p = (rng.next() % (u64::from(N) + 1)) as u8;
            let q = (rng.next() % (u64::from(N - p) + 1)) as u8;
            let r = N - p - q;
            let metric = Dynamic::<BladeTree<N>>::try_new(p, q, r).unwrap();
            let pseudoscalar = Multivector::<f64, _>::basis(metric, BladeIndex::new(all));
            let what = format!("({p},{q},{r}) case {case}");
            for _ in 0..8 {
                let x =
                    Multivector::<f64, _>::basis(metric, BladeIndex::new(rng.next() as u32 & all));
                assert_eq!(
                    x.right_complemented().outer_product(&x),
                    pseudoscalar,
                    "{what}: right"
                );
                assert_eq!(
                    x.outer_product(&x.left_complemented()),
                    pseudoscalar,
                    "{what}: left"
                );
                if r == 0 {
                    // I⁻¹ is ±I, as I I = ±1.
                    let square = pseudoscalar.geometric_product(&pseudoscalar).scalar();
                    let inverse = &pseudoscalar * square;
                    assert_eq!(x.dual(), x.geometric_product(&inverse), "{what}: dual");
                    assert_eq!(
                        x.undual(),
                        x.geometric_product(&pseudoscalar),
                        "{what}: undual"
                    );
                } else {
                    assert_eq!(x.dual(), x.right_complemented(), "{what}: dual");
                }
            }
            // The undual of the dual is the value, for sums of blades too.
            let blades: Vec<_> = (0..20)
                .map(|k| (BladeIndex::new(rng.next() as u32 & all), f64::from(k) - 7.5))
                .collect();
            let x = Multivector::from_blades(metric, blades).unwrap();
            assert_eq!(x.dual().undual(), x, "{what}: undual of dual");
            assert_eq!(
                x.poincare_dual().poincare_dual(),
                x,
                "{what}: reversal twice"
            );
        }
    }

    #[test]
    fn complements_and_duals_match_their_definitions_in_7d_to_12d() {
        check::<7>(30);
        check::<9>(30);
        check::<10>(30);
        check::<12>(30);
    }

    #[test]
    fn complements_and_duals_match_their_definitions_in_13d_to_18d() {
        check::<13>(30);
        check::<15>(30);
        check::<16>(30);
        check::<17>(30);
        check::<18>(30);
    }
}
