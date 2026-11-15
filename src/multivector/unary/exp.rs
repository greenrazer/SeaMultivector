//! The exponential.

use crate::coefficient;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::traits::GeometricProduct;

impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The exponential.
    ///
    /// When the argument squares to a scalar `a²` this is a closed form: `cos a + sin a / a · x`
    /// for `a² < 0`, `cosh a + sinh a / a · x` for `a² > 0`, and `1 + x` for `a² = 0`, which covers
    /// rotors, boosts, translators and simple PGA lines. The result stores the blades of `1 + x`.
    ///
    /// Otherwise it is a 14-term Taylor series after scaling and squaring: the argument is halved
    /// until the sum of its absolute coefficients is at most 1/2, and the series result is squared
    /// as often. That sum bounds every power of the argument (each blade pair lands on one blade
    /// with sign ±1 or 0), so the first omitted term is below 0.5¹⁵/15! ≈ 2·10⁻¹⁷ relative to the
    /// result and the series is exact to `f64` precision. Each squaring can double the rounding
    /// error, so arguments with a large coefficient sum lose about one bit per doubling of that
    /// sum; this is validated against a 50-digit reference for coefficient sums up to 91.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use nalgebra::Vector3;
    /// use seagrass_math::{Multivector, Pga3};
    ///
    /// // A screw motion: rotation and translation about the same axis.
    /// let screw = Multivector::<f64, Pga3>::from_str("-0.5e12 + 2e34").unwrap();
    /// let motor = screw.exp();
    /// let point = Multivector::<f64, Pga3>::new_point(1.0, 0.0, 0.0);
    /// let moved = motor.sandwich(point.as_multivector());
    /// let p = moved.point_to_euclidean();
    /// assert!((p - Vector3::new(1f64.cos(), 1f64.sin(), 4.0)).norm() < 1e-12);
    /// ```
    #[must_use]
    pub fn exp(&self) -> Self {
        let square = self.geometric_product(self);
        // A square that stores no blades is zero: every pair met on a null vector, as for an
        // ideal line in projective geometric algebra.
        if square.is_zero() || square.is_scalar() {
            let alpha = square.scalar();
            return if alpha < T::zero() {
                let a = (-alpha).sqrt();
                let (sin_a, cos_a) = a.sin_cos();
                self * sin_a / a + cos_a
            } else if alpha == T::zero() {
                self + T::one()
            } else {
                let a = alpha.sqrt();
                self * a.sinh() / a + a.cosh()
            };
        }

        let half = coefficient::constant::<T>(0.5);
        let mut l1 = self
            .coefficients
            .iter()
            .fold(T::zero(), |sum, c| sum + c.abs());
        let mut squarings = 0;
        while l1 > half && l1 < T::max_value() {
            l1 *= half;
            squarings += 1;
        }
        let scaled = self * half.powi(squarings);

        let mut power = scaled.geometric_product(&scaled);
        let mut out = &scaled + T::one();
        out += &(&power / coefficient::constant::<T>(2.0));
        let mut factorial = 2.0;
        for n in 3..=14 {
            factorial *= f64::from(n);
            power = power.geometric_product(&scaled);
            out += &(&power / coefficient::constant::<T>(factorial));
        }

        for _ in 0..squarings {
            out = out.geometric_product(&out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blade::{BladeIndex, BladeSet};
    use crate::metric::Dyn18;

    fn euclid18() -> Dyn18 {
        Dyn18::try_new(18, 0, 0).unwrap()
    }

    /// The plane e(2k-1) e(2k) of an 18D algebra, k from 1 to 9.
    fn plane(k: u32) -> BladeIndex {
        BladeIndex::new(0b11 << (2 * k - 2))
    }

    #[test]
    fn a_simple_bivector_in_18d_takes_the_closed_form() {
        let theta: f64 = 0.7;
        let x = Multivector::from_blades(euclid18(), [(plane(9), theta)]).unwrap();
        let rotor = x.exp();
        assert_eq!(rotor.blades().count_ones(), 2);
        assert!((rotor.scalar() - theta.cos()).abs() < 1e-15);
        assert!((rotor.get(plane(9)) - theta.sin()).abs() < 1e-15);
    }

    /// Nine orthogonal planes do not square to a scalar, so the exponential takes the Taylor path,
    /// and it must equal the product of the nine rotors: 2⁹ = 512 blades.
    #[test]
    fn nine_orthogonal_planes_in_18d_exponentiate_to_the_product_of_their_rotors() {
        let thetas: Vec<f64> = (1..=9).map(|k| 0.3 + 0.17 * f64::from(k)).collect();
        let x = Multivector::from_blades(
            euclid18(),
            thetas.iter().zip(1..).map(|(&t, k)| (plane(k), t)),
        )
        .unwrap();
        let mut expected = Multivector::from_scalar(euclid18(), 1.0);
        for (&t, k) in thetas.iter().zip(1..) {
            let rotor = Multivector::from_blades(
                euclid18(),
                [(BladeIndex::SCALAR, t.cos()), (plane(k), t.sin())],
            )
            .unwrap();
            expected = expected.geometric_product(&rotor);
        }
        let got = x.exp();
        assert_eq!(expected.blades().count_ones(), 512);
        assert_eq!(got.blades(), expected.blades());
        // Five squarings after the series lose a few bits each.
        for ((index, g), e) in got.iter().zip(expected.coefficients()) {
            assert!((g - e).abs() < 1e-12, "blade {index}: {g} != {e}");
        }
    }
}
