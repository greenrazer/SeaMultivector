//! Products and sandwiches that return the planner's error instead of panicking.

use crate::batch::Product;
use crate::blade::Grades;
use crate::coefficient::Coefficient;
use crate::error::PlanError;
use crate::metric::Metric;
use crate::multivector::Multivector;

/// Products that return the planner's error instead of panicking.
///
/// A plan lists every multiply-add of a product, so products of dense high-dimensional values
/// have plans too large to build; the planner refuses plans above a cap (see [`PlanError`]). The
/// operators and the product traits panic with the error's message, and these methods return it.
impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The product `op(self, rhs)`.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if the product's plan would pass the entry cap.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector, Product};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("e1 + 2e2").unwrap();
    /// let b = Multivector::<f64, Euclid3>::from_str("e3").unwrap();
    /// assert_eq!(a.try_product(Product::Outer, &b), Ok(&a ^ &b));
    /// ```
    pub fn try_product(&self, op: Product, rhs: &Self) -> Result<Self, PlanError> {
        self.try_product_kept(op, rhs, Grades::ALL)
    }

    /// The sandwich product `self * x * reverse(self)`, as [`sandwich`](Self::sandwich)
    /// computes it.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if one of the sandwich's product plans would pass the entry cap.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let rotor = Multivector::<f64, Euclid3>::from_str("0.6 + 0.8e12").unwrap();
    /// let x = Multivector::<f64, Euclid3>::from_str("e1").unwrap();
    /// assert_eq!(rotor.try_sandwich(&x), Ok(rotor.sandwich(&x)));
    /// ```
    pub fn try_sandwich(&self, x: &Self) -> Result<Self, PlanError> {
        self.try_sandwich_kept(x, Grades::ALL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blade::{BladeIndex, BladeTree};
    use crate::metric::Dynamic;
    use crate::plan::ENTRY_CAP;

    /// An 18D value of 65 full leaves: 4,160 blades, whose square has 65² · 4,096 pairs, more
    /// than the cap.
    fn dense() -> Multivector<f64, Dynamic<BladeTree<18>>> {
        let metric = Dynamic::try_new(18, 0, 0).unwrap();
        let blades = (0..65_u32)
            .flat_map(|leaf| (0..64).map(move |k| (BladeIndex::new(leaf << 6 | k), 1.0)));
        Multivector::from_blades(metric, blades).unwrap()
    }

    #[test]
    fn products_above_the_entry_cap_return_an_error() {
        let a = dense();
        let err = a.try_product(Product::Geometric, &a).unwrap_err();
        assert!(
            matches!(err, PlanError::TooLarge { entries, cap: ENTRY_CAP } if entries > ENTRY_CAP),
            "{err:?}"
        );
        assert!(a.try_sandwich(&a).is_err());
    }

    #[test]
    #[should_panic(expected = "plan entries, more than the cap of 16777216")]
    fn operators_above_the_entry_cap_panic_with_the_count() {
        let a = dense();
        let _ = &a * &a;
    }
}
