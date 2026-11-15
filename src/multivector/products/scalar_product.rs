//! The scalar product: the scalar part of the geometric product.

use crate::blade::sealed::Sealed;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::traits::ScalarProduct;

impl<T: Coefficient, M: Metric> ScalarProduct for Multivector<T, M> {
    type Output = T;

    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    fn scalar_product(&self, rhs: &Self) -> T {
        self.assert_same_metric(rhs);
        M::Bits::scalar_product(
            &self.blades,
            &self.coefficients,
            &rhs.blades,
            &rhs.coefficients,
            self.signature(),
        )
    }
}
