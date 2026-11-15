//! The inner product: the left plus the right contraction.

use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::plan::Op;
use crate::traits::InnerProduct;

impl<T: Coefficient, M: Metric> InnerProduct for Multivector<T, M> {
    type Output = Self;

    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    #[inline]
    fn inner_product(&self, rhs: &Self) -> Self {
        self.planned_product(Op::Inner, rhs)
    }
}
