//! The left contraction.

use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::plan::Op;
use crate::traits::LeftContraction;

impl<T: Coefficient, M: Metric> LeftContraction for Multivector<T, M> {
    type Output = Self;

    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    #[inline]
    fn left_contraction(&self, rhs: &Self) -> Self {
        self.planned_product(Op::LeftContraction, rhs)
    }
}
