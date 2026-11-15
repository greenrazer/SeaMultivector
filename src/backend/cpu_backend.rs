//! Runs batch products on the CPU.

use super::Backend;
use crate::batch::{Batch, Product};
use crate::blade::Grades;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

/// Runs batch products on the CPU, optionally on all cores with the `rayon` feature.
///
/// Its buffers are plain [`Batch`] values, and its products equal the single-value products bit
/// for bit.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend {
    parallel: bool,
}

impl CpuBackend {
    /// A backend that runs on the calling thread.
    #[must_use]
    pub fn single_threaded() -> Self {
        Self { parallel: false }
    }

    /// A backend that splits batches across all cores. Without the `rayon` feature it runs on the
    /// calling thread.
    #[must_use]
    pub fn parallel() -> Self {
        Self { parallel: true }
    }
}

impl<T: Coefficient> Backend<T> for CpuBackend {
    type Buffer<M: Metric> = Batch<T, M>;

    fn upload<M: Metric>(&self, batch: &Batch<T, M>) -> Batch<T, M> {
        batch.clone()
    }

    fn download<M: Metric>(&self, buffer: &Batch<T, M>) -> Batch<T, M> {
        buffer.clone()
    }

    fn product_kept<M: Metric>(
        &self,
        op: Product,
        lhs: &Batch<T, M>,
        rhs: &Batch<T, M>,
        grades: Grades,
    ) -> Batch<T, M> {
        lhs.product_with(op, grades, rhs, self.parallel)
    }

    fn sandwich_kept<M: Metric>(
        &self,
        versors: &Batch<T, M>,
        operands: &Batch<T, M>,
        grades: Grades,
    ) -> Batch<T, M> {
        versors.sandwich_with(grades, operands, self.parallel)
    }

    fn product_by_value_kept<M: Metric>(
        &self,
        op: Product,
        value: &Multivector<T, M>,
        rhs: &Batch<T, M>,
        grades: Grades,
    ) -> Batch<T, M> {
        Batch::product_by_value(op, grades, value, rhs, self.parallel)
    }

    fn product_by_value_rhs_kept<M: Metric>(
        &self,
        op: Product,
        lhs: &Batch<T, M>,
        value: &Multivector<T, M>,
        grades: Grades,
    ) -> Batch<T, M> {
        Batch::product_by_value_rhs(op, grades, lhs, value, self.parallel)
    }

    fn sandwich_by_value_kept<M: Metric>(
        &self,
        versor: &Multivector<T, M>,
        operands: &Batch<T, M>,
        grades: Grades,
    ) -> Batch<T, M> {
        Batch::sandwich_by_value(grades, versor, operands, self.parallel)
    }

    fn product_into<M: Metric>(
        &self,
        op: Product,
        lhs: &Batch<T, M>,
        rhs: &Batch<T, M>,
        out: &mut Batch<T, M>,
    ) {
        lhs.product_into(op, Grades::ALL, rhs, out, self.parallel);
    }

    fn sandwich_into<M: Metric>(
        &self,
        versors: &Batch<T, M>,
        operands: &Batch<T, M>,
        out: &mut Batch<T, M>,
    ) {
        versors.sandwich_into(Grades::ALL, operands, out, self.parallel);
    }

    fn finish(&self) {}
}
