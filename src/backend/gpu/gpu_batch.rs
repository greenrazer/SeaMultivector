//! Batches held by the GPU backend.

use std::ops::Range;

use crate::batch::Batch;
use crate::blade::BladeSet;
use crate::metric::Metric;

/// Where a [`GpuBatch`] keeps its coefficients.
#[derive(Debug)]
pub(super) enum Data<M: Metric> {
    /// Small batches stay in host memory and run on the CPU.
    Host(Batch<f32, M>),
    /// Planes in device memory, laid out like [`Batch::planes`], one buffer per range of
    /// [`GpuBatch::chunk`] elements: one buffer unless the batch passes the binding limit.
    Device(Vec<wgpu::Buffer>),
}

/// A batch held by a [`GpuBackend`](crate::GpuBackend): in device memory, or in host memory
/// when it is smaller than [`GpuOptions::min_batch`](crate::GpuOptions::min_batch).
#[derive(Debug)]
pub struct GpuBatch<M: Metric> {
    pub(super) metric: M,
    pub(super) blades: M::Bits,
    pub(super) len: usize,
    /// The elements per device buffer; `len` with one buffer.
    pub(super) chunk: usize,
    pub(super) data: Data<M>,
}

impl<M: Metric> GpuBatch<M> {
    /// The number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the batch has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The blades every element stores.
    #[must_use]
    pub fn blades(&self) -> &M::Bits {
        &self.blades
    }

    /// The metric.
    #[must_use]
    pub fn metric(&self) -> M {
        self.metric
    }

    /// Whether the coefficients live in device memory, rather than on the host because the batch
    /// is small.
    #[must_use]
    pub fn is_on_device(&self) -> bool {
        matches!(self.data, Data::Device(_))
    }

    pub(super) fn assert_matches(&self, rhs: &Self) {
        assert_eq!(self.metric, rhs.metric, "batches have different metrics");
        assert_eq!(self.len, rhs.len, "batches have different lengths");
    }

    /// A batch that stays in host memory.
    pub(super) fn on_host(batch: Batch<f32, M>) -> Self {
        Self {
            metric: batch.metric(),
            blades: batch.blades().clone(),
            len: batch.len(),
            chunk: batch.len(),
            data: Data::Host(batch),
        }
    }

    /// The planes per element.
    pub(super) fn planes(&self) -> u32 {
        self.blades.count_ones()
    }

    /// The elements per buffer, when the batch is split over several.
    pub(super) fn split(&self) -> Option<usize> {
        matches!(&self.data, Data::Device(buffers) if buffers.len() > 1).then_some(self.chunk)
    }
}

/// The ranges of `chunk` elements, the last shorter, that cover `len` elements.
pub(super) fn ranges(len: usize, chunk: usize) -> impl Iterator<Item = Range<usize>> {
    (0..len)
        .step_by(chunk.max(1))
        .map(move |start| start..(start + chunk).min(len))
}
