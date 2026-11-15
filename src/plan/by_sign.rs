//! Plan entries grouped by sign, for the SIMD kernels.

use super::PlanEntry;

/// A product plan's entries with each output's negative entries first, keeping plan order within
/// a sign, for kernels that sum each sign without branching on it: output k's negative entries
/// are `entries[bounds[2 k]..bounds[2 k + 1]]` and its positive ones
/// `entries[bounds[2 k + 1]..bounds[2 k + 2]]`.
#[cfg(feature = "simd")]
#[derive(Debug, Clone)]
pub(crate) struct BySign<E> {
    bounds: Box<[u32]>,
    entries: Box<[E]>,
}

#[cfg(feature = "simd")]
impl<E: PlanEntry> BySign<E> {
    pub(super) fn new(offsets: &[u32], entries: &[E]) -> Self {
        let mut bounds = Vec::with_capacity(2 * offsets.len() - 1);
        let mut grouped = Vec::with_capacity(entries.len());
        for range in offsets.windows(2) {
            let output = &entries[range[0] as usize..range[1] as usize];
            bounds.push(grouped.len() as u32);
            grouped.extend(output.iter().filter(|entry| entry.negative()));
            bounds.push(grouped.len() as u32);
            grouped.extend(output.iter().filter(|entry| !entry.negative()));
        }
        bounds.push(grouped.len() as u32);
        Self {
            bounds: bounds.into(),
            entries: grouped.into(),
        }
    }

    /// The `[negative, positive]` entries of each output slot, in slot order.
    pub(crate) fn outputs(&self) -> impl ExactSizeIterator<Item = [&[E]; 2]> + '_ {
        self.bounds.windows(3).step_by(2).map(|bounds| {
            let [start, middle, end] = [bounds[0], bounds[1], bounds[2]].map(|b| b as usize);
            [&self.entries[start..middle], &self.entries[middle..end]]
        })
    }
}
