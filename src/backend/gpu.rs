//! Batch products on a GPU through wgpu, as compute shaders generated from the cached plans.
//!
//! Every element of a batch runs the same plan: one shared blade structure per batch means no
//! divergence. A specialized shader gives each element one thread; the staged interpreter gives
//! a tile of 32 elements one workgroup, which copies the tile's inputs into workgroup memory once
//! and then sums its outputs from there. Each output coefficient is a fixed sum that no other
//! thread writes, so nothing needs atomics.

mod gpu_backend;
mod gpu_batch;
mod gpu_options;
mod shaders;
mod staged;
mod tree;

pub use gpu_backend::GpuBackend;
pub use gpu_batch::GpuBatch;
pub use gpu_options::{GpuOptions, ShaderMode};
