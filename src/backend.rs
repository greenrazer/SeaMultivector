//! Where batch products run: on the CPU, with explicit SIMD instructions with the `simd` feature,
//! or on a GPU with the `gpu` feature.

mod backend;
mod cpu_backend;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "simd")]
mod simd_backend;

pub use backend::Backend;
pub use cpu_backend::CpuBackend;
#[cfg(feature = "gpu")]
pub use gpu::{GpuBackend, GpuBatch, GpuOptions, ShaderMode};
#[cfg(feature = "simd")]
pub use simd_backend::SimdBackend;
