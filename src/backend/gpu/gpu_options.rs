//! The options a GPU backend is created with.

/// How the GPU backend turns a plan into a shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ShaderMode {
    /// One shader per plan, with every multiply-add written out. Compiling one takes about 10 ms
    /// the first time a structure pair is seen; it is then cached.
    #[default]
    Specialized,
    /// One shader for every plan, which reads the plan from a buffer. Each workgroup copies the
    /// inputs of 32 elements into workgroup memory once and sums their outputs from there. It
    /// never compiles anything new, and runs at a fraction of the specialized shaders' speed.
    Interpreted,
}

/// Options for [`GpuBackend::try_new_with_options`](super::GpuBackend::try_new_with_options).
#[derive(Debug, Clone)]
pub struct GpuOptions {
    /// How plans become shaders.
    pub mode: ShaderMode,
    /// Batches with fewer elements stay on the CPU, where launching a GPU dispatch (about 15 µs)
    /// would cost more than the work.
    pub min_batch: usize,
    /// The wgpu backends to try, in order. `None` reads `WGPU_BACKEND` if set and otherwise tries
    /// Vulkan, Metal, DX12 and OpenGL.
    pub backends: Option<Vec<wgpu::Backends>>,
    /// Ask for the software adapter (lavapipe, WARP) instead of a GPU, for testing.
    pub force_fallback_adapter: bool,
    /// The most multiply-adds (or sandwich terms) a plan may have for
    /// [`ShaderMode::Specialized`] to write it out as its own shader. Larger plans of 7D to 18D
    /// products run on the tree kernel, and other large plans on the interpreter. Compile time
    /// grows faster than the plan: 2,754 entries compile in under a second, 14,688 in over ten.
    pub max_specialized_entries: usize,
    /// Whether to read the tree kernel's tasks 32 at a time with subgroup shuffles when the
    /// adapter offers subgroups. Off, tasks are read one at a time, as on adapters without them.
    pub subgroups: bool,
    /// The workgroup memory the staged kernels may use, in bytes, when less than the adapter's
    /// limit. A workgroup stages its inputs for 32 elements, so 16 KiB holds 128 coefficients per
    /// element and 48 KiB 384; products whose inputs do not fit are cut into groups.
    pub workgroup_memory: Option<u32>,
    /// The largest buffer a dispatch may bind, in bytes, when less than the adapter's limits. A
    /// batch whose planes would pass it is kept in ranges of elements, a buffer each, and runs as
    /// one dispatch per range; a small value splits small batches, for testing.
    pub max_binding_size: Option<u64>,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            mode: ShaderMode::Specialized,
            min_batch: 20_000,
            backends: None,
            force_fallback_adapter: false,
            max_specialized_entries: 4_096,
            subgroups: true,
            workgroup_memory: None,
            max_binding_size: None,
        }
    }
}
