//! The GPU backend: a wgpu device, the kernels compiled for it, and the products it queues.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt::{self, Debug, Formatter};
use std::ops::Range;
use std::ptr;
use std::rc::Rc;
use std::sync::mpsc;

use smallvec::SmallVec;

use super::gpu_batch::{self, Data, GpuBatch};
use super::gpu_options::{GpuOptions, ShaderMode};
use super::shaders::{self, MAX_BUDGET, MAX_GROUPS, TILE};
use super::{staged, tree};
use crate::backend::Backend;
use crate::batch::{Batch, Product};
use crate::blade::sealed::Sealed;
use crate::blade::{BladeSet, Grades};
use crate::error::GpuError;
use crate::metric::{self, Metric};
use crate::multivector::Multivector;
use crate::plan::{self, Op, ProductPlan, Sandwich, TreePlan, ValueMatrix};

/// A compiled shader and the layout of its bindings.
#[derive(Debug)]
struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// What a specialized shader or an interpreter plan buffer depends on. The backend serves every
/// metric, so the operands' structures are kept as words: one for a 3D to 6D bitset, a tree's
/// words in level order above.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShaderKey {
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: SmallVec<[u64; 1]>,
    rhs: SmallVec<[u64; 1]>,
}

/// A compiled shader: one per plan when specialized, or one of the shared ones.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum KernelKey {
    /// The shader written out for one plan.
    Specialized(ShaderKey),
    /// The shader written out for the structure of a product or sandwich with one operand
    /// fixed, whose coefficients it reads from a buffer; `true` when the fixed operand is the
    /// product's right one.
    Matrix(ShaderKey, bool),
    /// The staged interpreter of every product plan, or of every sandwich plan, staging up to
    /// a number of planes.
    Staged(staged::Kind, u32),
    /// The pass that adds the partial sums of split outputs.
    Reduction,
    /// The tree kernel of a signature, with the first `size` leaf plans of its library, staging
    /// up to `planes` planes.
    Tree {
        signature: [u8; 3],
        size: usize,
        planes: u32,
    },
}

/// Which kernel runs a plan's buffer, so that one plan can have a buffer for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Route {
    /// The staged interpreter, on the flat plan.
    Staged,
    /// The tree kernel, on the tree plan.
    Tree,
    /// The staged interpreter on the second product of a sandwich run as two products.
    SplitSecond,
    /// The tree kernel on the second product of a sandwich run as two products.
    TreeSplitSecond,
}

/// A plan laid out for a staged kernel, on the device: its buffer, its staging groups, and for
/// plans with split outputs, the rows of partial sums and the reduction pass's buffer.
#[derive(Debug)]
struct StagedPlan {
    words: wgpu::Buffer,
    groups: u32,
    /// The planes per element its kernel stages: its widest group's, rounded up to a whole
    /// number of 32, so that a few kernels serve every plan.
    planes: u32,
    partial_rows: u32,
    reduction: Option<wgpu::Buffer>,
}

/// A plan laid out for a staged kernel, before it goes to the device.
#[derive(Debug)]
struct StagedLayout {
    words: Vec<u8>,
    groups: u32,
    staged: u32,
    partial_rows: u32,
    reductions: Vec<staged::Reduction>,
    outputs: u32,
}

impl StagedLayout {
    fn of_staged(layout: staged::Layout, outputs: u32) -> Self {
        Self {
            words: bytemuck::cast_slice(&layout.words).to_vec(),
            groups: layout.groups,
            staged: layout.staged,
            partial_rows: layout.partial_rows,
            reductions: layout.reductions,
            outputs,
        }
    }

    fn of_tree(layout: tree::TreeLayout, outputs: u32) -> Self {
        Self {
            words: bytemuck::cast_slice(&layout.words).to_vec(),
            groups: layout.groups,
            staged: layout.staged,
            partial_rows: layout.partial_rows,
            reductions: layout.reductions,
            outputs,
        }
    }
}

/// Timestamp queries around the passes recorded while timing.
#[derive(Debug)]
struct Timing {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
    passes: Cell<u32>,
}

/// Runs batch products on a GPU through wgpu, in `f32`.
///
/// Buffers live in device memory, products are queued into one command encoder, and only
/// [`download`](Backend::download) and [`finish`](Backend::finish) submit and wait, so a chain of
/// products stays on the GPU. Batches smaller than [`GpuOptions::min_batch`] are kept and
/// computed on the CPU.
///
/// # Examples
///
/// ```no_run
/// use nalgebra::Vector3;
/// use seagrass_math::{Backend, Batch, GpuBackend, Motor, Pga3};
///
/// let gpu = GpuBackend::try_new().expect("a GPU");
/// let motors = Batch::from_values(Pga3::default(), &vec![Motor::<f32, Pga3>::new_translation_motor(1.0, 0.0, 0.0); 100_000]);
/// let points = Batch::<f32, Pga3>::from_points(&vec![Vector3::new(0.0, 2.0, 0.0); 100_000]);
/// let moved = gpu.sandwich(&gpu.upload(&motors), &gpu.upload(&points));
/// assert_eq!(gpu.download(&moved).points_to_euclidean()[0], Vector3::new(1.0, 2.0, 0.0));
/// ```
pub struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    options: GpuOptions,
    timestamp_period: f32,
    // Kernels and plan buffers are shared with the work queued on them, which outlives the
    // borrow of these caches.
    kernels: RefCell<HashMap<KernelKey, Rc<Kernel>>>,
    plan_buffers: RefCell<HashMap<(ShaderKey, Route), Rc<StagedPlan>>>,
    /// Each signature's leaf plans, as the tree kernel numbers them.
    libraries: RefCell<HashMap<[u8; 3], tree::Library>>,
    /// The planes per element the staged kernels stage.
    budget: u32,
    /// The largest buffer a dispatch binds, in bytes.
    binding: u64,
    /// Whether the device runs subgroup operations.
    subgroups: bool,
    /// A buffer bound where a kernel's partial sums go when a plan has none.
    scratch: wgpu::Buffer,
    /// The partial sums of split outputs, grown to the largest dispatch's and shared by all.
    partials: RefCell<Option<wgpu::Buffer>>,
    encoder: RefCell<Option<wgpu::CommandEncoder>>,
    timing: Option<Timing>,
    timing_active: Cell<bool>,
}

impl Debug for GpuBackend {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBackend")
            .field("adapter", &self.info.name)
            .field("backend", &self.info.backend)
            .finish()
    }
}

impl GpuBackend {
    /// A backend on the first GPU found, with default options.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] if no backend offers an adapter and a device.
    pub fn try_new() -> Result<Self, GpuError> {
        Self::try_new_with_options(GpuOptions::default())
    }

    /// A backend with the given options.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] if no backend offers an adapter and a device.
    pub fn try_new_with_options(options: GpuOptions) -> Result<Self, GpuError> {
        let candidates = match (&options.backends, wgpu::Backends::from_env()) {
            (Some(list), _) => list.clone(),
            (None, Some(from_env)) => vec![from_env],
            (None, None) => {
                vec![
                    wgpu::Backends::VULKAN,
                    wgpu::Backends::METAL,
                    wgpu::Backends::DX12,
                    wgpu::Backends::GL,
                ]
            }
        };
        let mut reasons = Vec::new();
        for backends in candidates {
            match Self::open(backends, &options) {
                Ok((device, queue, info, features)) => {
                    let timing = features
                        .contains(wgpu::Features::TIMESTAMP_QUERY)
                        .then(|| Timing::new(&device));
                    let timestamp_period = queue.get_timestamp_period();
                    let limits = device.limits();
                    let memory = limits.max_compute_workgroup_storage_size;
                    let memory = options.workgroup_memory.map_or(memory, |m| m.min(memory));
                    let binding = limits
                        .max_storage_buffer_binding_size
                        .min(limits.max_buffer_size);
                    let binding = options.max_binding_size.map_or(binding, |b| b.min(binding));
                    let scratch = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("seagrass scratch"),
                        size: 4,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    // A row of 32 lanes maps onto one subgroup only when every subgroup is 32
                    // wide; adapters whose size varies, or differs, read tasks one at a time.
                    let subgroups = features.contains(wgpu::Features::SUBGROUP)
                        && info.subgroup_min_size == TILE
                        && info.subgroup_max_size == TILE;
                    return Ok(Self {
                        device,
                        queue,
                        info,
                        timestamp_period,
                        kernels: RefCell::default(),
                        plan_buffers: RefCell::default(),
                        libraries: RefCell::default(),
                        budget: (memory / (4 * TILE)).min(MAX_BUDGET),
                        binding,
                        subgroups,
                        scratch,
                        partials: RefCell::default(),
                        options,
                        encoder: RefCell::default(),
                        timing,
                        timing_active: Cell::new(false),
                    });
                }
                Err(reason) => reasons.push(format!("{backends:?}: {reason}")),
            }
        }
        Err(GpuError::Unavailable(reasons))
    }

    /// The device and queue of the first adapter on `backends`, with the optional features it
    /// enables: timestamps, and subgroups unless the options turn them off.
    fn open(
        backends: wgpu::Backends,
        options: &GpuOptions,
    ) -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo, wgpu::Features), String> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: options.force_fallback_adapter,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| e.to_string())?;
        let mut wanted = wgpu::Features::TIMESTAMP_QUERY;
        if options.subgroups {
            wanted |= wgpu::Features::SUBGROUP;
        }
        let required_features = adapter.features() & wanted;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("seagrass"),
            required_features,
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| e.to_string())?;
        Ok((device, queue, adapter.get_info(), required_features))
    }

    /// Copies the elements `elements` of a buffer back, waiting for the work that produces them:
    /// a look at a few results of a batch too large to download whole.
    ///
    /// # Panics
    ///
    /// Panics if `elements` is not within the batch.
    #[must_use]
    pub fn download_elements<M: Metric>(
        &self,
        buffer: &GpuBatch<M>,
        elements: Range<usize>,
    ) -> Batch<f32, M> {
        assert!(
            elements.start <= elements.end && elements.end <= buffer.len,
            "elements {elements:?} are outside a batch of {}",
            buffer.len
        );
        let (planes, count) = (buffer.planes() as usize, elements.len());
        let buffers = match &buffer.data {
            Data::Host(batch) => {
                let mut out = Vec::with_capacity(planes * count);
                for k in 0..planes {
                    out.extend_from_slice(&batch.planes()[k * buffer.len..][elements.clone()]);
                }
                return Batch::from_planes(buffer.metric, buffer.blades.clone(), count, out)
                    .expect("a coefficient per plane and element");
            }
            Data::Device(buffers) => buffers,
        };
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seagrass download"),
            size: (planes * count * 4).max(4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.take_encoder();
        for (range, device) in gpu_batch::ranges(buffer.len, buffer.chunk).zip(buffers) {
            let (start, end) = (range.start.max(elements.start), range.end.min(elements.end));
            if start >= end {
                continue;
            }
            for k in 0..planes {
                encoder.copy_buffer_to_buffer(
                    device,
                    ((k * range.len() + start - range.start) * 4) as u64,
                    &staging,
                    ((k * count + start - elements.start) * 4) as u64,
                    ((end - start) * 4) as u64,
                );
            }
        }
        self.submit(encoder);
        let values: Vec<f32> = bytemuck::cast_slice(&self.read(&staging)).to_vec();
        Batch::from_planes(
            buffer.metric,
            buffer.blades.clone(),
            count,
            values[..planes * count].to_vec(),
        )
        .expect("a coefficient per plane and element")
    }

    /// The adapter in use: its name, backend and driver.
    #[must_use]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// The options in use.
    #[must_use]
    pub fn options(&self) -> &GpuOptions {
        &self.options
    }

    /// Changes how plans become shaders, for products queued from now on.
    pub fn set_shader_mode(&mut self, mode: ShaderMode) {
        self.options.mode = mode;
    }

    /// Changes the size below which batches stay on the CPU, for uploads from now on.
    pub fn set_min_batch(&mut self, min_batch: usize) {
        self.options.min_batch = min_batch;
    }

    /// Runs `queue` (which queues products on this backend) and returns how long the GPU spent on
    /// the products it queued, in nanoseconds, from the GPU's own timestamps. `None` if the adapter
    /// has no timestamp queries.
    #[must_use]
    pub fn time_on_gpu(&self, queue: impl FnOnce(&Self)) -> Option<f64> {
        let Some(timing) = &self.timing else {
            queue(self);
            self.finish();
            return None;
        };
        self.finish();
        timing.passes.set(0);
        self.timing_active.set(true);
        queue(self);
        self.timing_active.set(false);
        if timing.passes.get() == 0 {
            return Some(0.0);
        }
        let mut encoder = self.take_encoder();
        encoder.resolve_query_set(&timing.queries, 0..2, &timing.resolve, 0);
        encoder.copy_buffer_to_buffer(&timing.resolve, 0, &timing.staging, 0, 16);
        self.submit(encoder);
        let bytes = self.read(&timing.staging);
        let ticks: &[u64] = bytemuck::cast_slice(&bytes);
        Some(ticks[1].wrapping_sub(ticks[0]) as f64 * f64::from(self.timestamp_period))
    }

    fn take_encoder(&self) -> wgpu::CommandEncoder {
        self.encoder.borrow_mut().take().unwrap_or_else(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("seagrass"),
                })
        })
    }

    fn submit_pending(&self) {
        let pending = self.encoder.borrow_mut().take();
        if let Some(encoder) = pending {
            self.submit(encoder);
        }
    }

    /// Submits recorded work. The shared partial-sum buffer is let go here: the submitted work
    /// keeps it alive until it has run, and the next submission starts a buffer of its own size,
    /// so one large split product does not hold its memory for the backend's lifetime.
    fn submit(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit([encoder.finish()]);
        self.partials.borrow_mut().take();
    }

    /// Maps a `MAP_READ` buffer that a submitted command copied into, and copies it out.
    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let (sender, receiver) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device is lost");
        receiver
            .recv()
            .expect("the map callback runs during the poll")
            .expect("mapping a staging buffer succeeds");
        let bytes = buffer
            .get_mapped_range(..)
            .expect("the buffer is mapped")
            .to_vec();
        buffer.unmap();
        bytes
    }

    fn device_buffer(&self, contents: &[f32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;

        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("batch"),
                contents: bytemuck::cast_slice(contents),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// The compiled shader for `key`, compiled from `source` the first time.
    fn kernel(&self, key: KernelKey, source: impl FnOnce() -> String) -> Rc<Kernel> {
        if let Some(kernel) = self.kernels.borrow().get(&key) {
            return Rc::clone(kernel);
        }
        // Whether each binding is read-only: the specialized shaders bind the operands and the
        // output, the staged kernels the plan and the partial sums too, and the reduction pass
        // the partial sums, the output and its plan.
        let bindings: &[bool] = match key {
            KernelKey::Specialized(_) | KernelKey::Matrix(..) => &[true, true, false],
            KernelKey::Staged(..) | KernelKey::Tree { .. } => &[true, true, false, true, false],
            KernelKey::Reduction => &[true, false, true],
        };
        let kernel = Rc::new(self.compile(&source(), bindings));
        self.kernels.borrow_mut().insert(key, Rc::clone(&kernel));
        kernel
    }

    fn compile(&self, source: &str, read_only: &[bool]) -> Kernel {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("seagrass plan"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries: Vec<_> = read_only
            .iter()
            .enumerate()
            .map(|(binding, &read_only)| storage(binding as u32, read_only))
            .collect();
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("seagrass plan"),
                entries: &entries,
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("seagrass plan"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("seagrass plan"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                // Every staged kernel writes its workgroup memory before reading it, so zeroing
                // it first is wasted work. WebGPU requires the zeroing; native wgpu allows it off.
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: self.info.backend
                        == wgpu::Backend::BrowserWebGpu,
                    ..Default::default()
                },
                cache: None,
            });
        Kernel { pipeline, layout }
    }

    /// A storage buffer holding `words`.
    fn words_buffer(&self, words: &[u8]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;

        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("seagrass plan"),
                contents: words,
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    /// The device form of a plan for one route, laid out by `layout` the first time.
    fn staged_plan(
        &self,
        key: &ShaderKey,
        route: Route,
        layout: impl FnOnce() -> StagedLayout,
    ) -> Rc<StagedPlan> {
        let cache_key = (key.clone(), route);
        if let Some(plan) = self.plan_buffers.borrow().get(&cache_key) {
            return Rc::clone(plan);
        }
        let plan = Rc::new(self.device_plan(layout()));
        self.plan_buffers
            .borrow_mut()
            .insert(cache_key, Rc::clone(&plan));
        plan
    }

    /// A laid-out plan, moved to the device.
    fn device_plan(&self, layout: StagedLayout) -> StagedPlan {
        StagedPlan {
            words: self.words_buffer(&layout.words),
            groups: layout.groups,
            planes: layout
                .staged
                .next_multiple_of(TILE)
                .clamp(TILE, self.budget.max(TILE)),
            partial_rows: layout.partial_rows,
            reduction: (!layout.reductions.is_empty()).then(|| {
                let words = staged::reduction_words(&layout.reductions, layout.outputs);
                self.words_buffer(bytemuck::cast_slice(&words))
            }),
        }
    }

    /// A buffer of at least `size` bytes for partial sums. Every dispatch shares one: they run in
    /// order, and each one's reduction pass reads its sums before the next dispatch writes, so a
    /// queue of dispatches holds one buffer, not one each.
    fn partials(&self, size: u64) -> wgpu::Buffer {
        let mut partials = self.partials.borrow_mut();
        if let Some(buffer) = &*partials
            && buffer.size() >= size
        {
            return buffer.clone();
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seagrass partial sums"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        *partials = Some(buffer.clone());
        buffer
    }

    /// Queues a staged kernel on a laid-out plan, then the pass that adds its partial sums.
    fn dispatch_staged(
        &self,
        kernel: &Kernel,
        plan: &StagedPlan,
        (a, b, out): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        len: usize,
    ) {
        let part = (plan.partial_rows > 0)
            .then(|| self.partials(u64::from(plan.partial_rows) * len as u64 * 4));
        let part_buffer = part.as_ref().unwrap_or(&self.scratch);
        let tiles = shaders::tiles(len);
        let (x, z) = (tiles.min(MAX_GROUPS), tiles.div_ceil(MAX_GROUPS));
        self.dispatch(
            kernel,
            &[a, b, out, &plan.words, part_buffer],
            (x, plan.groups, z),
        );
        if let (Some(part), Some(reduction)) = (&part, &plan.reduction) {
            let kernel = self.kernel(KernelKey::Reduction, staged::reduction);
            let threads = shaders::threads(len);
            let (x, y) = (threads.min(MAX_GROUPS), threads.div_ceil(MAX_GROUPS));
            self.dispatch(&kernel, &[part, out, reduction], (x, y, 1));
        }
    }

    /// Queues one dispatch of `kernel` with `groups` workgroups in each dimension.
    fn dispatch(&self, kernel: &Kernel, buffers: &[&wgpu::Buffer], groups: (u32, u32, u32)) {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seagrass plan"),
            layout: &kernel.layout,
            entries: &entries,
        });
        let mut encoder = self.take_encoder();
        {
            let timestamp_writes = self.timing_active.get().then(|| {
                let timing = self
                    .timing
                    .as_ref()
                    .expect("timing is only active with timestamps");
                let first = timing.passes.get() == 0;
                timing.passes.set(timing.passes.get() + 1);
                wgpu::ComputePassTimestampWrites {
                    query_set: &timing.queries,
                    beginning_of_pass_write_index: first.then_some(0),
                    end_of_pass_write_index: Some(1),
                }
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        *self.encoder.borrow_mut() = Some(encoder);
    }

    /// A buffer for `planes` planes of `len` elements.
    fn buffer(&self, planes: u32, len: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("batch"),
            size: u64::from(planes) * len as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// The elements per dispatch for `len` elements whose buffers hold up to `planes` planes
    /// each, given the elements per buffer of the operands that are split: `len` when every
    /// buffer fits one binding whole, otherwise a power of two that divides each split operand's.
    fn chunk(&self, len: usize, planes: &[u32], split: [Option<usize>; 2]) -> usize {
        let widest = u64::from(planes.iter().copied().max().unwrap_or(0).max(1));
        let fit = self.binding / (4 * widest);
        assert!(
            fit > 0,
            "one element's {widest} planes pass the binding limit of {} bytes",
            self.binding
        );
        let mut chunk = if len as u64 <= fit {
            len
        } else {
            1 << fit.ilog2()
        };
        for split in split.into_iter().flatten() {
            chunk = chunk.min(split);
        }
        chunk.max(1)
    }

    /// A host batch's planes on the device, a buffer per `chunk` elements.
    fn upload_chunks<M: Metric>(&self, batch: &Batch<f32, M>, chunk: usize) -> Vec<wgpu::Buffer> {
        let (len, planes) = (batch.len(), batch.blades().count_ones() as usize);
        if chunk >= len {
            return vec![self.device_buffer(batch.planes())];
        }
        gpu_batch::ranges(len, chunk)
            .map(|range| {
                let mut contents = Vec::with_capacity(planes * range.len());
                for k in 0..planes {
                    contents.extend_from_slice(&batch.planes()[k * len..][range.clone()]);
                }
                self.device_buffer(&contents)
            })
            .collect()
    }

    /// `x`'s planes on the device, a buffer per `chunk` elements: its own buffers when they are
    /// laid out so, copies of their ranges otherwise.
    fn chunks_of<M: Metric>(&self, x: &GpuBatch<M>, chunk: usize) -> Vec<wgpu::Buffer> {
        let buffers = match &x.data {
            Data::Host(batch) => return self.upload_chunks(batch, chunk),
            Data::Device(buffers) => buffers,
        };
        if x.chunk == chunk || (buffers.len() == 1 && chunk >= x.len) {
            return buffers.clone();
        }
        let planes = x.planes() as usize;
        let mut encoder = self.take_encoder();
        let out = gpu_batch::ranges(x.len, chunk)
            .map(|range| {
                // `chunk` divides x's elements per buffer, so the range lies in one buffer.
                let source = range.start / x.chunk;
                let source_len = (x.len - source * x.chunk).min(x.chunk);
                let offset = range.start - source * x.chunk;
                let buffer = self.buffer(planes as u32, range.len());
                for k in 0..planes {
                    encoder.copy_buffer_to_buffer(
                        &buffers[source],
                        ((k * source_len + offset) * 4) as u64,
                        &buffer,
                        (k * range.len() * 4) as u64,
                        (range.len() * 4) as u64,
                    );
                }
                buffer
            })
            .collect();
        *self.encoder.borrow_mut() = Some(encoder);
        out
    }

    /// The buffers of `reuse` if it has the output's blades, length and ranges, and none of them
    /// is an input of the same dispatches (a buffer cannot be read and written by one dispatch);
    /// otherwise new ones.
    fn output_chunks<M: Metric>(
        &self,
        reuse: Option<&GpuBatch<M>>,
        (blades, len, chunk): (&M::Bits, usize, usize),
        inputs: [&[wgpu::Buffer]; 2],
    ) -> Vec<wgpu::Buffer> {
        if let Some(GpuBatch {
            blades: b,
            len: l,
            chunk: c,
            data: Data::Device(buffers),
            ..
        }) = reuse
        {
            let read = |buffer| inputs.iter().any(|input| input.contains(buffer));
            if b == blades && *l == len && *c == chunk && !buffers.iter().any(read) {
                return buffers.clone();
            }
        }
        gpu_batch::ranges(len, chunk)
            .map(|range| self.buffer(blades.count_ones(), range.len()))
            .collect()
    }

    /// Runs `work` on two operands of the same length, one dispatch per range of elements whose
    /// buffers every binding fits.
    fn run_chunked<M: Metric>(
        &self,
        work: &Work,
        (a, b): (&GpuBatch<M>, &GpuBatch<M>),
        blades: M::Bits,
        reuse: Option<&GpuBatch<M>>,
    ) -> GpuBatch<M> {
        let len = a.len;
        let mut planes = vec![a.planes(), b.planes(), blades.count_ones()];
        planes.extend(work.planes());
        let chunk = self.chunk(len, &planes, [a.split(), b.split()]);
        let xa = self.chunks_of(a, chunk);
        let xb = if ptr::eq(a, b) {
            xa.clone()
        } else {
            self.chunks_of(b, chunk)
        };
        let out = self.output_chunks(reuse, (&blades, len, chunk), [&xa, &xb]);
        for (range, ((ka, kb), ko)) in
            gpu_batch::ranges(len, chunk).zip(xa.iter().zip(&xb).zip(&out))
        {
            self.run(work, (ka, kb, ko), range.len());
        }
        GpuBatch {
            metric: a.metric,
            blades,
            len,
            chunk,
            data: Data::Device(out),
        }
    }

    /// Queues `work` on the buffers of one range of `len` elements.
    fn run(
        &self,
        work: &Work,
        (a, b, out): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        len: usize,
    ) {
        match work {
            Work::Specialized(kernel) => {
                self.dispatch(kernel, &[a, b, out], shaders::grid(shaders::threads(len)))
            }
            Work::Matrix(kernel, coefficients) => {
                self.dispatch(
                    kernel,
                    &[coefficients, b, out],
                    shaders::grid(shaders::threads(len)),
                );
            }
            Work::Staged(kernel, plan) => self.dispatch_staged(kernel, plan, (a, b, out), len),
            Work::Two {
                first,
                second,
                middle,
            } => {
                let buffer = self.buffer(*middle, len);
                self.dispatch_staged(&first.0, &first.1, (a, b, &buffer), len);
                self.dispatch_staged(&second.0, &second.1, (&buffer, a, out), len);
            }
        }
    }

    fn key<M: Metric>(op: Op, kept: Grades, metric: &M, lhs: &M::Bits, rhs: &M::Bits) -> ShaderKey {
        ShaderKey {
            op,
            kept,
            signature: metric::signature(metric),
            lhs: M::Bits::key_words(&lhs.key()),
            rhs: M::Bits::key_words(&rhs.key()),
        }
    }
}

impl Timing {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("seagrass timing"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("seagrass timing"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("seagrass timing"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            passes: Cell::new(0),
        }
    }
}

/// What a product, sandwich or matrix dispatches on each range of elements, prepared once.
enum Work {
    /// A whole-plan shader: one thread per element.
    Specialized(Rc<Kernel>),
    /// A matrix shader and the coefficients it reads: one thread per element.
    Matrix(Rc<Kernel>, wgpu::Buffer),
    /// A staged or tree kernel on its laid-out plan.
    Staged(Rc<Kernel>, Rc<StagedPlan>),
    /// A sandwich as two staged or tree products: `M X` into a buffer of `middle` planes, then
    /// that times M.
    Two {
        first: (Rc<Kernel>, Rc<StagedPlan>),
        second: (Rc<Kernel>, Rc<StagedPlan>),
        middle: u32,
    },
}

impl Work {
    /// The planes per element of the buffers the work allocates: partial sums, and the middle
    /// product of two.
    fn planes(&self) -> Vec<u32> {
        match self {
            Self::Specialized(_) | Self::Matrix(..) => Vec::new(),
            Self::Staged(_, plan) => vec![plan.partial_rows],
            Self::Two {
                first,
                second,
                middle,
            } => vec![first.1.partial_rows, second.1.partial_rows, *middle],
        }
    }
}

impl GpuBackend {
    fn queue_product<M: Metric>(
        &self,
        op: Product,
        kept: Grades,
        lhs: &GpuBatch<M>,
        rhs: &GpuBatch<M>,
        reuse: Option<&GpuBatch<M>>,
    ) -> GpuBatch<M> {
        lhs.assert_matches(rhs);
        let (metric, len) = (lhs.metric, lhs.len);
        if let (Data::Host(a), Data::Host(b)) = (&lhs.data, &rhs.data) {
            return GpuBatch::on_host(a.product_with(op, kept, b, /* parallel= */ true));
        }
        let key = Self::key(op.op(), kept, &metric, &lhs.blades, &rhs.blades);
        plan::with_product_plan(op.op(), kept, &metric, &lhs.blades, &rhs.blades, |plan| {
            let blades = plan.output().clone();
            if blades.is_empty() || lhs.blades.is_empty() || rhs.blades.is_empty() {
                return GpuBatch::on_host(Batch::zeros(metric, blades, len));
            }
            let work = if self.specializes(plan.entry_count()) {
                let kernel = self.kernel(KernelKey::Specialized(key), || {
                    shaders::product_shader(plan)
                });
                Work::Specialized(kernel)
            } else {
                let operands = (&lhs.blades, &rhs.blades);
                let tree = (self.options.mode != ShaderMode::Interpreted)
                    .then(|| self.tree_work::<M>((op.op(), kept), &metric, operands, &key))
                    .flatten();
                tree.unwrap_or_else(|| {
                    let (kernel, plan) = self.staged_product(&key, Route::Staged, plan);
                    Work::Staged(kernel, plan)
                })
            };
            self.run_chunked(&work, (lhs, rhs), blades, reuse)
        })
    }

    /// Whether a plan of `entries` multiply-adds or terms gets a shader of its own.
    fn specializes(&self, entries: usize) -> bool {
        self.options.mode == ShaderMode::Specialized
            && entries <= self.options.max_specialized_entries
    }

    /// A product plan laid out for the staged interpreter, and the interpreter.
    fn staged_product<B: BladeSet>(
        &self,
        key: &ShaderKey,
        route: Route,
        plan: &ProductPlan<B>,
    ) -> (Rc<Kernel>, Rc<StagedPlan>) {
        let kind = staged::Kind::Product;
        let outputs = plan.output().count_ones();
        let plan = self.staged_plan(key, route, || {
            let layout = staged::layout(kind, &staged::product_terms(plan), self.budget);
            StagedLayout::of_staged(layout, outputs)
        });
        let kernel = self.kernel(KernelKey::Staged(kind, plan.planes), || {
            staged::interpreter(kind, plan.planes)
        });
        (kernel, plan)
    }

    /// A 7D to 18D product on the tree kernel, its signature's leaf plans compiled into the
    /// shader; `None` for a set type without trees, or when the library is full.
    fn tree_work<M: Metric>(
        &self,
        (op, kept): (Op, Grades),
        metric: &M,
        (lhs, rhs): (&M::Bits, &M::Bits),
        key: &ShaderKey,
    ) -> Option<Work> {
        let signature = metric::signature(metric);
        let tree = M::Bits::tree_plan(op, kept, signature, lhs, rhs)?
            .expect("the flat plan of the same product fits the cap");
        let mut parts = self.tree_parts(signature, &[(&tree, (key, Route::Tree))])?;
        let (kernel, plan) = parts.pop().expect("a part per plan");
        Some(Work::Staged(kernel, plan))
    }

    /// The tree kernel and the laid-out plans of tree plans of one signature, all or none:
    /// `None` if their leaf plans would not fit the library together. The kernel is compiled
    /// once, with the library they leave.
    fn tree_parts(
        &self,
        signature: [u8; 3],
        plans: &[(&TreePlan, (&ShaderKey, Route))],
    ) -> Option<Vec<(Rc<Kernel>, Rc<StagedPlan>)>> {
        let mut libraries = self.libraries.borrow_mut();
        let library = libraries.entry(signature).or_default();
        if !library.fits(plans.iter().map(|(tree, _)| *tree)) {
            return None;
        }
        let ids: Vec<Vec<u32>> = plans
            .iter()
            .map(|(tree, _)| library.ids(tree).expect("the plans fit together"))
            .collect();
        let size = library.plans.len();
        let parts = plans
            .iter()
            .zip(&ids)
            .map(|((tree, (key, route)), ids)| {
                let outputs = tree.leaves.iter().map(|leaf| leaf.count).sum();
                let plan = self.staged_plan(key, *route, || {
                    StagedLayout::of_tree(tree::layout(tree, ids, outputs, self.budget), outputs)
                });
                let planes = plan.planes;
                let kernel = self.kernel(
                    KernelKey::Tree {
                        signature,
                        size,
                        planes,
                    },
                    || tree::shader(&library.plans, planes, self.subgroups),
                );
                (kernel, plan)
            })
            .collect();
        Some(parts)
    }

    /// A 7D to 18D sandwich with `output` blades as two tree products: `M X` into a buffer of
    /// its own, then `(M X) reverse(M)`, with the reverse folded into the second plan, which
    /// keeps the grades `kept` and computes only `output`. `None` for a set type without trees,
    /// in interpreted mode, or when the leaf-plan library is full.
    fn sandwich_tree_work<M: Metric>(
        &self,
        kept: Grades,
        metric: &M,
        (versor, operand): (&M::Bits, &M::Bits),
        output: &M::Bits,
        key: &ShaderKey,
    ) -> Option<Work> {
        if self.options.mode == ShaderMode::Interpreted {
            return None;
        }
        let signature = metric::signature(metric);
        let all = Grades::ALL;
        let fits = "a sandwich's product plans fit the cap";
        let first =
            M::Bits::tree_plan(Op::Geometric, all, signature, versor, operand)?.expect(fits);
        let middle = plan::shared_product_plan(Op::Geometric, all, signature, versor, operand)
            .expect(fits)
            .output()
            .clone();
        let second =
            M::Bits::sandwich_tree_plan(kept, signature, (versor, operand), (&middle, output))
                .expect("trees have tree plans")
                .expect(fits);
        let first_key = Self::key(Op::Geometric, all, metric, versor, operand);
        let mut parts = self.tree_parts(
            signature,
            &[
                (&first, (&first_key, Route::Tree)),
                (&second, (key, Route::TreeSplitSecond)),
            ],
        )?;
        let second = parts.pop().expect("a part per plan");
        let first = parts.pop().expect("a part per plan");
        Some(Work::Two {
            first,
            second,
            middle: middle.count_ones(),
        })
    }

    fn queue_sandwich<M: Metric>(
        &self,
        kept: Grades,
        versors: &GpuBatch<M>,
        operands: &GpuBatch<M>,
        reuse: Option<&GpuBatch<M>>,
    ) -> GpuBatch<M> {
        versors.assert_matches(operands);
        let (metric, len) = (versors.metric, versors.len);
        if let (Data::Host(m), Data::Host(x)) = (&versors.data, &operands.data) {
            return GpuBatch::on_host(m.sandwich_with(kept, x, /* parallel= */ true));
        }
        let (versor, operand) = (&versors.blades, &operands.blades);
        let key = Self::key(Op::Sandwich, kept, &metric, versor, operand);
        plan::with_sandwich_plan(kept, &metric, versor, operand, |plan| {
            let blades = plan.output().clone();
            if blades.is_empty() {
                return GpuBatch::on_host(Batch::zeros(metric, blades, len));
            }
            let work = match plan {
                Sandwich::Merged(plan) if self.specializes(plan.term_count()) => {
                    let kernel = self.kernel(KernelKey::Specialized(key), || {
                        shaders::sandwich_shader(plan)
                    });
                    Work::Specialized(kernel)
                }
                // Above the cap, merged terms grow as the versor's blades squared, while the tree
                // kernel runs the two products at its own speed.
                _ => self
                    .sandwich_tree_work::<M>(kept, &metric, (versor, operand), &blades, &key)
                    .unwrap_or_else(|| match plan {
                        Sandwich::Merged(plan) => {
                            let kind = staged::Kind::Sandwich;
                            let outputs = plan.output().count_ones();
                            let laid = self.staged_plan(&key, Route::Staged, || {
                                let terms = staged::sandwich_terms(plan);
                                StagedLayout::of_staged(
                                    staged::layout(kind, &terms, self.budget),
                                    outputs,
                                )
                            });
                            let kernel = self.kernel(KernelKey::Staged(kind, laid.planes), || {
                                staged::interpreter(kind, laid.planes)
                            });
                            Work::Staged(kernel, laid)
                        }
                        // Too many terms to merge: `M X` into a buffer of its own, then that
                        // times M, with M's reverse folded into the second plan's signs.
                        Sandwich::Split { first, second } => Work::Two {
                            first: self.staged_product(&key, Route::Staged, first),
                            second: self.staged_product(&key, Route::SplitSecond, second),
                            middle: first.output().count_ones(),
                        },
                    }),
            };
            self.run_chunked(&work, (versors, operands), blades, reuse)
        })
    }

    /// Queues a batch times a matrix: a shader of its own for the matrix's structure up to the
    /// specialization cap, reading the coefficients from a buffer, or the staged interpreter,
    /// whose plan buffer holds them, laid out anew for each call. `key` and `rhs` name the
    /// structure: the plan's key and the fixed operand's side.
    fn queue_matrix<M: Metric>(
        &self,
        matrix: &ValueMatrix<f32, M::Bits>,
        x: &GpuBatch<M>,
        (key, rhs): (ShaderKey, bool),
    ) -> GpuBatch<M> {
        let (metric, len) = (x.metric, x.len);
        let blades = matrix.output().clone();
        if let Data::Host(batch) = &x.data {
            return GpuBatch::on_host(batch.times_matrix(matrix, /* parallel= */ true));
        }
        if blades.is_empty() || x.blades.is_empty() {
            return GpuBatch::on_host(Batch::zeros(metric, blades, len));
        }
        let work = if self.specializes(matrix.nonzeros()) {
            let kernel = self.kernel(KernelKey::Matrix(key, rhs), || {
                shaders::matrix_shader(matrix)
            });
            let coefficients: Vec<f32> = matrix.rows().flatten().map(|&(_, c)| c).collect();
            Work::Matrix(kernel, self.device_buffer(&coefficients))
        } else {
            let kind = staged::Kind::Matrix;
            let layout = staged::layout(kind, &staged::matrix_terms(matrix), self.budget);
            let plan =
                Rc::new(self.device_plan(StagedLayout::of_staged(layout, blades.count_ones())));
            let kernel = self.kernel(KernelKey::Staged(kind, plan.planes), || {
                staged::interpreter(kind, plan.planes)
            });
            Work::Staged(kernel, plan)
        };
        // The matrix kernels read only the operand, as their second input.
        self.run_chunked(&work, (x, x), blades, None)
    }
}

impl Backend<f32> for GpuBackend {
    type Buffer<M: Metric> = GpuBatch<M>;

    fn upload<M: Metric>(&self, batch: &Batch<f32, M>) -> GpuBatch<M> {
        if batch.len() < self.options.min_batch || batch.planes().is_empty() {
            return GpuBatch::on_host(batch.clone());
        }
        let planes = batch.blades().count_ones();
        let chunk = self.chunk(batch.len(), &[planes], [None, None]);
        GpuBatch {
            metric: batch.metric(),
            blades: batch.blades().clone(),
            len: batch.len(),
            chunk,
            data: Data::Device(self.upload_chunks(batch, chunk)),
        }
    }

    fn download<M: Metric>(&self, buffer: &GpuBatch<M>) -> Batch<f32, M> {
        let buffers = match &buffer.data {
            Data::Host(batch) => return batch.clone(),
            Data::Device(buffers) => buffers,
        };
        let (len, planes) = (buffer.len, buffer.planes() as usize);
        let mut out = vec![0.0_f32; planes * len];
        for (range, device) in gpu_batch::ranges(len, buffer.chunk).zip(buffers) {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("seagrass download"),
                size: device.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self.take_encoder();
            encoder.copy_buffer_to_buffer(device, 0, &staging, 0, device.size());
            self.submit(encoder);
            let values: Vec<f32> = bytemuck::cast_slice(&self.read(&staging)).to_vec();
            let count = range.len();
            for k in 0..planes {
                out[k * len..][range.clone()].copy_from_slice(&values[k * count..][..count]);
            }
        }
        Batch::from_planes(buffer.metric, buffer.blades.clone(), len, out)
            .expect("the device buffers hold every plane")
    }

    fn product_kept<M: Metric>(
        &self,
        op: Product,
        lhs: &GpuBatch<M>,
        rhs: &GpuBatch<M>,
        grades: Grades,
    ) -> GpuBatch<M> {
        self.queue_product(op, grades, lhs, rhs, None)
    }

    fn sandwich_kept<M: Metric>(
        &self,
        versors: &GpuBatch<M>,
        operands: &GpuBatch<M>,
        grades: Grades,
    ) -> GpuBatch<M> {
        self.queue_sandwich(grades, versors, operands, None)
    }

    fn product_by_value_kept<M: Metric>(
        &self,
        op: Product,
        value: &Multivector<f32, M>,
        rhs: &GpuBatch<M>,
        grades: Grades,
    ) -> GpuBatch<M> {
        assert_eq!(
            value.metric(),
            rhs.metric,
            "the value has a different metric"
        );
        let (metric, blades) = (&rhs.metric, &rhs.blades);
        let key = Self::key(op.op(), grades, metric, value.blades(), blades);
        plan::with_product_plan(op.op(), grades, metric, value.blades(), blades, |plan| {
            let matrix = ValueMatrix::of_lhs(plan, value.coefficients());
            self.queue_matrix(&matrix, rhs, (key, /* rhs= */ false))
        })
    }

    fn product_by_value_rhs_kept<M: Metric>(
        &self,
        op: Product,
        lhs: &GpuBatch<M>,
        value: &Multivector<f32, M>,
        grades: Grades,
    ) -> GpuBatch<M> {
        assert_eq!(
            value.metric(),
            lhs.metric,
            "the value has a different metric"
        );
        let (metric, blades) = (&lhs.metric, &lhs.blades);
        let key = Self::key(op.op(), grades, metric, blades, value.blades());
        plan::with_product_plan(op.op(), grades, metric, blades, value.blades(), |plan| {
            let matrix = ValueMatrix::of_rhs(plan, value.coefficients());
            self.queue_matrix(&matrix, lhs, (key, /* rhs= */ true))
        })
    }

    fn sandwich_by_value_kept<M: Metric>(
        &self,
        versor: &Multivector<f32, M>,
        operands: &GpuBatch<M>,
        grades: Grades,
    ) -> GpuBatch<M> {
        assert_eq!(
            versor.metric(),
            operands.metric,
            "the versor has a different metric"
        );
        let slots = operands.blades.count_ones() as usize;
        let (metric, blades) = (&operands.metric, &operands.blades);
        let key = Self::key(Op::Sandwich, grades, metric, versor.blades(), blades);
        plan::with_sandwich_plan(grades, metric, versor.blades(), blades, |plan| {
            let matrix = ValueMatrix::of_sandwich(plan, versor.coefficients(), slots);
            self.queue_matrix(&matrix, operands, (key, /* rhs= */ false))
        })
    }

    fn product_into<M: Metric>(
        &self,
        op: Product,
        lhs: &GpuBatch<M>,
        rhs: &GpuBatch<M>,
        out: &mut GpuBatch<M>,
    ) {
        let result = self.queue_product(op, Grades::ALL, lhs, rhs, Some(&*out));
        *out = result;
    }

    fn sandwich_into<M: Metric>(
        &self,
        versors: &GpuBatch<M>,
        operands: &GpuBatch<M>,
        out: &mut GpuBatch<M>,
    ) {
        let result = self.queue_sandwich(Grades::ALL, versors, operands, Some(&*out));
        *out = result;
    }

    fn finish(&self) {
        self.submit_pending();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device is lost");
    }
}
