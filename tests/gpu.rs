//! GPU batch products agree with the CPU. Run with `cargo test --features gpu`; without a GPU
//! (or a software adapter such as lavapipe or WARP) the tests report that they skipped.
//!
//! With `SEAGRASS_GPU_TEST_LIMITS=1` every test runs at the 16 KiB of workgroup memory WebGPU
//! guarantees and without subgroups, the limits of the most constrained adapters.
#![cfg(feature = "gpu")]

use std::env;

use nalgebra::Vector3;
use seagrass_math::{
    Backend, Batch, BladeIndex, BladeSet, BladeTree, CpuBackend, Dynamic, GpuBackend, GpuOptions,
    Grades, Metric, Motor, Pga3, Product, ShaderMode, WordSet,
};

/// The options every test starts from: every batch on the device, however small, and the
/// smallest limits when `SEAGRASS_GPU_TEST_LIMITS` is set.
fn base_options() -> GpuOptions {
    let limited = env::var_os("SEAGRASS_GPU_TEST_LIMITS").is_some();
    GpuOptions {
        min_batch: 0,
        workgroup_memory: limited.then_some(16 << 10),
        subgroups: !limited,
        ..GpuOptions::default()
    }
}

/// The GPU, or `None` with a message saying why the test is skipped.
fn gpu(mode: ShaderMode) -> Option<GpuBackend> {
    open(GpuOptions {
        mode,
        ..base_options()
    })
}

/// A backend with `options`, or `None` with a message saying why the test is skipped.
fn open(options: GpuOptions) -> Option<GpuBackend> {
    match GpuBackend::try_new_with_options(options) {
        Ok(gpu) => Some(gpu),
        Err(err) => {
            // A skipped test must say so; there is no other channel for it.
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

/// A deterministic generator of values in [-2, 2).
struct Values(u64);

impl Values {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn batch<M: Metric>(&mut self, metric: M, blades: M::Bits, len: usize) -> Batch<f32, M> {
        let planes = (0..blades.count_ones() as usize * len)
            .map(|_| (self.next() % 4001) as f32 / 1000.0 - 2.0)
            .collect();
        Batch::from_planes(metric, blades, len, planes)
            .expect("one plane of coefficients per stored blade")
    }
}

/// The sum of the absolute coefficients of element `i`.
fn l1<M: Metric>(batch: &Batch<f32, M>, i: usize) -> f32 {
    let planes = batch.blades().count_ones() as usize;
    (0..planes)
        .map(|k| batch.planes()[k * batch.len() + i].abs())
        .sum()
}

/// Each coefficient agrees to `1e-6` relative to `scale(i)`, a bound on the sum of the absolute
/// values of the terms it adds up. Summing in a different order (or with fused multiply-adds, as
/// GPUs may) changes an `f32` sum by a few rounding steps of that size, however much the terms
/// cancel.
#[track_caller]
fn assert_close<M: Metric>(
    gpu: &Batch<f32, M>,
    cpu: &Batch<f32, M>,
    scale: impl Fn(usize) -> f32,
    what: &str,
) {
    assert_eq!(gpu.blades(), cpu.blades(), "{what}: stored blades");
    let planes = cpu.blades().count_ones() as usize;
    for i in 0..cpu.len() {
        let scale = scale(i).max(1.0);
        for k in 0..planes {
            let (g, c) = (
                gpu.planes()[k * cpu.len() + i],
                cpu.planes()[k * cpu.len() + i],
            );
            assert!(
                (g - c).abs() <= 1e-6 * scale,
                "{what}: element {i}, slot {k}: {g} != {c}"
            );
        }
    }
}

const PRODUCTS: [Product; 5] = [
    Product::Geometric,
    Product::Outer,
    Product::Inner,
    Product::LeftContraction,
    Product::RightContraction,
];

/// Kept-grade products and sandwiches agree with the CPU's, which are the grade parts of its
/// whole results. Each kept plan compiles shaders of its own, so a case checks one set of grades,
/// the `case`-th of three.
fn kept_grades<M: Metric>(
    gpu: &GpuBackend,
    (a, b): (&Batch<f32, M>, &Batch<f32, M>),
    case: usize,
    what: &str,
) {
    let (ga, gb) = (gpu.upload(a), gpu.upload(b));
    let kept = [
        Grades::only(0) | Grades::only(2),
        Grades::only(1) | Grades::only(3),
        Grades::NONE,
    ][case % 3];
    for op in [Product::Geometric, Product::Inner] {
        let scale = |i| l1(a, i) * l1(b, i);
        assert_close(
            &gpu.download(&gpu.product_kept(op, &ga, &gb, kept)),
            &a.product_kept(op, b, kept),
            scale,
            &format!("{what}: {op:?} keeping {kept:?}"),
        );
    }
    let scale = |i| l1(a, i).powi(2) * l1(b, i);
    assert_close(
        &gpu.download(&gpu.sandwich_kept(&ga, &gb, kept)),
        &a.sandwich_kept(b, kept),
        scale,
        &format!("{what}: sandwich keeping {kept:?}"),
    );
}

#[test]
fn pga3d_products_and_sandwiches_match_the_cpu() {
    for mode in [ShaderMode::Specialized, ShaderMode::Interpreted] {
        let Some(gpu) = gpu(mode) else { return };
        let mut values = Values(7);
        let pga = Pga3::default();
        let (motor, point, plane, line) = (0x9669_u16, 0x6880_u16, 0x0116_u16, 0x1668_u16);
        let len = 3_000; // more than one workgroup, not a multiple of one
        for (lhs, rhs) in [
            (motor, motor),
            (motor, point),
            (line, plane),
            (point, point),
            (plane, line),
        ] {
            let (a, b) = (values.batch(pga, lhs, len), values.batch(pga, rhs, len));
            let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
            for op in PRODUCTS {
                let what = format!("{mode:?} {op:?} {lhs:#x} x {rhs:#x}");
                let scale = |i| l1(&a, i) * l1(&b, i);
                assert_close(
                    &gpu.download(&gpu.product(op, &ga, &gb)),
                    &a.product(op, &b),
                    scale,
                    &what,
                );
            }
            let what = format!("{mode:?} sandwich {lhs:#x} / {rhs:#x}");
            let scale = |i| l1(&a, i).powi(2) * l1(&b, i);
            assert_close(
                &gpu.download(&gpu.sandwich(&ga, &gb)),
                &a.sandwich(&b),
                scale,
                &what,
            );
        }
    }
}

/// Products and sandwiches by value, with `a`'s first element as the value, agree with the CPU's.
fn by_value<M: Metric>(gpu: &GpuBackend, (a, b): (&Batch<f32, M>, &Batch<f32, M>), what: &str) {
    let cpu = CpuBackend::default();
    let value = a.get(0);
    let gb = gpu.upload(b);
    let size: f32 = value.coefficients().iter().map(|c| c.abs()).sum();
    for kept in [Grades::ALL, Grades::only(0) | Grades::only(2)] {
        for op in [Product::Geometric, Product::Inner] {
            let scale = |i| size * l1(b, i);
            assert_close(
                &gpu.download(&gpu.product_by_value_kept(op, &value, &gb, kept)),
                &cpu.product_by_value_kept(op, &value, b, kept),
                scale,
                &format!("{what}: {op:?} by value keeping {kept:?}"),
            );
            assert_close(
                &gpu.download(&gpu.product_by_value_rhs_kept(op, &gb, &value, kept)),
                &cpu.product_by_value_rhs_kept(op, b, &value, kept),
                scale,
                &format!("{what}: {op:?} by value on the right keeping {kept:?}"),
            );
        }
        let scale = |i| size * size * l1(b, i);
        assert_close(
            &gpu.download(&gpu.sandwich_by_value_kept(&value, &gb, kept)),
            &cpu.sandwich_by_value_kept(&value, b, kept),
            scale,
            &format!("{what}: sandwich by value keeping {kept:?}"),
        );
    }
}

fn random_structures<B: WordSet>(gpu: &GpuBackend, seed: u64) {
    let mut values = Values(seed);
    let dim = B::DIM;
    for p in (0..=dim).step_by(2) {
        let metric = Dynamic::<B>::try_new(p, dim - p - u8::from(p < dim), u8::from(p < dim))
            .expect("a signature of the set's dimension");
        for case in 0..3 {
            let (lhs, rhs) = (B::from_u64(values.next()), B::from_u64(values.next()));
            let (a, b) = (
                values.batch(metric, lhs, 700),
                values.batch(metric, rhs, 700),
            );
            let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
            for op in PRODUCTS {
                let what = format!("{op:?} in {metric} {lhs:?} x {rhs:?}");
                let scale = |i| l1(&a, i) * l1(&b, i);
                assert_close(
                    &gpu.download(&gpu.product(op, &ga, &gb)),
                    &a.product(op, &b),
                    scale,
                    &what,
                );
            }
            let what = format!("sandwich in {metric} {lhs:?} / {rhs:?}");
            let scale = |i| l1(&a, i).powi(2) * l1(&b, i);
            assert_close(
                &gpu.download(&gpu.sandwich(&ga, &gb)),
                &a.sandwich(&b),
                scale,
                &what,
            );
            kept_grades(gpu, (&a, &b), case, &format!("{metric} {lhs:?} x {rhs:?}"));
            by_value(gpu, (&a, &b), &format!("{metric} {lhs:?} x {rhs:?}"));
        }
    }
}

#[test]
fn random_structures_in_3d_to_6d_match_the_cpu() {
    for mode in [ShaderMode::Specialized, ShaderMode::Interpreted] {
        let Some(gpu) = gpu(mode) else { return };
        random_structures::<u8>(&gpu, 1);
        random_structures::<u16>(&gpu, 2);
        random_structures::<u32>(&gpu, 3);
        random_structures::<u64>(&gpu, 4);
    }
}

/// Dense 6D operands fill the staged interpreter's workgroup memory: 64 planes of each operand,
/// for 32 elements, are its 16 KiB.
#[test]
fn dense_6d_operands_reach_the_staging_maximum() {
    let Some(gpu) = gpu(ShaderMode::Interpreted) else {
        return;
    };
    let mut values = Values(11);
    let metric = Dynamic::<u64>::try_new(4, 1, 1).unwrap();
    // More than three tiles, not a multiple of one.
    let len = 100;
    let (a, b) = (
        values.batch(metric, u64::MAX, len),
        values.batch(metric, u64::MAX, len),
    );
    let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
    for op in PRODUCTS {
        let scale = |i| l1(&a, i) * l1(&b, i);
        assert_close(
            &gpu.download(&gpu.product(op, &ga, &gb)),
            &a.product(op, &b),
            scale,
            &format!("dense {op:?}"),
        );
    }
    let scale = |i| l1(&a, i).powi(2) * l1(&b, i);
    assert_close(
        &gpu.download(&gpu.sandwich(&ga, &gb)),
        &a.sandwich(&b),
        scale,
        "dense sandwich",
    );
}

/// Every way the high-dimensional tests run: each kernel, with and without subgroup loads, at the
/// adapter's workgroup memory and at WebGPU's 16 KiB (which cuts products into groups and splits
/// the widest outputs), and on the software adapter. Configurations the machine cannot open are
/// reported and left out.
fn configurations() -> Vec<(&'static str, GpuBackend)> {
    let base = base_options();
    // A cap of zero sends every plan of 7 to 18 dimensions to the tree kernel.
    let tree = GpuOptions {
        max_specialized_entries: 0,
        ..base.clone()
    };
    let interpreted = GpuOptions {
        mode: ShaderMode::Interpreted,
        ..base.clone()
    };
    let small = Some(16 << 10);
    let software = |options: &GpuOptions| GpuOptions {
        force_fallback_adapter: true,
        ..options.clone()
    };
    let cases = [
        ("whole-plan shaders", base),
        ("tree kernel", tree.clone()),
        (
            "tree kernel without subgroups",
            GpuOptions {
                subgroups: false,
                ..tree.clone()
            },
        ),
        (
            "tree kernel at 16 KiB",
            GpuOptions {
                workgroup_memory: small,
                ..tree.clone()
            },
        ),
        ("interpreted", interpreted.clone()),
        (
            "interpreted at 16 KiB",
            GpuOptions {
                workgroup_memory: small,
                ..interpreted.clone()
            },
        ),
        ("software adapter, tree kernel", software(&tree)),
        ("software adapter, interpreted", software(&interpreted)),
    ];
    let mut out = Vec::new();
    for (name, options) in cases {
        match GpuBackend::try_new_with_options(options) {
            Ok(gpu) => out.push((name, gpu)),
            Err(err) => eprintln!("skipping {name}: {err}"),
        }
    }
    out
}

/// A random set of `count` blades of grade at most `grade`, with the scalar.
fn blades<B: BladeSet>(values: &mut Values, grade: u32, count: usize) -> B {
    let dim = u64::from(B::DIM);
    let mut set = B::scalar();
    for _ in 0..count {
        let mut bits = 0_u32;
        for _ in 0..1 + values.next() % u64::from(grade) {
            bits |= 1 << (values.next() % dim);
        }
        set = set.union(&B::from_index(BladeIndex::new(bits)));
    }
    set
}

/// Every blade of grade `grade`.
fn grade<B: BladeSet>(grade: u32) -> B {
    (0..B::BLADES)
        .filter(|b| b.count_ones() == grade)
        .fold(B::default(), |set, b| {
            set.union(&B::from_index(BladeIndex::new(b)))
        })
}

/// Products of vectors and bivectors, a rotor applied to vectors, and sparse values of mixed
/// grade, in a signature with a negative vector and one with a null vector too; with `extras`,
/// kept grades and products by value as well.
fn high_dimensions<B: BladeSet>(name: &str, gpu: &GpuBackend, seed: u64, extras: bool)
where
    Dynamic<B>: Metric<Bits = B>,
{
    let mut values = Values(seed);
    let dim = B::DIM;
    let (vectors, bivectors) = (grade::<B>(1), grade::<B>(2));
    for (p, q, r) in [(dim - 1, 1, 0), (dim - 2, 1, 1)] {
        let metric = Dynamic::<B>::try_new(p, q, r).expect("a signature of the set's dimension");
        let rotor = blades::<B>(&mut values, 2, 6).intersection(&B::scalar().union(&bivectors));
        let sparse: (B, B) = (blades(&mut values, 3, 10), blades(&mut values, 3, 10));
        let cases = [
            (vectors.clone(), bivectors.clone()),
            (bivectors.clone(), bivectors.clone()),
            (rotor, vectors.clone()),
            sparse,
        ];
        for (case, (lhs, rhs)) in cases.into_iter().enumerate() {
            // More than three tiles, and not a whole number of them.
            let len = 100;
            let (a, b) = (
                values.batch(metric, lhs, len),
                values.batch(metric, rhs, len),
            );
            let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
            let shape = format!(
                "{} x {} blades in {metric}",
                a.blades().count_ones(),
                b.blades().count_ones()
            );
            for op in PRODUCTS {
                let scale = |i| l1(&a, i) * l1(&b, i);
                assert_close(
                    &gpu.download(&gpu.product(op, &ga, &gb)),
                    &a.product(op, &b),
                    scale,
                    &format!("{name}: {op:?} of {shape}"),
                );
            }
            let scale = |i| l1(&a, i).powi(2) * l1(&b, i);
            assert_close(
                &gpu.download(&gpu.sandwich(&ga, &gb)),
                &a.sandwich(&b),
                scale,
                &format!("{name}: sandwich of {shape}"),
            );
            if extras {
                kept_grades(gpu, (&a, &b), case, &format!("{name}: {shape}"));
                // A shared operand is a versor or a small value, not a dense bivector.
                if case >= 2 {
                    by_value(gpu, (&a, &b), &format!("{name}: {shape}"));
                }
            }
        }
    }
}

#[test]
fn products_in_10d_and_18d_match_the_cpu_on_every_kernel() {
    for (name, gpu) in configurations() {
        // Each new leaf plan recompiles a tree kernel with its whole library, so the products
        // that only add plans run on the configurations whose paths differ: whole-plan shaders
        // with the tree kernel above the cap, the tree kernel alone, and the staged kernels at
        // the smallest budget, which splits the most.
        let extras = matches!(
            name,
            "whole-plan shaders" | "tree kernel" | "interpreted at 16 KiB"
        );
        high_dimensions::<BladeTree<10>>(name, &gpu, 21, extras);
        high_dimensions::<BladeTree<18>>(name, &gpu, 22, extras);
    }
}

/// A rotor of every bivector applied to 18D vectors and bivectors: sandwiches far above the
/// specialized cap, which run as two tree products, whole and keeping the operand's grade, and
/// by value.
#[test]
fn rotor_sandwiches_in_18d_match_the_cpu_on_every_kernel() {
    let mut values = Values(23);
    let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
    let (vectors, bivectors) = (grade::<BladeTree<18>>(1), grade::<BladeTree<18>>(2));
    let rotors = BladeTree::<18>::scalar().union(&bivectors);
    let len = 40;
    let m = values.batch(metric, rotors, len);
    let cpu = CpuBackend::default();
    for (name, gpu) in configurations() {
        let gm = gpu.upload(&m);
        for (x, k) in [(&vectors, 1), (&bivectors, 2)] {
            let x = values.batch(metric, x.clone(), len);
            let gx = gpu.upload(&x);
            let scale = |i| l1(&m, i).powi(2) * l1(&x, i);
            let what = format!("{name}: rotor on grade {k}");
            assert_close(
                &gpu.download(&gpu.sandwich(&gm, &gx)),
                &m.sandwich(&x),
                scale,
                &what,
            );
            let kept = Grades::only(k);
            assert_close(
                &gpu.download(&gpu.sandwich_kept(&gm, &gx, kept)),
                &m.sandwich_kept(&x, kept),
                scale,
                &format!("{what}, kept"),
            );
            let value = m.get(0);
            assert_close(
                &gpu.download(&gpu.sandwich_by_value_kept(&value, &gx, kept)),
                &cpu.sandwich_by_value_kept(&value, &x, kept),
                |i| l1(&m, 0).powi(2) * l1(&x, i),
                &format!("{what}, by value"),
            );
        }
    }
}

/// Batches whose planes pass the binding limit run as one dispatch per range of elements, on
/// every kernel: operands split differently are re-split, chains of products stay split, and
/// sandwiches and products by value split too.
#[test]
fn split_batches_match_the_cpu() {
    let small = Some(32 << 10);
    let base = GpuOptions {
        max_binding_size: small,
        ..base_options()
    };
    let cases = [
        ("whole-plan shaders", base.clone()),
        (
            "tree kernel",
            GpuOptions {
                max_specialized_entries: 0,
                ..base.clone()
            },
        ),
        (
            "interpreted",
            GpuOptions {
                mode: ShaderMode::Interpreted,
                ..base
            },
        ),
    ];
    let cpu = CpuBackend::default();
    for (name, options) in cases {
        let Some(gpu) = open(options) else { continue };
        let mut values = Values(31);
        // Dense 6D values, 64 planes: 128 elements per 32 KiB buffer, so 300 make three.
        let metric = Dynamic::<u64>::try_new(4, 1, 1).unwrap();
        let (a, b) = (
            values.batch(metric, u64::MAX, 300),
            values.batch(metric, 0x0000_ffff_0000_ffff, 300),
        );
        let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
        for op in [Product::Geometric, Product::Inner] {
            assert_close(
                &gpu.download(&gpu.product(op, &ga, &gb)),
                &a.product(op, &b),
                |i| l1(&a, i) * l1(&b, i),
                &format!("{name}: 6D {op:?}"),
            );
        }
        assert_close(
            &gpu.download(&gpu.sandwich(&ga, &gb)),
            &a.sandwich(&b),
            |i| l1(&a, i).powi(2) * l1(&b, i),
            &format!("{name}: 6D sandwich"),
        );

        // 18D bivectors in buffers of 32 elements, vectors in one, their product in buffers of
        // 8, and that times the vectors in buffers of 2.
        let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
        let (bivectors, vectors) = (
            values.batch(metric, grade(2), 100),
            values.batch(metric, grade(1), 100),
        );
        let (gbv, gv) = (gpu.upload(&bivectors), gpu.upload(&vectors));
        let product = bivectors.geometric_product(&vectors);
        let gproduct = gpu.product(Product::Geometric, &gbv, &gv);
        assert_close(
            &gpu.download(&gproduct),
            &product,
            |i| l1(&bivectors, i) * l1(&vectors, i),
            &format!("{name}: 18D bivector × vector"),
        );
        assert_close(
            &gpu.download(&gpu.product(Product::Geometric, &gproduct, &gv)),
            &product.geometric_product(&vectors),
            |i| l1(&bivectors, i) * l1(&vectors, i).powi(2),
            &format!("{name}: 18D chained product"),
        );
        let rotor = bivectors.get(0) * 0.1 + 1.0;
        assert_close(
            &gpu.download(&gpu.sandwich_by_value_kept(&rotor, &gbv, Grades::only(2))),
            &cpu.sandwich_by_value_kept(&rotor, &bivectors, Grades::only(2)),
            |i| l1(&bivectors, 0).powi(2) * l1(&bivectors, i),
            &format!("{name}: 18D rotor on bivectors by value"),
        );
        let rotors = Batch::from_values(metric, &vec![rotor; 100]);
        assert_close(
            &gpu.download(&gpu.sandwich_kept(&gpu.upload(&rotors), &gv, Grades::only(1))),
            &rotors.sandwich_kept(&vectors, Grades::only(1)),
            |i| l1(&rotors, i).powi(2) * l1(&vectors, i),
            &format!("{name}: 18D rotor sandwich"),
        );
    }
}

/// Trivector × trivector in 18D, whose output leaves read more planes than 16 KiB of workgroup
/// memory stages: each is cut into pieces that write partial sums, which a second pass adds.
#[test]
fn trivector_products_split_their_widest_outputs_at_16_kib() {
    let base = GpuOptions {
        workgroup_memory: Some(16 << 10),
        ..base_options()
    };
    let cases = [
        (
            "tree kernel",
            GpuOptions {
                max_specialized_entries: 0,
                ..base.clone()
            },
        ),
        (
            "interpreted",
            GpuOptions {
                mode: ShaderMode::Interpreted,
                ..base
            },
        ),
    ];
    let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
    let mut values = Values(37);
    let (a, b) = (
        values.batch(metric, grade(3), 40),
        values.batch(metric, grade(3), 40),
    );
    let expected = a.geometric_product(&b);
    for (name, options) in cases {
        let Some(gpu) = open(options) else { continue };
        let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
        assert_close(
            &gpu.download(&gpu.product(Product::Geometric, &ga, &gb)),
            &expected,
            |i| l1(&a, i) * l1(&b, i),
            &format!("{name}: 18D trivector × trivector"),
        );
    }
}

/// An 18D bivector × vector batch of 1M elements on the tree kernel: 3.5 GB of output, which the
/// backend keeps in ranges of elements when one buffer or binding cannot hold it. Elements read
/// back from the start, the middle and the end match the CPU's single-value products.
#[test]
#[ignore = "needs 5 GB of GPU memory: cargo test --release --features gpu --test gpu -- --ignored"]
fn a_million_18d_bivector_vector_products_match_the_cpu() {
    let Some(gpu) = open(GpuOptions {
        max_specialized_entries: 0,
        ..base_options()
    }) else {
        return;
    };
    let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
    let len = 1 << 20;
    let mut values = Values(41);
    let (a, b) = (
        values.batch(metric, grade(2), len),
        values.batch(metric, grade(1), len),
    );
    let product = gpu.product(Product::Geometric, &gpu.upload(&a), &gpu.upload(&b));
    for start in [0, len / 2 - 2, len - 4] {
        let got = gpu.download_elements(&product, start..start + 4);
        let elements = |batch: &Batch<f32, Dynamic<BladeTree<18>>>| {
            Batch::from_values(
                metric,
                &(start..start + 4).map(|i| batch.get(i)).collect::<Vec<_>>(),
            )
        };
        let (a, b) = (elements(&a), elements(&b));
        assert_close(
            &got,
            &a.geometric_product(&b),
            |i| l1(&a, i) * l1(&b, i),
            &format!("elements {start} to {}", start + 3),
        );
    }
}

/// A frame of a simulation: compose every motor with a small motion, then move every point,
/// without reading anything back in between.
#[test]
fn chained_products_stay_on_the_device_and_match_the_cpu() {
    let Some(gpu) = gpu(ShaderMode::Specialized) else {
        return;
    };
    let len = 50_000;
    let pga = Pga3::default();
    let step = Motor::<f32, Pga3>::new_rotation_motor(0.0, 0.0, 0.01)
        * Motor::new_translation_motor(0.0, 0.0, 0.01);
    let steps = Batch::from_values(pga, &vec![step; len]);
    let motors = Batch::from_values(pga, &vec![Motor::<f32, Pga3>::identity(); len]);
    let points: Vec<Vector3<f32>> = (0..len)
        .map(|i| Vector3::new(i as f32 / len as f32, 1.0, 0.0))
        .collect();
    let points = Batch::<f32, Pga3>::from_points(&points);

    let (gsteps, gpoints) = (gpu.upload(&steps), gpu.upload(&points));
    let mut gmotors = gpu.upload(&motors);
    let (mut cmotors, mut cpoints) = (motors, points);
    for _ in 0..10 {
        gmotors = gpu.product(Product::Geometric, &gsteps, &gmotors);
        cmotors = steps.geometric_product(&cmotors);
    }
    let gmoved = gpu.sandwich(&gmotors, &gpoints);
    cpoints = cmotors.sandwich(&cpoints);
    assert!(gmoved.is_on_device());
    // Unit motors and points with coordinates up to 1: the terms stay small.
    assert_close(
        &gpu.download(&gmoved),
        &cpoints,
        |_| 16.0,
        "ten composed steps, then a sandwich",
    );
}

#[test]
fn small_batches_stay_on_the_cpu() {
    let Ok(gpu) = GpuBackend::try_new() else {
        return;
    };
    let points = Batch::<f32, Pga3>::from_points(&[Vector3::new(1.0, 2.0, 3.0)]);
    let uploaded = gpu.upload(&points);
    assert!(!uploaded.is_on_device());
    assert_eq!(gpu.download(&uploaded), points);
}
