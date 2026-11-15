//! Single-value throughput of products in 18 dimensions, where blade sets are trees.
//!
//! Results are recorded in `BENCHMARKS.md`.

use std::hint;
use std::str::FromStr;

use criterion::{Criterion, criterion_group, criterion_main};
use seagrass_math::{BladeIndex, BladeSet, Euclid18, Grades, Multivector, Qcga};

type E18 = Multivector<f64, Euclid18>;

/// Every blade of grade `k` of the 18D algebra, with coefficients that vary.
fn grade(k: u32) -> E18 {
    let blades = (0..1_u32 << 18)
        .filter(|bits| bits.count_ones() == k)
        .enumerate()
        .map(|(i, bits)| (BladeIndex::new(bits), 1.0 + (i % 7) as f64 * 0.25));
    E18::from_blades(Euclid18::default(), blades).expect("every blade is in the algebra")
}

fn products_18d(c: &mut Criterion) {
    let (a, b) = (grade(1), grade(1) * 0.5);
    c.bench_function("18d vector * vector (18 x 18)", |bench| {
        bench.iter(|| hint::black_box(&a) * hint::black_box(&b))
    });

    let bivector = grade(2);
    c.bench_function("18d bivector * vector (153 x 18)", |bench| {
        bench.iter(|| hint::black_box(&bivector) * hint::black_box(&a))
    });

    // A rotor of the shape 1 + bivector: 136,494 terms over every output, 7,974 for grade 1.
    let rotor = &(&bivector * 0.01) + 1.0;
    c.bench_function("18d rotor on vector (154 x 18)", |bench| {
        bench.iter(|| hint::black_box(&rotor).sandwich(hint::black_box(&a)))
    });
    c.bench_function("18d rotor on vector (154 x 18), grade 1 kept", |bench| {
        bench.iter(|| hint::black_box(&rotor).sandwich_kept(hint::black_box(&a), Grades::only(1)))
    });
}

/// A point of quadric conformal geometric algebra, (9, 6, 0): the vector x + its six quadratic
/// terms on the null vectors e∞i = e(3+i) + e(9+i), plus the three origins
/// eoi = (e(9+i) - e(3+i)) / 2.
fn qcga_point(x: f64, y: f64, z: f64) -> Multivector<f64, Qcga> {
    let v = |s: &str| Multivector::<f64, Qcga>::from_str(s).expect("a valid multivector literal");
    let inf = |i: u32| v(&format!("e{} + e_{}", 3 + i, 9 + i));
    let origin = |i: u32| v(&format!("0.5e_{} - 0.5e{}", 9 + i, 3 + i));
    v("e1") * x
        + v("e2") * y
        + v("e3") * z
        + inf(1) * (0.5 * x * x)
        + inf(2) * (0.5 * y * y)
        + inf(3) * (0.5 * z * z)
        + inf(4) * (x * y)
        + inf(5) * (x * z)
        + inf(6) * (y * z)
        + origin(1)
        + origin(2)
        + origin(3)
}

fn qcga(c: &mut Criterion) {
    let (p, q) = (qcga_point(1.0, 2.0, -1.0), qcga_point(0.5, -1.0, 3.0));
    c.bench_function("qcga point | point (15 x 15)", |bench| {
        bench.iter(|| hint::black_box(&p) | hint::black_box(&q))
    });
    c.bench_function("qcga point * point (15 x 15)", |bench| {
        bench.iter(|| hint::black_box(&p) * hint::black_box(&q))
    });
}

criterion_group!(benches, products_18d, qcga);
criterion_main!(benches);
