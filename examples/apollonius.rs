//! Every circle that touches three others, from one outer product.
//!
//! Apollonius asked, around 200 BC, for the circles tangent to three given circles. There are up
//! to eight, and the usual solution sets up three quadratic equations and eliminates. Points and
//! lines count as circles of radius zero and infinity, and each mix of the three kinds is its
//! own classical construction: the circle through three points, the circles inside and beside a
//! triangle, and so on.
//!
//! Lie sphere geometry does all of them at once. Its algebra for the plane has signature (3, 2):
//! take the conformal model, where a circle is a vector, and add one more basis vector `r` that
//! squares to -1 to carry the radius, with a sign:
//!
//! ```text
//! circle(c, ρ) = c + (c² - ρ²)/2 n∞ + no + ρ r        line(n, d) = n + d n∞ ± r
//! ```
//!
//! Three things follow.
//!
//! * Every circle, line and point is a null vector (it squares to zero), and two of them touch
//!   exactly when their inner product is zero. The sign of ρ is a direction of travel around the
//!   circle, and "touch" means touching while travelling the same way, which is how one equation
//!   covers circles that touch from outside and from inside.
//! * So the circles touching three given ones are the null vectors orthogonal to all three: the
//!   null directions of the plane `dual(s1 ^ s2 ^ s3)`. A plane has two, and the three circles
//!   can be given directions in four ways that matter, which is where eight comes from. The same
//!   lines of code take points, lines and circles in any mix, and one dimension up, in signature
//!   (4, 2), they find the spheres tangent to four spheres.
//! * Growing every circle by the same amount, which no rotation, scaling or inversion of the
//!   plane can do, is a rotor here: `1 - δ/2 r n∞`, a translation along `r`. It keeps circles
//!   touching, so a solution follows its three circles as they shrink. Shrinking until one is a
//!   point is the classical trick for solving the problem by hand.
//!
//! The image has two rows. The top row is four problems solved by the same function: three
//! points, three lines, three circles, and one of each. The bottom row shrinks three circles
//! with the rotor, with the two solutions that touch all three the same way.
//!
//! The run also solves a few hundred thousand random problems as batches on any [`Backend`],
//! and times that against the elimination written out by hand. This is about one idea covering
//! every case, not speed: the hand-written solver wins, and the run says by how much.
//!
//! Run with `cargo run --release --example apollonius`, which writes `target/apollonius.bmp`.
//! Options: `--size N` (the width of one panel), `--problems N`, `--out PATH`, and
//! `--backend cpu|simd|gpu` (the last two need `--features simd` and `--features gpu`).

use std::array;
use std::env;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, CpuBackend, Grades, Metric, Multivector, Product, Signature,
};

/// Lie sphere geometry of the plane: circles, lines and points.
type Plane = Signature<3, 2, 0>;
/// Lie sphere geometry of space: spheres, planes and points.
type Space = Signature<4, 2, 0>;
type Vec3 = [f32; 3];

// ---------------------------------------------------------------------------------------------
// Circles, lines and points as null vectors
// ---------------------------------------------------------------------------------------------

/// A circle or sphere with a direction (the sign of its radius), a point (radius zero), or a
/// line or plane `normal · x = offset` with a side.
#[derive(Debug, Clone, PartialEq)]
enum Object {
    Round {
        centre: Vec<f64>,
        radius: f64,
    },
    Flat {
        normal: Vec<f64>,
        offset: f64,
        side: f64,
    },
}

impl Object {
    fn circle(x: f64, y: f64, radius: f64) -> Self {
        Self::Round {
            centre: vec![x, y],
            radius,
        }
    }

    /// The line through two points.
    fn line(a: [f64; 2], b: [f64; 2]) -> Self {
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        let normal = vec![(a[1] - b[1]) / length, (b[0] - a[0]) / length];
        let offset = normal[0] * a[0] + normal[1] * a[1];
        Self::Flat {
            normal,
            offset,
            side: 1.0,
        }
    }

    /// The same object travelled the other way.
    fn turned(&self) -> Self {
        match self {
            Self::Round { centre, radius } => Self::Round {
                centre: centre.clone(),
                radius: -radius,
            },
            Self::Flat {
                normal,
                offset,
                side,
            } => Self::Flat {
                normal: normal.clone(),
                offset: *offset,
                side: -side,
            },
        }
    }

    /// The coefficients of the object's vector on e1 to e(n+3), in n dimensions of space.
    ///
    /// e(n+1) squares to +1 and e(n+2) to -1, with n∞ = e(n+1) + e(n+2) and
    /// no = (e(n+2) - e(n+1)) / 2, and r = e(n+3) squares to -1.
    fn coefficients(&self) -> Vec<f64> {
        match self {
            Self::Round { centre, radius } => {
                let square: f64 = centre.iter().map(|c| c * c).sum();
                let infinity = 0.5 * (square - radius * radius);
                let mut out = centre.clone();
                out.extend([infinity - 0.5, infinity + 0.5, *radius]);
                out
            }
            Self::Flat {
                normal,
                offset,
                side,
            } => {
                let mut out = normal.clone();
                out.extend([*offset, *offset, *side]);
                out
            }
        }
    }

    /// The object of a null vector's coefficients.
    fn read(coefficients: &[f64]) -> Self {
        let n = coefficients.len() - 3;
        let origin = coefficients[n + 1] - coefficients[n];
        let size = coefficients[..n].iter().map(|c| c * c).sum::<f64>().sqrt();
        // A vector with no part on `no` passes through infinity: it is a line or a plane.
        if origin.abs() < 1e-9 * size.max(coefficients[n + 2].abs()) {
            return Self::Flat {
                normal: coefficients[..n].iter().map(|c| c / size).collect(),
                offset: coefficients[n] / size,
                side: coefficients[n + 2] / size,
            };
        }
        Self::Round {
            centre: coefficients[..n].iter().map(|c| c / origin).collect(),
            radius: coefficients[n + 2] / origin,
        }
    }

    /// Whether two objects are the same set of points, whatever their directions.
    fn same_place(&self, other: &Self) -> bool {
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
        match (self, other) {
            (
                Self::Round { centre, radius },
                Self::Round {
                    centre: c,
                    radius: r,
                },
            ) => close(centre, c) && (radius.abs() - r.abs()).abs() < 1e-6,
            (Self::Flat { .. }, Self::Flat { .. }) => {
                let (a, b) = (self.coefficients(), other.coefficients());
                let n = a.len() - 3;
                let sign = if a.iter().zip(&b).take(n).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                (0..=n).all(|k| (a[k] - sign * b[k]).abs() < 1e-6)
            }
            _ => false,
        }
    }

    /// How far two objects are from touching, by distances alone: the check that does not use
    /// the algebra.
    fn gap(&self, other: &Self) -> f64 {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        match (self, other) {
            (
                Self::Round { centre, radius },
                Self::Round {
                    centre: c,
                    radius: r,
                },
            ) => {
                let apart = centre
                    .iter()
                    .zip(c)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                let outside = (apart - (radius.abs() + r.abs())).abs();
                let inside = (apart - (radius.abs() - r.abs()).abs()).abs();
                outside.min(inside)
            }
            (Self::Round { centre, radius }, Self::Flat { normal, offset, .. })
            | (Self::Flat { normal, offset, .. }, Self::Round { centre, radius }) => {
                ((dot(normal, centre) - offset).abs() - radius.abs()).abs()
            }
            // Two lines touch, at infinity, when they are parallel.
            (Self::Flat { normal, .. }, Self::Flat { normal: m, .. }) => 1.0 - dot(normal, m).abs(),
        }
    }
}

/// The vector with the given coefficients on e1, e2, and so on.
fn vector<M: Metric + Default>(coefficients: &[f64]) -> Multivector<f64, M> {
    let blades = coefficients
        .iter()
        .enumerate()
        .map(|(k, c)| (BladeIndex::new(1 << k), *c));
    Multivector::from_blades(M::default(), blades).expect("the algebra has n + 3 dimensions")
}

/// The coefficients of a vector on its algebra's basis vectors.
fn coefficients<M: Metric>(v: &Multivector<f64, M>) -> Vec<f64> {
    (0..v.metric().dimensions())
        .map(|k| v.get(BladeIndex::new(1 << k)))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Apollonius' problem
// ---------------------------------------------------------------------------------------------

/// The null vectors orthogonal to all of `given`, which must leave a plane over: three vectors
/// in the algebra of the plane, four in that of space.
///
/// The dual of their outer product is that plane as a bivector `B`. When `B² > 0` the plane holds
/// two null directions, and for any vector `u` in it they are `u ± (u << B) / √(B²)`.
fn touching<M: Metric + Default>(given: &[Multivector<f64, M>]) -> Vec<Multivector<f64, M>> {
    let outer = given.iter().skip(1).fold(given[0].clone(), |a, b| a ^ b);
    let plane = outer.dual();
    let square = (&plane * &plane).scalar();
    let size: f64 = plane.coefficients().iter().map(|c| c * c).sum();
    if square <= 1e-12 * size {
        return Vec::new(); // no circle touches all of them travelling these ways
    }
    // Any vector contracted with the plane lies in it; take the one furthest from null.
    let within = (0..M::default().dimensions()).map(|k| {
        let u = Multivector::basis(M::default(), BladeIndex::new(1 << k)) << &plane;
        ((&u * &u).scalar().abs(), u)
    });
    let (_, u) = within
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("the algebra has basis vectors");
    let across = (&u << &plane) / square.sqrt();
    vec![&u + &across, &u - &across]
}

/// Every circle, line or point that touches all of `given`, each listed once.
///
/// The first object keeps its direction and the others are tried both ways. Turning all of them
/// gives the same solutions turned, so this covers every case.
fn solve<M: Metric + Default>(given: &[Object]) -> Vec<Object> {
    let mut found: Vec<Object> = Vec::new();
    for turns in 0..1_usize << (given.len() - 1) {
        let vectors: Vec<Multivector<f64, M>> = given
            .iter()
            .enumerate()
            .map(|(k, object)| {
                let turned = k > 0 && turns >> (k - 1) & 1 == 1;
                let object = if turned {
                    object.turned()
                } else {
                    object.clone()
                };
                vector(&object.coefficients())
            })
            .collect();
        for solution in touching(&vectors) {
            let parts = coefficients(&solution);
            // The point at infinity, n∞ alone, touches every line; it is not a circle to draw.
            let n = parts.len() - 3;
            let largest = parts.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
            let elsewhere = parts[..n].iter().chain(&parts[n + 2..]);
            let at_infinity = (parts[n + 1] - parts[n]).abs() < 1e-9 * largest
                && elsewhere.fold(0.0_f64, |m, c| m.max(c.abs())) < 1e-9 * largest;
            if at_infinity {
                continue;
            }
            let object = Object::read(&parts);
            if !found.iter().any(|other| other.same_place(&object)) {
                for other in given {
                    let gap = object.gap(other);
                    assert!(gap < 1e-6, "a solution misses a given object by {gap}");
                }
                found.push(object);
            }
        }
    }
    found
}

/// The rotor that grows every circle's signed radius by `amount`: a translation along r.
fn grow<M: Metric + Default>(amount: f64) -> Multivector<f64, M> {
    let n = usize::from(M::default().dimensions()) - 3;
    let mut radius = vec![0.0; n + 3];
    radius[n + 2] = amount;
    let mut infinity = vec![0.0; n + 3];
    (infinity[n], infinity[n + 1]) = (1.0, 1.0);
    Multivector::from_scalar(M::default(), 1.0)
        - (vector::<M>(&radius) * vector::<M>(&infinity)) * 0.5
}

/// `object` after the rotor `rotor`.
fn moved<M: Metric + Default>(rotor: &Multivector<f64, M>, object: &Object) -> Object {
    Object::read(&coefficients(
        &rotor.sandwich(&vector(&object.coefficients())),
    ))
}

/// The claims of the doc comment that the image does not show, checked in double precision.
fn check() {
    // Null vectors, and touching as a zero inner product, both ways of touching.
    let (a, b, c) = (
        Object::circle(0.0, 0.0, 2.0),
        Object::circle(3.0, 0.0, -1.0), // outside a: opposite directions
        Object::circle(1.0, 0.0, 1.0),  // inside a: the same direction
    );
    let [va, vb, vc] = [&a, &b, &c].map(|o| vector::<Plane>(&o.coefficients()));
    for v in [&va, &vb, &vc] {
        let square = (v * v).scalar();
        assert!(
            square.abs() < 1e-12,
            "a circle's vector squares to {square}"
        );
    }
    let (outside, inside) = ((&va | &vb).scalar(), (&va | &vc).scalar());
    assert!(
        outside.abs() < 1e-12 && inside.abs() < 1e-12,
        "touching circles have inner products {outside} and {inside}"
    );

    // The growing rotor adds to every signed radius and moves nothing.
    let rotor = grow::<Plane>(0.25);
    let grown = moved(&rotor, &Object::circle(1.5, -2.0, 0.75));
    assert!(
        grown.same_place(&Object::circle(1.5, -2.0, 1.0)),
        "growing by 0.25 gave {grown:?}"
    );

    // One dimension up: the spheres tangent to four spheres, from the same function.
    let spheres = [
        ([0.0, 0.0, 0.0], 1.0),
        ([3.0, 0.2, 0.1], 0.8),
        ([1.2, 2.9, -0.3], 0.7),
        ([1.3, 1.0, 2.6], 0.6),
    ]
    .map(|(centre, radius)| Object::Round {
        centre: centre.to_vec(),
        radius,
    });
    let tangent = solve::<Space>(&spheres);
    assert_eq!(
        tangent.len(),
        16,
        "four spheres apart from one another have 16 tangent spheres"
    );
}

// ---------------------------------------------------------------------------------------------
// Many problems at once
// ---------------------------------------------------------------------------------------------

/// A circle as centre and signed radius.
type Circle = [f32; 3];

/// A small deterministic random number generator (SplitMix64).
struct Random(u64);

impl Random {
    /// A number from 0 to 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1_u64 << 24) as f32
    }
}

/// A batch of circle vectors.
fn circles(circles: &[Circle]) -> Batch<f32, Plane> {
    let rows: Vec<[f32; 5]> = circles
        .iter()
        .map(|[x, y, radius]| {
            let infinity = 0.5 * (x * x + y * y - radius * radius);
            [*x, *y, infinity - 0.5, infinity + 0.5, *radius]
        })
        .collect();
    // The blade set of a batch is that of any value storing the same blades.
    let template = Multivector::<f32, Plane>::from_blades(
        Plane::default(),
        (0..5).map(|k| (BladeIndex::new(1 << k), 1.0)),
    )
    .expect("e1 to e5 are in the algebra");
    let planes = (0..5)
        .flat_map(|k| rows.iter().map(move |row| row[k]))
        .collect();
    Batch::from_planes(Plane::default(), *template.blades(), rows.len(), planes)
        .expect("one plane per basis vector")
}

/// The coefficients on e1 to e5 of every element of a batch of vectors.
fn rows(batch: &Batch<f32, Plane>) -> Vec<[f32; 5]> {
    let parts: [&[f32]; 5] = array::from_fn(|k| {
        batch
            .plane(BladeIndex::new(1 << k))
            .expect("the batch stores e1 to e5")
    });
    (0..batch.len())
        .map(|i| array::from_fn(|k| parts[k][i]))
        .collect()
}

/// The circles touching each triple `(first[i], second[i], third[i])`, at most two each, with
/// every product a batch product: [`touching`] for many problems at once.
fn touching_batch<B: Backend<f32>>(
    backend: &B,
    [first, second, third]: [&[Circle]; 3],
) -> Vec<Vec<Circle>> {
    let algebra = Plane::default();
    let [first, second, third] = [first, second, third].map(|c| backend.upload(&circles(c)));
    let pair = backend.product(Product::Outer, &first, &second);
    let outer = backend.product(Product::Outer, &pair, &third);
    // Times the pseudoscalar: the plane orthogonal to the three, up to a scale that cancels.
    let pseudoscalar = Multivector::<f32, Plane>::basis(algebra, BladeIndex::new(0b11111));
    let plane = backend.product_by_value_rhs(Product::Geometric, &outer, &pseudoscalar);
    // A fixed vector off every axis, contracted with each plane, is a vector in that plane.
    let probe = Multivector::<f32, Plane>::from_blades(
        algebra,
        [0.31, 0.53, 0.71, 1.13, 0.23]
            .into_iter()
            .enumerate()
            .map(|(k, c)| (BladeIndex::new(1 << k), c)),
    )
    .expect("e1 to e5 are in the algebra");
    let within = backend.product_by_value(Product::LeftContraction, &probe, &plane);
    let across = backend.product(Product::LeftContraction, &within, &plane);
    let square = backend.product_kept(Product::Geometric, &plane, &plane, Grades::only(0));

    let (within, across) = (
        rows(&backend.download(&within)),
        rows(&backend.download(&across)),
    );
    let square = backend.download(&square);
    let square = square
        .plane(BladeIndex::SCALAR)
        .expect("a bivector's square has a scalar part");
    (0..square.len())
        .map(|i| {
            if square[i] <= 0.0 {
                return Vec::new();
            }
            let root = square[i].sqrt();
            [1.0, -1.0]
                .into_iter()
                .filter_map(|sign| {
                    let v: [f32; 5] = array::from_fn(|k| within[i][k] + sign * across[i][k] / root);
                    let origin = v[3] - v[2];
                    (origin.abs() > 1e-6 * v[4].abs().max(v[0].hypot(v[1])))
                        .then(|| [v[0] / origin, v[1] / origin, v[4] / origin])
                })
                .collect()
        })
        .collect()
}

/// The same by elimination, as one would write it without the algebra: subtract the first
/// circle's equation from the other two, solve for the centre in terms of the radius, and put
/// that back into the first.
fn touching_by_hand([a, b, c]: [Circle; 3]) -> Vec<Circle> {
    let constant = |[x, y, r]: Circle| x * x + y * y - r * r;
    let row = |other: Circle| {
        (
            2.0 * (a[0] - other[0]),
            2.0 * (a[1] - other[1]),
            constant(a) - constant(other),
            2.0 * (a[2] - other[2]),
        )
    };
    let ((a1, b1, c1, d1), (a2, b2, c2, d2)) = (row(b), row(c));
    let determinant = a1 * b2 - a2 * b1;
    if determinant.abs() < 1e-9 {
        return Vec::new(); // centres in a line: this elimination does not apply
    }
    // The centre is (x0 + x1 r, y0 + y1 r).
    let (x0, x1) = (
        (c1 * b2 - c2 * b1) / determinant,
        (d1 * b2 - d2 * b1) / determinant,
    );
    let (y0, y1) = (
        (a1 * c2 - a2 * c1) / determinant,
        (a1 * d2 - a2 * d1) / determinant,
    );
    let (dx, dy) = (x0 - a[0], y0 - a[1]);
    let (p, q, s) = (
        x1 * x1 + y1 * y1 - 1.0,
        2.0 * (dx * x1 + dy * y1 + a[2]),
        dx * dx + dy * dy - a[2] * a[2],
    );
    let radii = if p.abs() < 1e-9 {
        vec![-s / q]
    } else {
        let discriminant = q * q - 4.0 * p * s;
        if discriminant < 0.0 {
            return Vec::new();
        }
        let root = discriminant.sqrt();
        vec![(-q + root) / (2.0 * p), (-q - root) / (2.0 * p)]
    };
    radii
        .into_iter()
        .map(|r| [x0 + x1 * r, y0 + y1 * r, r])
        .collect()
}

/// Solves `count` random problems both ways, checks they agree, and prints the two times.
fn race<B: Backend<f32>>(backend: &B, name: &str, count: usize) {
    let mut random = Random(1);
    let mut triples: [Vec<Circle>; 3] = array::from_fn(|_| Vec::with_capacity(count));
    for i in 0..count {
        for (k, circles) in triples.iter_mut().enumerate() {
            let radius = 0.2 + random.next();
            // Each problem takes one of the four ways to give its circles directions.
            let turned = k > 0 && i >> (k - 1) & 1 == 1;
            circles.push([
                6.0 * random.next() - 3.0,
                6.0 * random.next() - 3.0,
                if turned { -radius } else { radius },
            ]);
        }
    }
    let input = [&triples[0][..], &triples[1][..], &triples[2][..]];
    let start = Instant::now();
    let ours = touching_batch(backend, input);
    let batch_time = start.elapsed();
    let start = Instant::now();
    let theirs: Vec<Vec<Circle>> = (0..count)
        .map(|i| touching_by_hand([triples[0][i], triples[1][i], triples[2][i]]))
        .collect();
    let hand_time = start.elapsed();

    // Single precision loses digits on huge circles; count the problems where both agree.
    let (mut agree, mut solutions) = (0, 0);
    for (ours, theirs) in ours.iter().zip(&theirs) {
        solutions += theirs.len();
        let matched = |a: &Circle| {
            theirs.iter().any(|b| {
                let scale = 1.0 + b[2].abs();
                (0..3).all(|k| (a[k] - b[k]).abs() < 2e-2 * scale)
            })
        };
        agree += usize::from(ours.len() == theirs.len() && ours.iter().all(matched));
    }
    assert!(
        agree * 100 >= count * 97,
        "only {agree} of {count} problems agree with the elimination"
    );
    let each = |time: Duration| time.as_secs_f64() * 1e9 / count as f64;
    println!("\n{count} random problems of three circles, {solutions} tangent circles in all:");
    println!(
        "    {:>6.0} ns each as batches on {name}, both ways agreeing on {:.2}% of the problems",
        each(batch_time),
        100.0 * agree as f64 / count as f64
    );
    println!(
        "    {:>6.0} ns each by elimination on one thread: no speed claim, the elimination is faster",
        each(hand_time)
    );
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

/// A grid of square panels showing the plane from -`EXTENT` to `EXTENT`.
struct Image {
    panel: usize,
    width: usize,
    height: usize,
    colors: Vec<Vec3>,
}

impl Image {
    const GAP: usize = 4;
    const EXTENT: f64 = 5.0;

    fn new(panel: usize, columns: usize, rows: usize) -> Self {
        let width = columns * panel + (columns - 1) * Self::GAP;
        let height = rows * panel + (rows - 1) * Self::GAP;
        Self {
            panel,
            width,
            height,
            colors: vec![[0.25; 3]; width * height],
        }
    }

    /// Draws the given objects filled or in dark ink, and the solutions as coloured outlines.
    fn draw(&mut self, (column, row): (usize, usize), given: &[Object], solutions: &[Object]) {
        const INK: [Vec3; 8] = [
            [0.86, 0.2, 0.18],
            [0.1, 0.45, 0.8],
            [0.95, 0.6, 0.05],
            [0.2, 0.62, 0.3],
            [0.6, 0.3, 0.75],
            [0.05, 0.65, 0.7],
            [0.85, 0.35, 0.6],
            [0.5, 0.42, 0.2],
        ];
        let pixel = 2.0 * Self::EXTENT / self.panel as f64;
        // How far a point is from an object's outline, negative inside a circle.
        let distance = |object: &Object, x: f64, y: f64| match object {
            Object::Round { centre, radius } => (x - centre[0]).hypot(y - centre[1]) - radius.abs(),
            Object::Flat { normal, offset, .. } => (normal[0] * x + normal[1] * y - offset).abs(),
        };
        let (left, top) = (
            column * (self.panel + Self::GAP),
            row * (self.panel + Self::GAP),
        );
        for py in 0..self.panel {
            for px in 0..self.panel {
                let x = (px as f64 + 0.5) * pixel - Self::EXTENT;
                let y = Self::EXTENT - (py as f64 + 0.5) * pixel;
                let mut color = [0.97, 0.96, 0.93];
                for object in given {
                    let d = distance(object, x, y);
                    let point = matches!(object, Object::Round { radius, .. } if *radius == 0.0);
                    if point && d < 3.5 * pixel || !point && d.abs() < 1.2 * pixel {
                        color = [0.1, 0.1, 0.12];
                    } else if !point && d < 0.0 && matches!(object, Object::Round { .. }) {
                        color = [0.8, 0.8, 0.78];
                    }
                }
                for (k, solution) in solutions.iter().enumerate() {
                    if distance(solution, x, y).abs() < 1.1 * pixel {
                        color = INK[k % INK.len()];
                    }
                }
                self.colors[(top + py) * self.width + left + px] = color;
            }
        }
    }
}

/// Writes a 24-bit BMP, which every image viewer and browser opens.
fn write_bmp(path: &Path, width: usize, height: usize, image: &[Vec3]) -> io::Result<()> {
    let stride = (3 * width).next_multiple_of(4);
    let size = 54 + stride * height;
    let mut bytes = Vec::with_capacity(size);
    bytes.extend_from_slice(b"BM");
    bytes.extend_from_slice(&(size as u32).to_le_bytes());
    bytes.extend_from_slice(&[0; 4]);
    bytes.extend_from_slice(&54_u32.to_le_bytes());
    bytes.extend_from_slice(&40_u32.to_le_bytes());
    bytes.extend_from_slice(&(width as i32).to_le_bytes());
    bytes.extend_from_slice(&(height as i32).to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&24_u16.to_le_bytes());
    bytes.extend_from_slice(&[0; 24]);
    // Rows run bottom to top, pixels blue, green, red.
    for line in (0..height).rev() {
        for [r, g, b] in &image[line * width..(line + 1) * width] {
            let byte = |c: &f32| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
            bytes.extend_from_slice(&[byte(b), byte(g), byte(r)]);
        }
        bytes.resize(bytes.len() + stride - 3 * width, 0);
    }
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    fs::write(path, bytes)
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

struct Options {
    size: usize,
    problems: usize,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            size: 320,
            problems: 400_000,
            backend: "cpu".to_owned(),
            out: "target/apollonius.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let number = || {
                text.parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 32)
                    .unwrap_or_else(|| panic!("{flag} needs a number from 32, not {text}"))
            };
            match flag.as_str() {
                "--size" => options.size = number(),
                "--problems" => options.problems = number(),
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

fn run<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    check();
    println!(
        "checked: circles are null vectors, touching is a zero inner product, and four spheres have 16 tangent spheres\n"
    );

    let point = |x, y| Object::circle(x, y, 0.0);
    let triangle = [[-1.5, -1.1], [1.7, -1.3], [0.3, 1.5]];
    let three_circles = [
        Object::circle(-1.5, -0.7, 1.0),
        Object::circle(1.6, -1.0, 0.75),
        Object::circle(0.3, 1.7, 0.5),
    ];
    let problems: [(&str, [Object; 3]); 4] = [
        (
            "three points",
            [point(-2.6, -1.4), point(2.8, -0.6), point(0.4, 3.0)],
        ),
        (
            "three lines",
            [
                Object::line(triangle[0], triangle[1]),
                Object::line(triangle[1], triangle[2]),
                Object::line(triangle[2], triangle[0]),
            ],
        ),
        ("three circles", three_circles.clone()),
        (
            "a point, a line and a circle",
            [
                point(-2.2, 1.6),
                Object::line([-1.0, -2.6], [1.0, -2.6]),
                Object::circle(1.5, 0.7, 1.1),
            ],
        ),
    ];
    let mut image = Image::new(options.size, problems.len(), 2);
    for (column, (name, given)) in problems.iter().enumerate() {
        let solutions = solve::<Plane>(given);
        println!("{name}: {} tangent circles", solutions.len());
        image.draw((column, 0), given, &solutions);
    }

    // The bottom row: the three circles shrink until the smallest is a point, and the two
    // solutions that touch all three the same way follow, moved by the same rotor.
    let vectors: Vec<_> = three_circles
        .iter()
        .map(|o| vector::<Plane>(&o.coefficients()))
        .collect();
    let followers: Vec<Object> = touching(&vectors)
        .iter()
        .map(|v| Object::read(&coefficients(v)))
        .collect();
    assert_eq!(followers.len(), 2, "three separate circles have two such");
    for column in 0..4 {
        let rotor = grow::<Plane>(-0.5 * column as f64 / 3.0);
        let given: Vec<Object> = three_circles.iter().map(|o| moved(&rotor, o)).collect();
        let solutions: Vec<Object> = followers.iter().map(|o| moved(&rotor, o)).collect();
        for solution in &solutions {
            for object in &given {
                let gap = solution.gap(object);
                assert!(gap < 1e-9, "after shrinking, a solution misses by {gap}");
            }
        }
        image.draw((column, 1), &given, &solutions);
    }
    println!(
        "shrinking by one rotor: the two circles that touch all three the same way still touch them"
    );

    race(backend, name, options.problems);

    write_bmp(
        Path::new(&options.out),
        image.width,
        image.height,
        &image.colors,
    )
    .unwrap_or_else(|error| panic!("cannot write {}: {error}", options.out));
    println!(
        "\n{}: four problems above, and three circles shrinking to a point below",
        options.out
    );
}

fn main() {
    let options = Options::parse();
    println!(
        "Lie sphere geometry of the plane, signature (3, 2, 0): 5 dimensions, 32 basis blades"
    );
    match options.backend.as_str() {
        "cpu" => run(&CpuBackend::parallel(), "CpuBackend", &options),
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let name = format!("SimdBackend ({})", backend.instruction_set());
            run(&backend, &name, &options);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            run(&backend, &name, &options);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
