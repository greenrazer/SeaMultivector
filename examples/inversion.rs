//! A fractal made by turning spheres inside out: an Apollonian packing grown with one batched
//! sandwich product per mirror, in the plane, in space and in four dimensions from the same code.
//!
//! Inverting in a sphere of centre o and radius k sends the point at distance d from o to the
//! point at distance k²/d on the same ray. Spheres go to spheres, and spheres that touch still
//! touch afterwards. Start with a few spheres that all touch one another, invert them in a few
//! well-chosen mirror spheres, invert the results again, and the gaps fill with ever smaller
//! spheres: the Apollonian gasket in the plane, and its three-dimensional cousin in space.
//!
//! Conformal geometric algebra (signature (n + 1, 1, 0) for n-dimensional space) makes this short:
//!
//! * A sphere of centre c and radius r is one vector, `c + (c² - r²)/2 n∞ + n0`, where
//!   `n∞ = e₊ + e₋` and `n0 = (e₋ - e₊)/2` are built from the two extra basis vectors. Scaled so
//!   that it squares to 1, the coefficient on n0 is 1/r, and a plane is the same kind of vector
//!   with that coefficient zero.
//! * Inverting a sphere `x` in a sphere `s` is the sandwich `s x s` (up to a sign, which a sphere
//!   vector does not care about). The sandwich is linear in `x`, so one mirror applied to a batch
//!   is one small matrix, 5 × 5 in space, that every sphere of the batch multiplies.
//! * The mirror that leaves n + 1 spheres in place is the dual of their outer product. Nothing
//!   here is specific to three dimensions.
//!
//! The example starts from n + 1 unit spheres centred on a regular simplex and the sphere that
//! encloses them, n + 2 spheres that all touch. Each of the n + 2 mirrors is orthogonal to all of
//! them but one. Every level inverts the whole current batch in every mirror, keeps the images
//! that are new and at least a pixel in radius, and repeats until nothing new appears.
//!
//! What to take from the output:
//!
//! * The function that grows the packing is generic over the algebra and over the [`Backend`]. It
//!   runs here in `Cga2` (circles), `Cga3` (spheres, the image) and `Cga4` (four-dimensional
//!   space, where the images overlap, so it is stopped after a few levels), on one thread, with
//!   SIMD or on a GPU.
//! * It is not the fastest way to invert a sphere on a CPU. The classical formula on centres and
//!   radii, written by hand, is timed against the sandwich on the same spheres, and the formula
//!   wins by 3 to 10 times on one thread: it is a dozen operations against a dense 5 × 5 matrix,
//!   and it needs no conversion to give a centre and a radius. Only the GPU backend, with large
//!   batches left on the device, gets ahead of the one-thread formula. Both numbers are printed.
//! * The formula divides by zero for a sphere through the mirror's centre, whose image is a
//!   plane; the vector form returns that plane and inverts it back.
//!
//! Every image is checked against the classical formula, touching spheres are checked to stay
//! touching, and inverting twice is checked to give back the original.
//!
//! Run with `cargo run --release --example inversion`, which writes `target/inversion.bmp` (the
//! packing in space, cut open) and `target/inversion_2d.bmp` (the gasket in the plane). Options:
//! `--size N` (the image's side in pixels), `--pixels X` (the smallest radius kept, in pixels),
//! `--out PATH`, and `--backend cpu|simd|gpu` (the last two need `--features simd` and
//! `--features gpu`; the GPU computes in `f32`, and batches below 20,000 spheres stay on the
//! CPU).

use std::any::type_name;
use std::collections::HashMap;
use std::env;
use std::f64::consts::{SQRT_2, TAU};
use std::fs;
use std::hint::black_box;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, Cga2, Cga3, Cga4, Coefficient, CpuBackend, Grades, Metric,
    Multivector,
};

/// Timed runs of each contender; the best one counts.
const RUNS: usize = 9;
/// Levels of inversion in four dimensions, where the images overlap and never run out.
const LEVELS_4D: usize = 4;

type Vec3 = [f64; 3];

// ---------------------------------------------------------------------------------------------
// Coefficients
// ---------------------------------------------------------------------------------------------

/// A coefficient type and how far its rounding may move a sphere.
trait Scalar: Coefficient {
    /// The largest difference, in units of space, between an image and the classical formula.
    const AGREEMENT: f64;
    /// How close two images must be to count as one sphere, as a fraction of the smallest radius
    /// kept. Different spheres of a packing are at least two such radii apart.
    const DUPLICATE: f64;
}

impl Scalar for f32 {
    const AGREEMENT: f64 = 1e-4;
    const DUPLICATE: f64 = 0.2;
}

impl Scalar for f64 {
    const AGREEMENT: f64 = 1e-9;
    const DUPLICATE: f64 = 1e-6;
}

fn real<T: Coefficient>(x: f64) -> T {
    T::from(x).expect("f32 and f64 hold every number used here")
}

fn wide<T: Coefficient>(x: T) -> f64 {
    x.to_f64().expect("f32 and f64 convert to f64")
}

// ---------------------------------------------------------------------------------------------
// Spheres as vectors
// ---------------------------------------------------------------------------------------------

/// A sphere by its centre and radius.
#[derive(Debug, Clone)]
struct Ball {
    centre: Vec<f64>,
    radius: f64,
}

/// The basis vector e(k+1).
fn basis_vector(k: usize) -> BladeIndex {
    BladeIndex::new(1 << k)
}

/// The number of basis vectors of `M`: n for space, then e₊ and e₋.
fn dimension<M: Metric + Default>() -> usize {
    usize::from(M::default().dimensions())
}

/// The vector with the given coefficients on e1 to e(n+2).
fn vector<T: Coefficient, M: Metric + Default>(row: &[T]) -> Multivector<T, M> {
    assert_eq!(row.len(), dimension::<M>(), "one coefficient per vector");
    let blades = row.iter().enumerate().map(|(k, c)| (basis_vector(k), *c));
    Multivector::from_blades(M::default(), blades).expect("e1 to e(n+2) are in the algebra")
}

/// The coefficients of a vector on e1 to e(n+2).
fn row_of<M: Metric + Default>(value: &Multivector<f64, M>) -> Vec<f64> {
    (0..dimension::<M>())
        .map(|k| value.get(basis_vector(k)))
        .collect()
}

/// The sphere as the coefficients of `(c + (c² - r²)/2 n∞ + n0) / r`, which squares to 1.
///
/// With `n∞ = e₊ + e₋` and `n0 = (e₋ - e₊)/2`, a vector `c + a n∞ + w n0` has `a - w/2` on e₊ and
/// `a + w/2` on e₋.
fn sphere_row(ball: &Ball) -> Vec<f64> {
    let Ball { centre, radius } = ball;
    let a = 0.5 * (centre.iter().map(|c| c * c).sum::<f64>() - radius * radius);
    let mut row: Vec<f64> = centre.iter().map(|c| c / radius).collect();
    row.push((a - 0.5) / radius);
    row.push((a + 0.5) / radius);
    row
}

/// What a vector of any scale stands for.
enum Shape {
    Sphere(Ball),
    /// The plane of points x with `normal · x = offset`.
    Plane {
        normal: Vec<f64>,
        offset: f64,
    },
}

/// Reads a vector `c + a n∞ + w n0`: the sphere of centre c/w, or a plane when w is zero.
fn read(row: &[f64]) -> Shape {
    let n = row.len() - 2;
    let weight = row[n + 1] - row[n];
    let a = 0.5 * (row[n] + row[n + 1]);
    let length = row[..n].iter().map(|c| c * c).sum::<f64>().sqrt();
    if weight.abs() <= 1e-6 * length {
        return Shape::Plane {
            normal: row[..n].iter().map(|c| c / length).collect(),
            offset: a / length,
        };
    }
    let centre: Vec<f64> = row[..n].iter().map(|c| c / weight).collect();
    let square = centre.iter().map(|c| c * c).sum::<f64>() - 2.0 * a / weight;
    Shape::Sphere(Ball {
        centre,
        radius: square.sqrt(),
    })
}

/// The batch whose element i has `rows[i]` as its coefficients.
fn batch<T: Coefficient, M: Metric + Default>(rows: &[Vec<f64>]) -> Batch<T, M> {
    let dim = dimension::<M>();
    let mut planes = Vec::with_capacity(dim * rows.len());
    for k in 0..dim {
        planes.extend(rows.iter().map(|row| real::<T>(row[k])));
    }
    from_planes(rows.len(), planes)
}

/// The batch of `len` vectors with the given coefficients, one plane per basis vector.
fn from_planes<T: Coefficient, M: Metric + Default>(len: usize, planes: Vec<T>) -> Batch<T, M> {
    // The blade set of a batch is that of any value storing the same blades.
    let template = vector::<T, M>(&vec![T::one(); dimension::<M>()]);
    Batch::from_planes(M::default(), template.blades().clone(), len, planes)
        .expect("one plane per basis vector")
}

/// The coefficients of element `i` of a batch of vectors.
fn element<T: Coefficient, M: Metric + Default>(batch: &Batch<T, M>, i: usize) -> Vec<f64> {
    let len = batch.len();
    let planes = batch.planes();
    assert_eq!(
        planes.len(),
        dimension::<M>() * len,
        "the image of a vector stores every basis vector"
    );
    (0..dimension::<M>())
        .map(|k| wide(planes[k * len + i]))
        .collect()
}

/// Inverts every sphere of `spheres` in `mirror`: the sandwich `mirror x mirror`, kept to grade 1.
fn invert<T: Coefficient, M: Metric + Default, B: Backend<T>>(
    backend: &B,
    mirror: &Multivector<T, M>,
    spheres: &B::Buffer<M>,
) -> B::Buffer<M> {
    backend.sandwich_by_value_kept(mirror, spheres, Grades::only(1))
}

/// The classical inversion of a sphere in the sphere `mirror`: writes the image's centre and
/// returns its radius.
///
/// The image of centre c and radius r is `o + f (c - o)` with radius `|f| r`, where
/// `f = k² / (|c - o|² - r²)`. A sphere through o makes the divisor zero.
fn invert_classically(mirror: &Ball, centre: &[f64], radius: f64, image: &mut [f64]) -> f64 {
    let o = &mirror.centre;
    let power = centre
        .iter()
        .zip(o)
        .map(|(c, o)| (c - o) * (c - o))
        .sum::<f64>()
        - radius * radius;
    let factor = mirror.radius * mirror.radius / power;
    for ((image, c), o) in image.iter_mut().zip(centre).zip(o) {
        *image = o + factor * (c - o);
    }
    (factor * radius).abs()
}

// ---------------------------------------------------------------------------------------------
// The starting spheres and their mirrors
// ---------------------------------------------------------------------------------------------

/// A mirror sphere, as a unit vector and as a centre and radius.
struct Mirror {
    row: Vec<f64>,
    ball: Ball,
}

impl Mirror {
    fn value<T: Coefficient, M: Metric + Default>(&self) -> Multivector<T, M> {
        let row: Vec<T> = self.row.iter().map(|c| real(*c)).collect();
        vector(&row)
    }
}

/// n + 2 spheres of n-dimensional space that all touch one another, and the n + 2 mirrors that
/// each leave all but one of them in place.
struct Start {
    /// n + 1 unit spheres on a regular simplex, then the sphere that encloses them.
    spheres: Vec<Ball>,
    mirrors: Vec<Mirror>,
}

impl Start {
    fn new<M: Metric + Default>() -> Self {
        let n = dimension::<M>() - 2;
        let count = n as f64;
        // A regular simplex of edge 2: √2 along each axis, and an apex on the diagonal.
        let apex = (SQRT_2 + (2.0 + 2.0 * count).sqrt()) / count;
        let mut vertices: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|k| if k == i { SQRT_2 } else { 0.0 }).collect())
            .collect();
        vertices.push(vec![apex; n]);
        let middle: Vec<f64> = (0..n)
            .map(|k| vertices.iter().map(|v| v[k]).sum::<f64>() / (count + 1.0))
            .collect();
        for vertex in &mut vertices {
            for (c, m) in vertex.iter_mut().zip(&middle) {
                *c -= m;
            }
        }
        let reach = vertices[0].iter().map(|c| c * c).sum::<f64>().sqrt();
        let mut spheres: Vec<Ball> = vertices
            .into_iter()
            .map(|centre| Ball {
                centre,
                radius: 1.0,
            })
            .collect();
        spheres.push(Ball {
            centre: vec![0.0; n],
            radius: 1.0 + reach,
        });

        // Unit sphere vectors touch exactly when their inner product is 1 or -1.
        let vectors: Vec<Multivector<f64, M>> =
            spheres.iter().map(|s| vector(&sphere_row(s))).collect();
        for (i, a) in vectors.iter().enumerate() {
            for b in &vectors[..i] {
                let inner = (a | b).scalar();
                assert!(
                    (inner.abs() - 1.0).abs() < 1e-12,
                    "the starting spheres should touch, but their inner product is {inner}"
                );
            }
        }

        // The sphere orthogonal to n + 1 others is the dual of their outer product.
        let mirrors = (0..n + 2)
            .map(|left_out| {
                let mut others = vectors
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != left_out)
                    .map(|(_, v)| v.clone());
                let first = others.next().expect("at least four spheres");
                let mirror = others.fold(first, |blade, v| blade ^ v).dual();
                let square = (&mirror * &mirror).scalar();
                assert!(square > 1e-12, "the mirror should be a real sphere");
                let mirror = mirror / square.sqrt();
                for (j, v) in vectors.iter().enumerate() {
                    let inner = (&mirror | v).scalar();
                    assert!(
                        j == left_out || inner.abs() < 1e-9,
                        "mirror {left_out} should be orthogonal to sphere {j}, not {inner}"
                    );
                }
                let row = row_of(&mirror);
                let Shape::Sphere(ball) = read(&row) else {
                    panic!("mirror {left_out} should be a sphere, not a plane");
                };
                Mirror { row, ball }
            })
            .collect();
        Self { spheres, mirrors }
    }

    /// The index of the enclosing sphere.
    fn outer(&self) -> usize {
        self.spheres.len() - 1
    }
}

// ---------------------------------------------------------------------------------------------
// The spheres found so far
// ---------------------------------------------------------------------------------------------

/// Spheres with a grid over their centres, to tell whether a sphere is already there.
struct Packing {
    n: usize,
    /// n coordinates per sphere.
    centres: Vec<f64>,
    radii: Vec<f64>,
    /// The side of a grid cell.
    cell: f64,
    /// How far apart two readings of one sphere may be.
    slack: f64,
    /// The last sphere added to each grid cell, by the cell's hash.
    last: HashMap<u64, u32>,
    /// For each sphere, the one added before it to a cell of the same hash.
    previous: Vec<u32>,
}

/// The entry that ends a chain of [`Packing::previous`].
const NONE: u32 = u32::MAX;

impl Packing {
    fn new(n: usize, cell: f64, slack: f64) -> Self {
        assert!(
            n <= 16,
            "conformal algebras go up to 16 dimensions of space"
        );
        assert!(slack < 0.5 * cell, "a sphere may straddle only two cells");
        Self {
            n,
            centres: Vec::new(),
            radii: Vec::new(),
            cell,
            slack,
            last: HashMap::new(),
            previous: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.radii.len()
    }

    fn centre(&self, i: usize) -> &[f64] {
        &self.centres[self.n * i..self.n * (i + 1)]
    }

    fn hash(cells: impl Iterator<Item = i64>) -> u64 {
        cells.fold(0x9e37_79b9_7f4a_7c15, |hash, cell| {
            let mixed = (hash ^ cell as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed ^ (mixed >> 29)
        })
    }

    /// Whether a sphere within the slack of this one is stored.
    fn contains(&self, centre: &[f64], radius: f64) -> bool {
        // A centre within the slack of a cell's wall may be stored on either side of it.
        let mut cells = [[0_i64; 2]; 16];
        let mut walls = Vec::new();
        for (k, c) in centre.iter().enumerate() {
            let low = ((c - self.slack) / self.cell).floor() as i64;
            let high = ((c + self.slack) / self.cell).floor() as i64;
            cells[k] = [low, high];
            if low != high {
                walls.push(k);
            }
        }
        (0..1_usize << walls.len()).any(|choice| {
            let side = |k: usize| {
                let wall = walls.iter().position(|w| *w == k);
                wall.map_or(0, |bit| choice >> bit & 1)
            };
            let hash = Self::hash((0..self.n).map(|k| cells[k][side(k)]));
            let mut at = self.last.get(&hash).copied().unwrap_or(NONE);
            while at != NONE {
                let i = at as usize;
                let near = |(a, b): (&f64, &f64)| (a - b).abs() <= self.slack;
                if (self.radii[i] - radius).abs() <= self.slack
                    && self.centre(i).iter().zip(centre).all(near)
                {
                    return true;
                }
                at = self.previous[i];
            }
            false
        })
    }

    fn push(&mut self, centre: &[f64], radius: f64) {
        let index = u32::try_from(self.len()).expect("fewer than 2³² spheres");
        let hash = Self::hash(centre.iter().map(|c| (c / self.cell).floor() as i64));
        self.previous
            .push(self.last.insert(hash, index).unwrap_or(NONE));
        self.centres.extend_from_slice(centre);
        self.radii.push(radius);
    }
}

// ---------------------------------------------------------------------------------------------
// Growing the packing
// ---------------------------------------------------------------------------------------------

/// A packing and how it was found.
struct Growth {
    packing: Packing,
    levels: usize,
    /// Inversions computed.
    images: usize,
    /// Images left out for being smaller than the smallest radius kept.
    small: usize,
    /// Images left out for being spheres already found.
    repeats: usize,
    /// Batched sandwich products run, one per mirror and level.
    sandwiches: usize,
    /// The time spent uploading, multiplying and downloading.
    multiplying: Duration,
    total: Duration,
    /// The largest difference between an image and the classical formula.
    worst: f64,
}

/// Inverts the starting spheres in every mirror, then the images in every mirror, and so on,
/// keeping each new sphere of radius at least `smallest`, for at most `max_levels` levels.
///
/// An inversion shrinks every sphere outside its mirror, and every sphere of the packing is
/// reached from a larger one that way, so leaving out the small images loses no large one.
fn grow<T: Scalar, M: Metric + Default, B: Backend<T>>(
    backend: &B,
    start: &Start,
    smallest: f64,
    max_levels: usize,
) -> Growth {
    let clock = Instant::now();
    let dim = dimension::<M>();
    let n = dim - 2;
    let mirrors: Vec<Multivector<T, M>> = start.mirrors.iter().map(Mirror::value).collect();
    let cell = if smallest > 0.0 { smallest } else { 1e-2 };
    let mut growth = Growth {
        packing: Packing::new(n, cell, T::DUPLICATE * cell),
        levels: 0,
        images: 0,
        small: 0,
        repeats: 0,
        sandwiches: 0,
        multiplying: Duration::ZERO,
        total: Duration::ZERO,
        worst: 0.0,
    };
    for sphere in &start.spheres {
        growth.packing.push(&sphere.centre, sphere.radius);
    }
    // The spheres added by the last level: their indices, and their vectors as a batch.
    let mut frontier: Vec<usize> = (0..start.spheres.len()).collect();
    let rows: Vec<Vec<f64>> = start.spheres.iter().map(sphere_row).collect();
    let mut spheres = batch::<T, M>(&rows);
    let (mut centre, mut expected) = (vec![0.0; n], vec![0.0; n]);

    while !frontier.is_empty() && growth.levels < max_levels {
        let len = frontier.len();
        let multiplying = Instant::now();
        let uploaded = backend.upload(&spheres);
        // Queue every mirror first, so a GPU runs them in one submission.
        let queued: Vec<_> = mirrors
            .iter()
            .map(|mirror| invert(backend, mirror, &uploaded))
            .collect();
        let images: Vec<Batch<T, M>> = queued.iter().map(|b| backend.download(b)).collect();
        growth.multiplying += multiplying.elapsed();
        growth.sandwiches += mirrors.len();

        let mut next = Vec::new();
        let mut next_planes = vec![Vec::new(); dim];
        for (mirror, image) in start.mirrors.iter().zip(&images) {
            let planes = image.planes();
            assert_eq!(
                planes.len(),
                dim * len,
                "the image of a vector stores every basis vector"
            );
            for (i, parent) in frontier.iter().enumerate() {
                // The images square to 1 like their originals, so the weight on n0 is 1/r.
                let weight = wide(planes[(n + 1) * len + i] - planes[n * len + i]);
                let radius = 1.0 / weight.abs();
                assert!(radius.is_finite(), "no sphere here passes through a mirror");
                for (k, c) in centre.iter_mut().enumerate() {
                    *c = wide(planes[k * len + i]) / weight;
                }
                let expected_radius = invert_classically(
                    &mirror.ball,
                    growth.packing.centre(*parent),
                    growth.packing.radii[*parent],
                    &mut expected,
                );
                let apart = centre.iter().zip(&expected).map(|(a, b)| (a - b).abs());
                let error = apart.fold((radius - expected_radius).abs(), f64::max);
                growth.worst = growth.worst.max(error);
                growth.images += 1;
                if radius < smallest {
                    growth.small += 1;
                } else if growth.packing.contains(&centre, radius) {
                    growth.repeats += 1;
                } else {
                    next.push(growth.packing.len());
                    growth.packing.push(&centre, radius);
                    for (k, plane) in next_planes.iter_mut().enumerate() {
                        plane.push(planes[k * len + i]);
                    }
                }
            }
        }
        spheres = from_planes(next.len(), next_planes.concat());
        frontier = next;
        growth.levels += 1;
    }
    assert!(
        growth.worst < T::AGREEMENT,
        "a sandwich and the classical formula differ by {}",
        growth.worst
    );
    growth.total = clock.elapsed();
    growth
}

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// Walks the starting spheres through `steps` inversions, all of them in the same mirror each
/// step, and checks from their centres and radii that every two still touch. Returns the largest
/// gap or overlap found, as a fraction of the smaller radius.
fn touching_spheres_stay_touching<T: Scalar, M: Metric + Default, B: Backend<T>>(
    backend: &B,
    start: &Start,
    steps: usize,
) -> f64 {
    let rows: Vec<Vec<f64>> = start.spheres.iter().map(sphere_row).collect();
    let mut spheres = batch::<T, M>(&rows);
    let n = dimension::<M>() - 2;
    let mut worst = 0.0_f64;
    for step in 0..steps {
        let mirror = start.mirrors[step % start.mirrors.len()].value();
        spheres = backend.download(&invert(backend, &mirror, &backend.upload(&spheres)));
        let balls: Vec<Ball> = (0..spheres.len())
            .map(|i| {
                // The images square to 1 like their originals, so the weight on n0 is 1/r.
                let row = element(&spheres, i);
                let weight = row[n + 1] - row[n];
                Ball {
                    centre: row[..n].iter().map(|c| c / weight).collect(),
                    radius: 1.0 / weight.abs(),
                }
            })
            .collect();
        for (i, a) in balls.iter().enumerate() {
            for b in &balls[..i] {
                let squares = a
                    .centre
                    .iter()
                    .zip(&b.centre)
                    .map(|(a, b)| (a - b) * (a - b));
                let distance = squares.sum::<f64>().sqrt();
                // Side by side, or one inside the other.
                let outside = (distance - (a.radius + b.radius)).abs();
                let inside = (distance - (a.radius - b.radius).abs()).abs();
                worst = worst.max(outside.min(inside) / a.radius.min(b.radius));
            }
        }
    }
    assert!(
        worst < 100.0 * T::AGREEMENT,
        "touching spheres came apart by {worst} of a radius"
    );
    worst
}

/// Checks that the 1,500 largest spheres of a packing do not overlap, and prints how many pairs
/// of them touch.
fn largest_spheres_do_not_overlap(packing: &Packing, outer: usize, tolerance: f64) {
    let count = 1500.min(packing.len());
    let mut order: Vec<usize> = (0..packing.len()).collect();
    order.sort_by(|a, b| packing.radii[*b].total_cmp(&packing.radii[*a]));
    let mut touching = 0;
    for (rank, i) in order[..count].iter().enumerate() {
        for j in &order[..rank] {
            let (a, b) = (packing.centre(*i), packing.centre(*j));
            let squares = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b));
            let distance = squares.sum::<f64>().sqrt();
            // The enclosing sphere holds the others; any two others lie side by side.
            let gap = if *i == outer || *j == outer {
                (packing.radii[*i] - packing.radii[*j]).abs() - distance
            } else {
                distance - packing.radii[*i] - packing.radii[*j]
            };
            assert!(gap > -tolerance, "spheres {i} and {j} overlap by {}", -gap);
            touching += usize::from(gap < tolerance);
        }
    }
    println!("    the largest {count} do not overlap, and {touching} pairs of them touch");
}

/// Builds the starting spheres of `M`, grows them, checks the result and prints a line.
fn explore<T: Scalar, M: Metric + Default, B: Backend<T>>(
    backend: &B,
    name: &str,
    smallest: f64,
    max_levels: usize,
) -> (Start, Growth) {
    let start = Start::new::<M>();
    let gap = touching_spheres_stay_touching::<T, M, B>(backend, &start, 8);
    let growth = grow::<T, M, B>(backend, &start, smallest, max_levels);
    let Growth {
        packing,
        levels,
        images,
        small,
        repeats,
        sandwiches,
        multiplying,
        total,
        worst,
    } = &growth;
    println!(
        "{name} ({}): {} spheres touching, {} mirrors",
        M::default(),
        start.spheres.len(),
        start.mirrors.len()
    );
    println!(
        "    {} spheres from {images} inversions in {sandwiches} batched sandwiches over \
         {levels} levels ({small} too small, {repeats} repeats)",
        packing.len()
    );
    println!(
        "    sandwiches {multiplying:.1?} of {total:.1?}; largest difference from the classical \
         formula {worst:.1e}; touching spheres stay within {gap:.1e} of a radius"
    );
    (start, growth)
}

// ---------------------------------------------------------------------------------------------
// The sandwich against the classical formula
// ---------------------------------------------------------------------------------------------

/// The classical inversion of the spheres `(x, y, z, r)`, one array each, in the sphere of
/// centre `o` and radius `k`, written to `out` in the same layout.
fn formula<T: Coefficient>(o: [T; 3], k: T, spheres: &[Vec<T>; 4], out: &mut [Vec<T>; 4]) {
    let len = spheres[0].len();
    let [x, y, z, r] = spheres.each_ref().map(|plane| &plane[..len]);
    let [out_x, out_y, out_z, out_r] = out.each_mut().map(|plane| &mut plane[..len]);
    let square = k * k;
    for i in 0..len {
        let (dx, dy, dz) = (x[i] - o[0], y[i] - o[1], z[i] - o[2]);
        let factor = square / (dx * dx + dy * dy + dz * dz - r[i] * r[i]);
        out_x[i] = o[0] + factor * dx;
        out_y[i] = o[1] + factor * dy;
        out_z[i] = o[2] + factor * dz;
        out_r[i] = (factor * r[i]).abs();
    }
}

/// The centres and radii of a batch of sphere vectors of `Cga3` that square to 1, written to
/// `out` as `(x, y, z, r)` arrays.
fn centres_and_radii<T: Coefficient>(spheres: &Batch<T, Cga3>, out: &mut [Vec<T>; 4]) {
    let len = spheres.len();
    let planes = spheres.planes();
    assert_eq!(planes.len(), 5 * len, "five coefficients per sphere");
    let (space, extra) = planes.split_at(3 * len);
    let (x, rest) = space.split_at(len);
    let (y, z) = rest.split_at(len);
    let (plus, minus) = extra.split_at(len);
    let [out_x, out_y, out_z, out_r] = out.each_mut().map(|plane| &mut plane[..len]);
    for i in 0..len {
        let inverse = T::one() / (minus[i] - plus[i]);
        out_x[i] = x[i] * inverse;
        out_y[i] = y[i] * inverse;
        out_z[i] = z[i] * inverse;
        out_r[i] = inverse.abs();
    }
}

/// Times one inversion of the first `len` spheres of the packing in every mirror, by the
/// classical formula and by the sandwich, and checks that the two agree and that inverting twice
/// changes nothing.
fn race<T: Scalar, B: Backend<T>>(backend: &B, start: &Start, packing: &Packing, len: usize) {
    let balls: Vec<Ball> = (0..len)
        .map(|i| Ball {
            centre: packing.centre(i).to_vec(),
            radius: packing.radii[i],
        })
        .collect();
    let narrow = |pick: &dyn Fn(&Ball) -> f64| balls.iter().map(|b| real::<T>(pick(b))).collect();
    let arrays: [Vec<T>; 4] = [
        narrow(&|b| b.centre[0]),
        narrow(&|b| b.centre[1]),
        narrow(&|b| b.centre[2]),
        narrow(&|b| b.radius),
    ];
    let rows: Vec<Vec<f64>> = balls.iter().map(sphere_row).collect();
    let vectors = batch::<T, Cga3>(&rows);
    let uploaded = backend.upload(&vectors);
    let mirrors: Vec<Multivector<T, Cga3>> = start.mirrors.iter().map(Mirror::value).collect();
    let classical: Vec<([T; 3], T)> = start
        .mirrors
        .iter()
        .map(|m| {
            let c = &m.ball.centre;
            ([real(c[0]), real(c[1]), real(c[2])], real(m.ball.radius))
        })
        .collect();

    // Both contenders write centres and radii into arrays that every run reuses. The sandwich
    // itself allocates its image, since the backends have no form that writes into a buffer.
    let empty = || -> Vec<[Vec<T>; 4]> {
        let arrays = || [(); 4].map(|()| vec![T::zero(); len]);
        mirrors.iter().map(|_| arrays()).collect()
    };
    let (mut by_formula, mut by_sandwich) = (empty(), empty());
    let mut best = [Duration::MAX; 3];
    let mut worst = 0.0_f64;
    // The first run also builds the plan, and on a GPU compiles the shader.
    for run in 0..=RUNS {
        let clock = Instant::now();
        for ((o, k), out) in classical.iter().zip(&mut by_formula) {
            formula(*o, *k, black_box(&arrays), out);
        }
        let formula_time = clock.elapsed();

        let clock = Instant::now();
        let images: Vec<_> = mirrors
            .iter()
            .map(|mirror| invert(backend, mirror, black_box(&uploaded)))
            .collect();
        backend.finish();
        let sandwich_time = clock.elapsed();
        drop(images);

        let clock = Instant::now();
        let images: Vec<_> = mirrors
            .iter()
            .map(|mirror| invert(backend, mirror, black_box(&uploaded)))
            .collect();
        for (image, out) in images.iter().zip(&mut by_sandwich) {
            centres_and_radii(&backend.download(image), out);
        }
        let read_time = clock.elapsed();

        if run == 0 {
            for (a, b) in by_formula
                .iter()
                .flatten()
                .zip(by_sandwich.iter().flatten())
            {
                let apart = a.iter().zip(b).map(|(a, b)| wide((*a - *b).abs()));
                worst = apart.fold(worst, f64::max);
            }
            continue;
        }
        for (best, time) in best
            .iter_mut()
            .zip([formula_time, sandwich_time, read_time])
        {
            *best = (*best).min(time);
        }
    }
    assert!(
        worst < T::AGREEMENT,
        "the sandwich and the classical formula differ by {worst}"
    );

    // Inverting twice in the same mirror is the identity, coefficient by coefficient.
    let once = invert(backend, &mirrors[0], &uploaded);
    let twice = backend.download(&invert(backend, &mirrors[0], &once));
    let change = (0..len)
        .map(|i| {
            let (after, before) = (element(&twice, i), element(&vectors, i));
            let largest = before.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
            let moved = after.iter().zip(&before).map(|(a, b)| (a - b).abs());
            moved.fold(0.0, f64::max) / largest
        })
        .fold(0.0, f64::max);
    assert!(
        change < T::AGREEMENT,
        "inverting twice changed a sphere's vector by {change} of its size"
    );

    let inversions = (len * mirrors.len()) as f64;
    let each = |time: Duration| 1e9 * time.as_secs_f64() / inversions;
    let [by_formula, by_sandwich, by_read] = best.map(each);
    println!(
        "  {len} spheres, each inverted in {} mirrors:",
        mirrors.len()
    );
    println!(
        "    classical formula on (x, y, z, r) arrays              {by_formula:>6.2} ns per sphere"
    );
    println!(
        "    sandwich, the image left as a vector                  {by_sandwich:>6.2} ns per sphere"
    );
    println!(
        "    sandwich, then centre and radius read back            {by_read:>6.2} ns per sphere"
    );
    let verdict = |ours: f64| {
        if ours < by_formula {
            format!("{:.2}x faster than", by_formula / ours)
        } else {
            format!("{:.2}x slower than", ours / by_formula)
        }
    };
    println!(
        "    the sandwich is {} the formula while its image stays a vector, and {} it once centre and radius are \
         read back",
        verdict(by_sandwich),
        verdict(by_read)
    );
    println!(
        "    both agree within {worst:.1e}; inverting twice changes a sphere's vector by at most \
         {change:.1e}"
    );
}

/// Inverts spheres that pass through the mirror's centre, where the classical formula divides by
/// zero: the images are planes, and inverting those gives the spheres back.
fn through_the_centre<T: Scalar, B: Backend<T>>(backend: &B) {
    let mirror = Ball {
        centre: vec![0.0; 3],
        radius: 1.0,
    };
    let spheres = [
        ([1.0, 0.0, 0.0], 1.0),
        ([0.0, -0.75, 0.0], 0.75),
        ([1.5, 2.0, 0.0], 2.5),
    ]
    .map(|(centre, radius)| Ball {
        centre: centre.to_vec(),
        radius,
    });
    let rows: Vec<Vec<f64>> = spheres.iter().map(sphere_row).collect();
    let mirror_row: Vec<T> = sphere_row(&mirror).into_iter().map(real).collect();
    let mirror_value = vector::<T, Cga3>(&mirror_row);
    let original = backend.upload(&batch::<T, Cga3>(&rows));
    let image = invert(backend, &mirror_value, &original);
    let back = backend.download(&invert(backend, &mirror_value, &image));
    let image = backend.download(&image);

    println!("\nSpheres through the mirror's centre, whose images are planes:");
    for (i, sphere) in spheres.iter().enumerate() {
        let mut centre = [0.0; 3];
        let radius = invert_classically(&mirror, &sphere.centre, sphere.radius, &mut centre);
        assert!(
            !radius.is_finite(),
            "the classical formula should divide by zero here"
        );
        let Shape::Plane { normal, offset } = read(&element(&image, i)) else {
            panic!("the image of sphere {i} should be a plane");
        };
        // The plane is orthogonal to the line of centres, 1/(2r) from the mirror's centre.
        let along: f64 = normal.iter().zip(&sphere.centre).map(|(a, b)| a * b).sum();
        let distance = offset * along.signum();
        assert!(
            (along.abs() - sphere.radius).abs() < T::AGREEMENT
                && (distance - 0.5 / sphere.radius).abs() < T::AGREEMENT,
            "the image of sphere {i} is not the plane expected"
        );
        let Shape::Sphere(returned) = read(&element(&back, i)) else {
            panic!("inverting the plane should give sphere {i} back");
        };
        let apart = returned.centre.iter().zip(&sphere.centre);
        let error = apart
            .map(|(a, b)| (a - b).abs())
            .fold((returned.radius - sphere.radius).abs(), f64::max);
        assert!(
            error < T::AGREEMENT,
            "sphere {i} came back {error} away from where it started"
        );
        println!(
            "    centre {:?} radius {}: formula gives radius {radius}; sandwich gives the plane \
             {distance:.4} from the centre, and inverting that returns the sphere within \
             {error:.1e}",
            sphere.centre, sphere.radius
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: Vec3) -> Vec3 {
    let length = dot(a, a).sqrt();
    a.map(|c| c / length)
}

/// A view from far away, with no perspective.
struct View {
    right: Vec3,
    up: Vec3,
    /// From the scene to the viewer.
    toward: Vec3,
    /// Spheres whose centre is on the positive side of this direction are left out.
    cut: Option<Vec3>,
    /// The depths, along `toward`, at which a surface is darkest and brightest.
    fade: [f64; 2],
}

impl View {
    /// Straight down on the plane.
    fn flat() -> Self {
        Self {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            toward: [0.0, 0.0, 1.0],
            cut: None,
            fade: [-2.0, -1.0],
        }
    }

    /// Onto the half of the packing below the plane through its middle that faces `axis`, from a
    /// little off the axis toward `lean`.
    fn cutaway(axis: Vec3, lean: Vec3, bound: f64) -> Self {
        let axis = unit(axis);
        let along = dot(lean, axis);
        let lean = unit([0, 1, 2].map(|k| lean[k] - along * axis[k]));
        let (sine, cosine) = 0.42_f64.sin_cos();
        let toward = [0, 1, 2].map(|k| cosine * axis[k] + sine * lean[k]);
        let up = [0, 1, 2].map(|k| cosine * lean[k] - sine * axis[k]);
        Self {
            right: cross(up, toward),
            up,
            toward,
            cut: Some(axis),
            fade: [-0.75 * bound, 0.3 * bound],
        }
    }
}

/// A colour for a sphere `ratio` times smaller than the enclosing one.
fn colour(ratio: f64) -> Vec3 {
    let t = ratio.log2();
    [0.02, 0.13, 0.30].map(|phase| 0.52 + 0.42 * (TAU * (0.105 * t + phase)).cos())
}

/// Draws every sphere but the enclosing one as a shaded ball, nearest in front.
fn render(packing: &Packing, outer: usize, view: &View, size: usize) -> Vec<Vec3> {
    const SUPER: usize = 2;
    const BACKGROUND: Vec3 = [0.012, 0.014, 0.022];
    let side = size * SUPER;
    let bound = packing.radii[outer];
    let scale = 0.485 * side as f64 / bound;
    let light = unit([-0.45, 0.55, 0.7]);
    let halfway = unit([light[0], light[1], light[2] + 1.0]);
    let mut depth = vec![f64::NEG_INFINITY; side * side];
    let mut canvas = vec![BACKGROUND; side * side];

    for i in (0..packing.len()).filter(|i| *i != outer) {
        let mut centre = [0.0; 3];
        for (to, from) in centre.iter_mut().zip(packing.centre(i)) {
            *to = *from;
        }
        if view.cut.is_some_and(|cut| dot(centre, cut) > 1e-6) {
            continue;
        }
        let radius = scale * packing.radii[i];
        let x = 0.5 * side as f64 + scale * dot(centre, view.right);
        let y = 0.5 * side as f64 - scale * dot(centre, view.up);
        let z = scale * dot(centre, view.toward);
        let base = colour(bound / packing.radii[i]);
        let clamp = |v: f64| v.clamp(0.0, side as f64) as usize;
        for line in clamp(y - radius)..clamp(y + radius + 1.0) {
            let dy = line as f64 + 0.5 - y;
            let chord = radius * radius - dy * dy;
            if chord < 0.0 {
                continue;
            }
            let reach = chord.sqrt();
            for column in clamp(x - reach)..clamp(x + reach + 1.0) {
                let dx = column as f64 + 0.5 - x;
                let height = chord - dx * dx;
                if height < 0.0 {
                    continue;
                }
                let dz = height.sqrt();
                let pixel = line * side + column;
                if z + dz <= depth[pixel] {
                    continue;
                }
                depth[pixel] = z + dz;
                let normal = [dx / radius, -dy / radius, dz / radius];
                let diffuse = dot(normal, light).max(0.0);
                let shine = dot(normal, halfway).max(0.0).powi(48);
                let [dark, bright] = view.fade;
                let near = (((z + dz) / scale - dark) / (bright - dark)).clamp(0.0, 1.0);
                let lit = (0.14 + 0.86 * diffuse) * (0.12 + 0.88 * near * near);
                canvas[pixel] = base.map(|c| c * lit + 0.35 * shine * near);
            }
        }
    }

    // Average each block of samples into its pixel.
    let weight = 1.0 / (SUPER * SUPER) as f64;
    let mut image = vec![[0.0; 3]; size * size];
    for (index, sample) in canvas.iter().enumerate() {
        let pixel = (index / side / SUPER) * size + index % side / SUPER;
        for (to, from) in image[pixel].iter_mut().zip(sample) {
            *to += weight * from;
        }
    }
    image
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
            let byte = |c: &f64| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
            bytes.extend_from_slice(&[byte(b), byte(g), byte(r)]);
        }
        bytes.resize(bytes.len() + stride - 3 * width, 0);
    }
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    fs::write(path, bytes)
}

/// Renders a packing and writes it to `path`.
fn draw(packing: &Packing, outer: usize, view: &View, size: usize, path: &str) {
    let clock = Instant::now();
    let image = render(packing, outer, view, size);
    write_bmp(Path::new(path), size, size, &image)
        .unwrap_or_else(|error| panic!("cannot write {path}: {error}"));
    println!("    {path}: drawn in {:.1?}", clock.elapsed());
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

struct Options {
    size: usize,
    pixels: f64,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            size: 900,
            pixels: 1.0,
            backend: "cpu".to_owned(),
            out: "target/inversion.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let number = || {
                text.parse::<f64>()
                    .ok()
                    .filter(|n| *n > 0.0 && n.is_finite())
                    .unwrap_or_else(|| panic!("{flag} needs a positive number, not {text}"))
            };
            match flag.as_str() {
                "--size" => options.size = number().ceil() as usize,
                "--pixels" => options.pixels = number(),
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// Grows and draws the packings on `backend`, then races the sandwich against the classical
/// formula on `single`, the same kind of backend on one thread.
fn run<T: Scalar, B: Backend<T>, S: Backend<T>>(
    backend: &B,
    single: &S,
    name: &str,
    options: &Options,
) {
    println!(
        "Sphere inversion as a sandwich of vectors, {} on {name}\n",
        type_name::<T>()
    );
    // The enclosing sphere fills 0.485 of the image's side; see `render`.
    let pixel = |start: &Start| start.spheres[start.outer()].radius / (0.485 * options.size as f64);
    let flat_path = Path::new(&options.out).with_extension("");
    let flat_path = format!("{}_2d.bmp", flat_path.display());

    let smallest = options.pixels * pixel(&Start::new::<Cga2>());
    let (start, growth) =
        explore::<T, Cga2, B>(backend, "Cga2, circles in the plane", smallest, usize::MAX);
    largest_spheres_do_not_overlap(&growth.packing, start.outer(), 10.0 * T::AGREEMENT);
    draw(
        &growth.packing,
        start.outer(),
        &View::flat(),
        options.size,
        &flat_path,
    );

    let smallest = options.pixels * pixel(&Start::new::<Cga3>());
    let (start, growth) =
        explore::<T, Cga3, B>(backend, "Cga3, spheres in space", smallest, usize::MAX);
    largest_spheres_do_not_overlap(&growth.packing, start.outer(), 10.0 * T::AGREEMENT);
    let corner = |i: usize| -> Vec3 {
        let c = &start.spheres[i].centre;
        [c[0], c[1], c[2]]
    };
    let view = View::cutaway(corner(3), corner(0), start.spheres[start.outer()].radius);
    draw(
        &growth.packing,
        start.outer(),
        &view,
        options.size,
        &options.out,
    );

    // In four dimensions the mirrors meet at arccos(1/3), which divides no half turn, so the
    // images overlap and keep coming: the same code runs, but it draws no packing.
    explore::<T, Cga4, B>(backend, "Cga4, spheres in four dimensions", 0.0, LEVELS_4D);

    println!(
        "\nThe sandwich on {name} against the classical formula on one CPU thread, {}, best of \
         {RUNS} runs:",
        type_name::<T>()
    );
    for len in [10_000, growth.packing.len()] {
        race(
            single,
            &start,
            &growth.packing,
            len.min(growth.packing.len()),
        );
    }
    through_the_centre(backend);
}

fn main() {
    let options = Options::parse();
    match options.backend.as_str() {
        "cpu" => run::<f64, _, _>(
            &CpuBackend::parallel(),
            &CpuBackend::single_threaded(),
            "CpuBackend",
            &options,
        ),
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let name = format!("SimdBackend ({})", backend.instruction_set());
            run::<f64, _, _>(&backend, &SimdBackend::single_threaded(), &name, &options);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            run::<f32, _, _>(&backend, &backend, &name, &options);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
