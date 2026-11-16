//! A crowd of tumbling tesseracts: thousands of four-dimensional rigid motions composed and
//! applied as batches of motors, checked and timed against matrices, and drawn as wireframes.
//!
//! A tesseract is the four-dimensional cube: 16 corners and 32 edges. Moving one rigidly through
//! 4D space takes a rotation and a translation, and a 4D rotation is richer than a 3D one: it can
//! turn in two planes that share only a point, such as e12 and e34, by two unrelated angles at
//! once, and then no axis stays fixed.
//!
//! Projective geometric algebra of 4D space (signature (4, 0, 1), here [`Pga4`]) holds any such
//! motion in one value, a motor: the 16 even blades of the algebra's 32.
//!
//! * The exponential of a bivector is a motion. `exp(-(a e12 + b e34) / 2)` is the double rotation
//!   by `a` in the e12 plane and `b` in the e34 plane, and `exp(d e5 / 2)` moves everything by
//!   the vector `d` (e5 is the null vector).
//! * The geometric product of two motors is one motion after the other.
//! * A point is a blade of grade 4 with five coefficients, and the sandwich `M p reverse(M)`
//!   moves it.
//!
//! Libraries that generate code for 3D geometry have no type for this, and the 3D algebra itself
//! has no double rotation. Here the algebra is a type parameter, and every tesseract has its own
//! motor in a [`Batch`], so one product advances the whole crowd by a frame and sixteen
//! sandwiches move its corners, on any [`Backend`]: the CPU, SIMD instructions, or a GPU.
//!
//! # What the timings say
//!
//! The hope was that motors would also be the faster way to compose rigid motions in 4D. They
//! are not. The example does everything a second way, with the 5 × 5 homogeneous matrices one
//! would write by hand (stored without their constant last row, one array per entry), checks
//! that both give the same corners, and prints both times. Provisional numbers from an AMD Ryzen
//! 9 5900X, one thread, 32,768 tesseracts:
//!
//! * composing two motions: about 26 ns as motors on `CpuBackend` and 17 ns on `SimdBackend`,
//!   against 8 ns as matrices;
//! * moving one corner: about 23 ns and 14 ns, against 2.5 ns.
//!
//! A motor has fewer numbers than a matrix (16 against 20), but its product has more terms: 192
//! multiply-adds against 80, and a sandwich has far more than a matrix's 16. The matrix code is
//! also plain Rust that the compiler vectorises for the oldest x86-64, so it has room left. If
//! corners per second on a CPU is what matters, use matrices. On an RTX 3090 the same motor code
//! took about 2.5 ns per composition and 0.7 ns per corner, which beats the matrices on one CPU
//! thread but says nothing about matrices on a GPU.
//!
//! What a motor does buy is that it does not bend the shape. Compose the same small step
//! 100,000 times in `f32` and the matrices have changed the length of their tesseracts' edges by
//! 2 parts in a thousand, because each product multiplies in the rounding of the last, and a
//! matrix has room for scale and shear. The motors' edges stay within 2 parts in a million, which
//! is the rounding of one sandwich. The motors drift as much, but in size, and a moved point's
//! weight grows with its coordinates, so dividing by the weight removes it. The last lines of
//! the output measure this. Matrices need re-orthonormalising now and then to match it.
//!
//! Run with `cargo run --release --example tesseracts`, which writes `target/tesseracts.bmp`.
//! Each tesseract is projected from 4D to 3D as seen from a point a little way off along its own
//! fourth axis, which gives the cube inside a cube, then from 3D to the image; edges are blue
//! where the fourth coordinate is low and orange where it is high. Options: `--count N` (the
//! tesseracts), `--frames N` (the steps taken before the picture), `--width N --height N`,
//! `--seed N`, `--out PATH`, and `--backend cpu|simd|gpu` (the last two need `--features simd`
//! and `--features gpu`). The matrices run on one thread, so compare times without
//! `--features rayon`. The GPU keeps batches under 20,000 elements on the CPU, so the default
//! count is above that.

use std::array;
use std::env;
use std::fs;
use std::io;
use std::mem;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, Coefficient, CpuBackend, Grades, Multivector, Pga4, Product,
};

/// The dimension of the space the tesseracts live in.
const DIM: usize = 4;
/// The corners of a tesseract: corner k has +1 on axis c where bit c of k is set, -1 elsewhere.
const CORNERS: usize = 1 << DIM;
/// The null basis vector e5, as a blade's bit.
const NULL: u32 = 1 << DIM;
/// The blade e1234, which is the point at the origin.
const ORIGIN: u32 = NULL - 1;
/// The largest difference allowed between a corner moved by motors and by matrices in the first
/// hundred frames, relative to the distance of the farthest corner from the origin. Both ways
/// round at every frame, so the allowance grows with the frames.
const TOLERANCE: f32 = 1e-4;
/// The matrices processed at a time: 20 planes of this many `f32` fit in a core's cache.
const BLOCK: usize = 1024;

type Value<T> = Multivector<T, Pga4>;
type Vec4 = [f64; DIM];
type Mat4 = [[f64; DIM]; DIM];
type Rgb = [f32; 3];

// ---------------------------------------------------------------------------------------------
// Motions and points in the algebra
// ---------------------------------------------------------------------------------------------

/// The blade whose basis vectors are the set bits of `bits`: bit k is e(k+1).
fn blade(bits: u32) -> BladeIndex {
    BladeIndex::new(bits)
}

fn value<T: Coefficient>(blades: impl IntoIterator<Item = (BladeIndex, T)>) -> Value<T> {
    Value::from_blades(Pga4::default(), blades).expect("every blade is in the algebra")
}

/// The blade that holds a point's coordinate on `axis`, and the sign it is stored with: a point
/// at x is `e1234 + x1 e2345 - x2 e1345 + x3 e1245 - x4 e1235`.
fn coordinate(axis: usize) -> (BladeIndex, f64) {
    let sign = if axis.is_multiple_of(2) { 1.0 } else { -1.0 };
    (blade((ORIGIN | NULL) ^ (1 << axis)), sign)
}

fn point(x: Vec4) -> Value<f64> {
    let coordinates = (0..DIM).map(|axis| {
        let (index, sign) = coordinate(axis);
        (index, sign * x[axis])
    });
    value(coordinates.chain([(blade(ORIGIN), 1.0)]))
}

/// The coordinates of a point: its coefficients divided by its weight on e1234.
fn position(point: &Value<f64>) -> Vec4 {
    let weight = point.get(blade(ORIGIN));
    array::from_fn(|axis| {
        let (index, sign) = coordinate(axis);
        sign * point.get(index) / weight
    })
}

/// The motor that moves everything by `d`: `exp(d e5 / 2)`.
fn translator(d: Vec4) -> Value<f64> {
    value((0..DIM).map(|axis| (blade(1 << axis | NULL), 0.5 * d[axis]))).exp()
}

/// The motor that turns axis `i` toward axis `j` by `angle` and leaves the other two alone.
fn rotor(i: usize, j: usize, angle: f64) -> Value<f64> {
    value([(blade(1 << i | 1 << j), -0.5 * angle)]).exp()
}

/// The motor that turns by `a` in the e12 plane and by `b` in the e34 plane at once. Its
/// bivector does not square to a number, so no `cos + sin` formula applies, and `exp` sums a
/// series.
fn double_rotor(a: f64, b: f64) -> Value<f64> {
    value([(blade(0b0011), -0.5 * a), (blade(0b1100), -0.5 * b)]).exp()
}

/// The largest difference between two points' coordinates.
fn distance(a: Vec4, b: Vec4) -> f64 {
    (0..DIM).fold(0.0, |m, axis| m.max((a[axis] - b[axis]).abs()))
}

/// Checks the conventions the rest relies on, one value at a time in `f64`.
fn check_conventions() {
    let x = [0.3, -1.2, 0.7, 2.0];
    let d = [1.5, 0.25, -4.0, 0.5];
    let moved = position(&translator(d).sandwich(&point(x)));
    assert!(
        distance(moved, array::from_fn(|axis| x[axis] + d[axis])) < 1e-12,
        "a translator should add its vector to a point, not give {moved:?}"
    );
    for (i, j) in [(0, 1), (2, 3), (0, 3), (1, 2)] {
        let mut from = [0.0; DIM];
        from[i] = 1.0;
        let mut to = [0.0; DIM];
        (to[i], to[j]) = (0.6, 0.8);
        let turned = position(&rotor(i, j, 0.8_f64.atan2(0.6)).sandwich(&point(from)));
        assert!(
            distance(turned, to) < 1e-12,
            "a rotor should turn axis {i} toward axis {j}, not give {turned:?}"
        );
    }
    // A double rotation is the product of its two plane rotations, in either order.
    let (a, b) = (0.9, -2.3);
    let both = double_rotor(a, b);
    for product in [
        &rotor(0, 1, a) * &rotor(2, 3, b),
        &rotor(2, 3, b) * &rotor(0, 1, a),
    ] {
        for bits in 0..2 * NULL {
            let difference = both.get(blade(bits)) - product.get(blade(bits));
            assert!(
                difference.abs() < 1e-12,
                "exp of a e12 + b e34 differs from the product of its two rotors by {difference}"
            );
        }
    }
    // It turns both planes and fixes only the origin.
    let turned = position(&both.sandwich(&point([1.0, 0.0, 1.0, 0.0])));
    assert!(
        distance(turned, [a.cos(), a.sin(), b.cos(), b.sin()]) < 1e-12,
        "a double rotation should turn e1 by a and e3 by b, not give {turned:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// The other way: matrices
// ---------------------------------------------------------------------------------------------

/// `out[i] = a[0][i] b[0][i] + ... + a[3][i] b[3][i] + add[i]`.
fn dot_into(a: [&[f32]; DIM], b: [&[f32]; DIM], add: Option<&[f32]>, out: &mut [f32]) {
    // Slices of one known length let the compiler drop the bounds checks and vectorise.
    let n = out.len();
    let [a0, a1, a2, a3] = a.map(|plane| &plane[..n]);
    let [b0, b1, b2, b3] = b.map(|plane| &plane[..n]);
    if let Some(add) = add {
        let add = &add[..n];
        for i in 0..n {
            out[i] = a0[i] * b0[i] + a1[i] * b1[i] + a2[i] * b2[i] + a3[i] * b3[i] + add[i];
        }
    } else {
        for i in 0..n {
            out[i] = a0[i] * b0[i] + a1[i] * b1[i] + a2[i] * b2[i] + a3[i] * b3[i];
        }
    }
}

/// Rigid motions as matrices: `x -> L x + t`, the 5 × 5 homogeneous matrix without its constant
/// last row. Like a [`Batch`], it stores one array per entry, entry (row, column) of every motion
/// in plane `5 row + column`, with t in column 4. This layout measured faster than an array of
/// 4 × 5 or of 5 × 5 matrices.
struct Matrices {
    len: usize,
    planes: Vec<f32>,
}

impl Matrices {
    fn zeros(len: usize) -> Self {
        Self {
            len,
            planes: vec![0.0; DIM * (DIM + 1) * len],
        }
    }

    fn set(&mut self, i: usize, linear: &Mat4, offset: Vec4) {
        for (row, (entries, shift)) in linear.iter().zip(offset).enumerate() {
            for (column, entry) in entries.iter().chain([&shift]).enumerate() {
                self.planes[((DIM + 1) * row + column) * self.len + i] = *entry as f32;
            }
        }
    }

    /// Entry (row, column) of the motions in `block`.
    fn plane(&self, row: usize, column: usize, block: &Range<usize>) -> &[f32] {
        let start = ((DIM + 1) * row + column) * self.len;
        &self.planes[start + block.start..start + block.end]
    }

    fn row(&self, row: usize, block: &Range<usize>) -> [&[f32]; DIM] {
        array::from_fn(|column| self.plane(row, column, block))
    }

    /// The motions in blocks small enough that a block's entries stay in the cache while every
    /// plane of the result is computed from them.
    fn blocks(&self) -> impl Iterator<Item = Range<usize>> {
        let len = self.len;
        (0..len)
            .step_by(BLOCK)
            .map(move |start| start..(start + BLOCK).min(len))
    }

    /// `out[i]` is `rhs[i]` followed by `self[i]`: 80 multiplications each.
    fn compose_into(&self, rhs: &Self, out: &mut Self) {
        for block in self.blocks() {
            for plane in 0..DIM * (DIM + 1) {
                let (row, column) = (plane / (DIM + 1), plane % (DIM + 1));
                let rhs_column = array::from_fn(|k| rhs.plane(k, column, &block));
                let add = (column == DIM).then(|| self.plane(row, DIM, &block));
                let out = &mut out.planes[plane * self.len..][block.clone()];
                dot_into(self.row(row, &block), rhs_column, add, out);
            }
        }
    }

    /// `out[k][axis][i]` is coordinate `axis` of `points[k][i]` moved by `self[i]`: 16
    /// multiplications each.
    fn apply_into(&self, points: &[[Vec<f32>; DIM]], out: &mut [[Vec<f32>; DIM]]) {
        for block in self.blocks() {
            for (points, out) in points.iter().zip(&mut *out) {
                let points = array::from_fn(|axis| &points[axis][block.clone()]);
                for (row, out) in out.iter_mut().enumerate() {
                    let offset = self.plane(row, DIM, &block);
                    let out = &mut out[block.clone()];
                    dot_into(self.row(row, &block), points, Some(offset), out);
                }
            }
        }
    }
}

/// The matrix that turns axis `i` toward axis `j` by `angle`.
fn plane_rotation(i: usize, j: usize, angle: f64) -> Mat4 {
    let mut out = identity();
    let (sin, cos) = angle.sin_cos();
    (out[i][i], out[i][j]) = (cos, -sin);
    (out[j][i], out[j][j]) = (sin, cos);
    out
}

fn identity() -> Mat4 {
    array::from_fn(|row| array::from_fn(|column| if row == column { 1.0 } else { 0.0 }))
}

fn multiply(a: &Mat4, b: &Mat4) -> Mat4 {
    array::from_fn(|row| array::from_fn(|column| (0..DIM).map(|k| a[row][k] * b[k][column]).sum()))
}

fn transpose(a: &Mat4) -> Mat4 {
    array::from_fn(|row| array::from_fn(|column| a[column][row]))
}

fn transform(a: &Mat4, x: Vec4) -> Vec4 {
    array::from_fn(|row| (0..DIM).map(|k| a[row][k] * x[k]).sum())
}

// ---------------------------------------------------------------------------------------------
// The crowd
// ---------------------------------------------------------------------------------------------

/// A small deterministic random number generator (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number from `low` to `high`.
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A random orientation, as a motor and as the same matrix.
    fn orientation(&mut self) -> (Value<f64>, Mat4) {
        let mut pair = (value([(BladeIndex::SCALAR, 1.0)]), identity());
        for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)] {
            let angle = self.between(-3.0, 3.0);
            pair = (
                &pair.0 * &rotor(i, j, angle),
                multiply(&pair.1, &plane_rotation(i, j, angle)),
            );
        }
        pair
    }
}

/// The view the picture is taken with: the eye at the origin, looking along the third axis.
struct Camera {
    /// The nearest and farthest a tesseract's home may be.
    depth: (f64, f64),
    /// The tangent of half the horizontal and of half the vertical field of view.
    extent: (f64, f64),
}

/// A batch of motors from values in `f64`.
fn motors(values: &[Value<f64>]) -> Batch<f32, Pga4> {
    let single: Vec<Value<f32>> = values
        .iter()
        .map(|motor| value(motor.iter().map(|(index, c)| (index, *c as f32))))
        .collect();
    Batch::from_values(Pga4::default(), &single)
}

/// Tesseracts, each with a pose and a step that the pose takes every frame, both as motors and
/// as matrices.
struct Crowd {
    len: usize,
    /// Half the edge length of each tesseract.
    sizes: Vec<f32>,
    pose: Batch<f32, Pga4>,
    step: Batch<f32, Pga4>,
    pose_matrices: Matrices,
    step_matrices: Matrices,
}

impl Crowd {
    /// `len` tesseracts spread through the volume `camera` sees.
    ///
    /// Each starts at a random orientation near its home, and its step is a double rotation, by
    /// two random angles in two random planes that meet at its home. A tesseract therefore
    /// tumbles and circles its home at once, and the step has a translation part.
    fn new(len: usize, camera: &Camera, random: &mut Random) -> Self {
        let (mut poses, mut steps) = (Vec::with_capacity(len), Vec::with_capacity(len));
        let (mut pose_matrices, mut step_matrices) = (Matrices::zeros(len), Matrices::zeros(len));
        let mut sizes = Vec::with_capacity(len);
        let (near, far) = camera.depth;
        for i in 0..len {
            // The number at depth z grows as z and the picture of each shrinks as 1 / z², so
            // every doubling of the depth covers the same share of the picture.
            let depth = random.between(near.powi(2), far.powi(2)).sqrt();
            let home = [
                random.between(-1.1, 1.1) * camera.extent.0 * depth,
                random.between(-1.1, 1.1) * camera.extent.1 * depth,
                depth,
                0.0,
            ];
            let start: Vec4 = array::from_fn(|axis| home[axis] + random.between(-0.6, 0.6));
            sizes.push(random.between(0.35, 0.6) as f32);

            let (orientation, orientation_matrix) = random.orientation();
            poses.push(&translator(start) * &orientation);
            pose_matrices.set(i, &orientation_matrix, start);

            // Turn the e12 and e34 planes to random ones, and move their meeting point home.
            let (planes, planes_matrix) = random.orientation();
            let (a, b) = (random.between(-0.05, 0.05), random.between(-0.05, 0.05));
            let frame = &translator(home) * &planes;
            steps.push(&(&frame * &double_rotor(a, b)) * &frame.reversed());
            let turn = multiply(&plane_rotation(0, 1, a), &plane_rotation(2, 3, b));
            let linear = multiply(&multiply(&planes_matrix, &turn), &transpose(&planes_matrix));
            let turned_home = transform(&linear, home);
            let offset = array::from_fn(|axis| home[axis] - turned_home[axis]);
            step_matrices.set(i, &linear, offset);
        }
        Self {
            len,
            sizes,
            pose: motors(&poses),
            step: motors(&steps),
            pose_matrices,
            step_matrices,
        }
    }

    /// Coordinate `axis` of corner `corner` of every tesseract, before its pose moves it.
    fn corner(&self, corner: usize, axis: usize) -> Vec<f32> {
        let sign = if corner & (1 << axis) == 0 { -1.0 } else { 1.0 };
        self.sizes.iter().map(|size| sign * size).collect()
    }

    /// Corner `corner` of every tesseract as a batch of points.
    fn corner_points(&self, corner: usize) -> Batch<f32, Pga4> {
        // The blades of a batch are those of any value that stores the same ones: a point.
        let template = point([1.0; DIM]);
        let mut planes = Vec::with_capacity((DIM + 1) * self.len);
        // Planes go in blade order: e1234, then the coordinates from the last axis to the first.
        planes.resize(self.len, 1.0);
        for axis in (0..DIM).rev() {
            let sign = coordinate(axis).1 as f32;
            planes.extend(self.corner(corner, axis).iter().map(|c| sign * c));
        }
        Batch::from_planes(Pga4::default(), *template.blades(), self.len, planes)
            .expect("one plane per blade of a point")
    }
}

/// The coordinates of a batch of points, and how far their weights are from 1 at most.
fn positions(points: &Batch<f32, Pga4>) -> ([Vec<f32>; DIM], f32) {
    let weights = points
        .plane(blade(ORIGIN))
        .expect("a moved point keeps its weight");
    let coordinates = array::from_fn(|axis| {
        let (index, sign) = coordinate(axis);
        let plane = points
            .plane(index)
            .expect("a moved point keeps its coordinates");
        let scaled = plane.iter().zip(weights);
        scaled.map(|(c, w)| sign as f32 * c / w).collect()
    });
    let drift = weights.iter().fold(0.0_f32, |m, w| m.max((w - 1.0).abs()));
    (coordinates, drift)
}

// ---------------------------------------------------------------------------------------------
// Moving the crowd, both ways
// ---------------------------------------------------------------------------------------------

/// The shortest time each part of a frame took.
struct Times {
    compose: Duration,
    apply: Duration,
}

impl Times {
    fn new() -> Self {
        Self {
            compose: Duration::MAX,
            apply: Duration::MAX,
        }
    }
}

/// The corners of a crowd after some frames, `corners[corner][axis][tesseract]`, from the
/// motors, and what the two ways cost.
struct Moved {
    corners: Vec<[Vec<f32>; DIM]>,
    motors: Times,
    matrices: Times,
    /// The largest difference between the two ways, relative to the farthest corner.
    difference: f32,
}

/// Advances `crowd` by `frames` steps and moves its corners after each `every` steps (and after
/// the last), with motors on `backend` and with matrices, and checks that the two agree.
fn animate<B: Backend<f32>>(backend: &B, crowd: &Crowd, frames: usize, every: usize) -> Moved {
    let len = crowd.len;
    let local: Vec<[Vec<f32>; DIM]> = (0..CORNERS)
        .map(|corner| array::from_fn(|axis| crowd.corner(corner, axis)))
        .collect();

    // Motors: the steps and the corners go to the backend once, and the poses stay there.
    let step = backend.upload(&crowd.step);
    let points: Vec<B::Buffer<Pga4>> = (0..CORNERS)
        .map(|corner| backend.upload(&crowd.corner_points(corner)))
        .collect();
    let mut pose = backend.upload(&crowd.pose);
    let mut next = backend.upload(&crowd.pose);

    // Matrices: every array is allocated once.
    let mut pose_matrices = Matrices::zeros(len);
    pose_matrices
        .planes
        .copy_from_slice(&crowd.pose_matrices.planes);
    let mut next_matrices = Matrices::zeros(len);
    let mut by_matrices: Vec<[Vec<f32>; DIM]> = vec![array::from_fn(|_| vec![0.0; len]); CORNERS];

    let mut moved = Moved {
        corners: Vec::new(),
        motors: Times::new(),
        matrices: Times::new(),
        difference: 0.0,
    };
    for frame in 1..=frames {
        let start = Instant::now();
        backend.product_into(Product::Geometric, &step, &pose, &mut next);
        backend.finish();
        moved.motors.compose = moved.motors.compose.min(start.elapsed());
        mem::swap(&mut pose, &mut next);

        let start = Instant::now();
        crowd
            .step_matrices
            .compose_into(&pose_matrices, &mut next_matrices);
        moved.matrices.compose = moved.matrices.compose.min(start.elapsed());
        mem::swap(&mut pose_matrices, &mut next_matrices);

        if !frame.is_multiple_of(every) && frame != frames {
            continue;
        }
        // A point has grade 4 and so does a moved point; nothing else is computed.
        let start = Instant::now();
        let queued: Vec<B::Buffer<Pga4>> = points
            .iter()
            .map(|corner| backend.sandwich_kept(&pose, corner, Grades::only(4)))
            .collect();
        backend.finish();
        moved.motors.apply = moved.motors.apply.min(start.elapsed());

        let start = Instant::now();
        pose_matrices.apply_into(&local, &mut by_matrices);
        moved.matrices.apply = moved.matrices.apply.min(start.elapsed());

        moved.corners.clear();
        for buffer in &queued {
            moved.corners.push(positions(&backend.download(buffer)).0);
        }
        let all = by_matrices.iter().flatten().flatten();
        let scale = all.fold(0.0_f32, |m, c| m.max(c.abs()));
        let both = moved.corners.iter().zip(&by_matrices);
        let pairs = both.flat_map(|(a, b)| a.iter().flatten().zip(b.iter().flatten()));
        let difference = pairs.fold(0.0_f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(
            difference < TOLERANCE * frame.max(100) as f32 / 100.0,
            "after {frame} frames the motors and the matrices differ by {difference} of the scene"
        );
        moved.difference = moved.difference.max(difference);
    }
    moved
}

/// The 32 edges of a tesseract: the pairs of corners that differ on one axis.
fn edges() -> impl Iterator<Item = (usize, usize)> {
    (0..CORNERS).flat_map(|a| {
        let up = (0..DIM).filter(move |axis| a & (1 << axis) == 0);
        up.map(move |axis| (a, a | 1 << axis))
    })
}

/// How far the edges of the tesseracts are from their true length at most, as a fraction of it.
fn edge_error(crowd: &Crowd, corners: &[[Vec<f32>; DIM]]) -> f64 {
    let mut worst = 0.0_f64;
    for (i, size) in crowd.sizes.iter().enumerate() {
        for (a, b) in edges() {
            let square: f64 = (0..DIM)
                .map(|axis| f64::from(corners[a][axis][i] - corners[b][axis][i]).powi(2))
                .sum();
            worst = worst.max((square.sqrt() / (2.0 * f64::from(*size)) - 1.0).abs());
        }
    }
    worst
}

/// Composes the same steps many times over and measures what is left of the tesseracts' shape.
///
/// Every product rounds, and the next product builds on the rounded result. A matrix has 20
/// numbers for the 10 degrees of freedom of a rigid motion, so the error may scale or shear; a
/// motor's error in size scales a point's weight with its coordinates, and cancels.
fn drift<B: Backend<f32>>(backend: &B, random: &mut Random) {
    let camera = Camera {
        depth: (2.0, 4.0),
        extent: (0.5, 0.5),
    };
    let crowd = Crowd::new(16, &camera, random);
    println!(
        "\nThe same step composed n times in f32, {} tesseracts: the worst edge length error",
        crowd.len
    );
    println!("        n     motors   matrices   (a moved point's weight is off by)");
    let step = backend.upload(&crowd.step);
    let mut pose = backend.upload(&crowd.pose);
    let mut pose_matrices = Matrices::zeros(crowd.len);
    pose_matrices
        .planes
        .copy_from_slice(&crowd.pose_matrices.planes);
    let mut next_matrices = Matrices::zeros(crowd.len);
    let mut done = 0;
    let (mut by_motors, mut by_matrices) = (0.0, 0.0);
    for target in [1, 1_000, 10_000, 100_000] {
        while done < target {
            pose = backend.product(Product::Geometric, &step, &pose);
            crowd
                .step_matrices
                .compose_into(&pose_matrices, &mut next_matrices);
            mem::swap(&mut pose_matrices, &mut next_matrices);
            done += 1;
        }
        let mut weight_drift = 0.0_f32;
        let (mut motor_corners, mut matrix_corners) = (Vec::new(), Vec::new());
        for corner in 0..CORNERS {
            let points = backend.upload(&crowd.corner_points(corner));
            let moved = backend.sandwich_kept(&pose, &points, Grades::only(4));
            let (moved, drift) = positions(&backend.download(&moved));
            weight_drift = weight_drift.max(drift);
            motor_corners.push(moved);
            let local = [array::from_fn(|axis| crowd.corner(corner, axis))];
            let mut out = [array::from_fn(|_| vec![0.0; crowd.len])];
            pose_matrices.apply_into(&local, &mut out);
            matrix_corners.extend(out);
        }
        by_motors = edge_error(&crowd, &motor_corners);
        by_matrices = edge_error(&crowd, &matrix_corners);
        println!("{target:>9}   {by_motors:>8.1e}   {by_matrices:>8.1e}   {weight_drift:.1e}");
    }
    assert!(
        by_motors < 1e-5,
        "motors should keep a tesseract's edges, not stretch them by {by_motors}"
    );
    assert!(
        by_matrices > 20.0 * by_motors,
        "matrices were expected to drift: {by_matrices} against the motors' {by_motors}"
    );
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

/// An image that light is added to.
struct Canvas {
    width: usize,
    height: usize,
    light: Vec<Rgb>,
}

impl Canvas {
    fn add(&mut self, x: f32, y: f32, color: Rgb) {
        // The light is shared among the four pixels around (x, y).
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        for (dx, dy, weight) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let (column, line) = (left as i64 + dx, top as i64 + dy);
            if column < 0 || line < 0 || column >= self.width as i64 || line >= self.height as i64 {
                continue;
            }
            let pixel = &mut self.light[line as usize * self.width + column as usize];
            for (channel, c) in pixel.iter_mut().zip(color) {
                *channel += weight * c;
            }
        }
    }

    /// A line whose colour runs from `colors[0]` to `colors[1]`, `thickness` pixels wide.
    fn line(&mut self, from: [f32; 2], to: [f32; 2], colors: [Rgb; 2], thickness: f32) {
        let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
        let length = dx.hypot(dy);
        let reach = (self.width + self.height) as f32;
        if !length.is_finite() || length > 4.0 * reach {
            return;
        }
        let steps = length.ceil().max(1.0);
        // Strands side by side across the line share its light.
        let strands = thickness.ceil().max(1.0);
        let across = if length > 0.0 {
            [-dy / length, dx / length]
        } else {
            [0.0; 2]
        };
        let share = thickness / strands * length.max(1.0) / steps;
        for strand in 0..strands as usize {
            let offset = ((strand as f32 + 0.5) / strands - 0.5) * thickness;
            for step in 0..=steps as usize {
                let t = step as f32 / steps;
                let [a, b] = colors;
                self.add(
                    from[0] + t * dx + offset * across[0],
                    from[1] + t * dy + offset * across[1],
                    array::from_fn(|c| share * (a[c] + t * (b[c] - a[c]))),
                );
            }
        }
    }
}

/// Draws the tesseracts whose corners are `corners[corner][axis][tesseract]`.
///
/// 4D to 3D: a corner at offset r from its tesseract's centre is seen from a point 5 half-edges
/// along the fourth axis from that centre, so its first three coordinates scale by
/// `5 s / (5 s - r4)`: what is near in the fourth direction looks large. 3D to 2D: the usual
/// division by depth.
fn draw(crowd: &Crowd, corners: &[[Vec<f32>; DIM]], camera: &Camera, canvas: &mut Canvas) {
    const LOW: Rgb = [0.03, 0.4, 1.0];
    const MIDDLE: Rgb = [0.7, 0.12, 0.6];
    const HIGH: Rgb = [1.0, 0.5, 0.03];
    let focal = 0.5 * canvas.width as f32 / camera.extent.0 as f32;
    let near = camera.depth.0 as f32;
    for (i, size) in crowd.sizes.iter().enumerate() {
        let corner = |k: usize| -> [f32; DIM] { array::from_fn(|axis| corners[k][axis][i]) };
        let centre: [f32; DIM] = array::from_fn(|axis| {
            (0..CORNERS).map(|k| corner(k)[axis]).sum::<f32>() / CORNERS as f32
        });
        let eye = 5.0 * size;
        let mut screen = [[0.0; 2]; CORNERS];
        let mut colors = [[0.0; 3]; CORNERS];
        let mut nearest = f32::INFINITY;
        for k in 0..CORNERS {
            let at = corner(k);
            let fourth = at[3] - centre[3];
            let scale = eye / (eye - fourth);
            let seen: [f32; 3] =
                array::from_fn(|axis| centre[axis] + scale * (at[axis] - centre[axis]));
            nearest = nearest.min(seen[2]);
            screen[k] = [
                0.5 * canvas.width as f32 + focal * seen[0] / seen[2],
                0.5 * canvas.height as f32 - focal * seen[1] / seen[2],
            ];
            // A corner can be two half-edges from the centre along an axis, and is typically one.
            let high = (0.7 * fourth / size).clamp(-1.0, 1.0);
            let end = if high < 0.0 { LOW } else { HIGH };
            colors[k] = array::from_fn(|c| MIDDLE[c] + high.abs() * (end[c] - MIDDLE[c]));
        }
        if nearest < 0.25 * near {
            continue;
        }
        // Far tesseracts fade, and near ones get thicker lines.
        let depth = centre[2];
        let fade = (1.2 * near / depth).powf(2.5).min(1.0);
        let thickness = (0.03 * focal / depth).clamp(0.7, 3.0);
        for (a, b) in edges() {
            let tint = |k: usize| colors[k].map(|c| fade * c);
            canvas.line(screen[a], screen[b], [tint(a), tint(b)], thickness);
        }
    }
}

/// Writes a 24-bit BMP, which every image viewer and browser opens.
fn write_bmp(path: &Path, width: usize, height: usize, image: &[Rgb]) -> io::Result<()> {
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
    count: usize,
    frames: usize,
    width: usize,
    height: usize,
    seed: u64,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            count: 1 << 15,
            frames: 60,
            width: 1280,
            height: 720,
            seed: 1,
            backend: "cpu".to_owned(),
            out: "target/tesseracts.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let number = || {
                text.parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .unwrap_or_else(|| panic!("{flag} needs a positive number, not {text}"))
            };
            match flag.as_str() {
                "--count" => options.count = number(),
                "--frames" => options.frames = number(),
                "--width" => options.width = number(),
                "--height" => options.height = number(),
                "--seed" => options.seed = number() as u64,
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// A time per item in nanoseconds.
fn each(time: Duration, items: usize) -> String {
    format!("{:.1} ns", time.as_secs_f64() * 1e9 / items as f64)
}

fn run<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    let mut random = Random(options.seed);
    let Options { count, frames, .. } = *options;
    let camera = Camera {
        depth: (10.0, 600.0),
        extent: (0.42, 0.42 * options.height as f64 / options.width as f64),
    };

    let start = Instant::now();
    let crowd = Crowd::new(count, &camera, &mut random);
    println!(
        "{count} tesseracts, each with a pose and a step of {} coefficients, built in {:.2?}",
        crowd.step.planes().len() / count,
        start.elapsed()
    );

    // The picture needs the corners once; moving them every tenth frame is enough to time it.
    let start = Instant::now();
    let moved = animate(backend, &crowd, frames, 10);
    println!(
        "{frames} frames in {:.2?}, both ways; the corners agree to {:.1e} of the scene's size",
        start.elapsed(),
        moved.difference
    );
    println!("\nbest frame, per item      4 × 5 matrices on one thread    motors on {name}");
    println!(
        "compose two motions       {:<32}{}",
        each(moved.matrices.compose, count),
        each(moved.motors.compose, count)
    );
    println!(
        "move one corner           {:<32}{}",
        each(moved.matrices.apply, CORNERS * count),
        each(moved.motors.apply, CORNERS * count)
    );

    drift(backend, &mut random);

    let mut canvas = Canvas {
        width: options.width,
        height: options.height,
        light: vec![[0.0; 3]; options.width * options.height],
    };
    let start = Instant::now();
    draw(&crowd, &moved.corners, &camera, &mut canvas);
    // Light adds up without limit where lines cross; this keeps it below 1.
    let image: Vec<Rgb> = canvas
        .light
        .iter()
        .map(|pixel| pixel.map(|c| 1.0 - (-c).exp()))
        .collect();
    write_bmp(
        Path::new(&options.out),
        options.width,
        options.height,
        &image,
    )
    .unwrap_or_else(|error| panic!("cannot write {}: {error}", options.out));
    println!(
        "\n{}: {} edges drawn in {:.2?}",
        options.out,
        2 * CORNERS * count,
        start.elapsed()
    );
}

fn main() {
    let options = Options::parse();
    println!("PGA 4D, signature (4, 0, 1): 5 dimensions, 32 basis blades, 16 of them in a motor");
    check_conventions();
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
