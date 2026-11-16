//! Shear, stretch and perspective are rotations, in eight dimensions.
//!
//! A rotor, the exponential of a bivector, is how geometric algebra turns things. In the usual
//! algebras of 3D space rotors give only rigid motions: no stretching, no shearing, no camera
//! perspective. Those need a 4 × 4 matrix, and then surface normals need a second matrix, its
//! inverse transpose, and lines a third.
//!
//! The "mother algebra" of 3D space has signature (4, 4): four basis vectors that square to +1
//! and four that square to -1. Pair them up into eight vectors that square to zero,
//!
//! ```text
//! wi = (ei + e(4+i)) / 2        wi* = (ei - e(4+i)) / 2        wi · wj* = 1/2 if i = j, else 0
//! ```
//!
//! and write a point with homogeneous coordinates (x, y, z, 1) on the wi and a plane
//! ax + by + cz + d = 0 on the wi*. A point lies on a plane when their inner product is zero.
//! Then:
//!
//! * Every 4 × 4 matrix `exp(G)` is the rotor `R = exp(sum of G[i][j] wi ^ wj*)`, and it moves a
//!   point by the sandwich `R x reverse(R)`. Shear, stretch and perspective are rotors like any
//!   rotation, so "a third of the way there" is `exp(G / 3)` and composing is multiplying.
//! * The same sandwich moves a plane, and it does so by the inverse transpose without being
//!   asked, because a sandwich keeps inner products: points stay on their planes. The shading
//!   in the image uses normals moved this way.
//! * The same sandwich moves the line `x ^ y` through two points, and any other outer product.
//! * A rotor stores only the blades its motion needs: a shear is 5 numbers of the 256.
//!
//! The image is a grid: each row is one bivector, each column a larger share of it. A checkered
//! cube with a ball on top is sheared, stretched, tapered as a camera does, and then all three
//! and a turn at once.
//!
//! This is about uniformity, not speed. A rotor applied to a batch of vectors is an 8 × 8 matrix
//! doing the work of a 4 × 4 one, and composing two general rotors multiplies dozens of
//! coefficients by dozens. The run prints both against plain matrices, and the matrices win.
//!
//! Run with `cargo run --release --example mother`, which writes `target/mother.bmp`. Options:
//! `--size N` (the width of one panel), `--out PATH`, and `--backend cpu|simd|gpu` (the last two
//! need `--features simd` and `--features gpu`).
//!
//! The construction is from Doran, Hestenes, Sommen and Van Acker, "Lie groups as spin groups"
//! (1993), and Goldman and Mann, "R(4, 4) as a computational framework for 3-dimensional
//! computer graphics" (2015).

use std::array;
use std::env;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::hint::black_box;
use std::io;
use std::path::Path;
use std::time::Instant;

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{Backend, Batch, BladeIndex, CpuBackend, Grades, Multivector, Signature};

/// The mother algebra of 3D space: e1 to e4 square to +1, e5 to e8 to -1.
type Mother = Signature<4, 4, 0>;
type Value<T> = Multivector<T, Mother>;
type Matrix = [[f64; 4]; 4];
type Vec3 = [f32; 3];

// ---------------------------------------------------------------------------------------------
// Points, planes and rotors
// ---------------------------------------------------------------------------------------------

/// The basis vector e(k+1).
fn basis(k: usize) -> BladeIndex {
    BladeIndex::new(1 << k)
}

/// The null vector wi (`dual` false) or wi* (`dual` true), i from 0 to 3.
fn null(i: usize, dual: bool) -> Value<f64> {
    let sign = if dual { -0.5 } else { 0.5 };
    Value::from_blades(Mother::default(), [(basis(i), 0.5), (basis(4 + i), sign)])
        .expect("e1 to e8 are in the algebra")
}

/// The point with the given homogeneous coordinates, on the wi.
fn point(x: [f64; 4]) -> Value<f64> {
    (0..4).fold(Value::zero(Mother::default()), |sum, i| {
        sum + null(i, false) * x[i]
    })
}

/// The plane with the given coefficients, on the wi*.
fn plane(p: [f64; 4]) -> Value<f64> {
    (0..4).fold(Value::zero(Mother::default()), |sum, i| {
        sum + null(i, true) * p[i]
    })
}

/// The coordinates of a point or a plane: both hold coordinate i as twice their e(i+1) part.
fn coordinates(v: &Value<f64>) -> [f64; 4] {
    array::from_fn(|i| 2.0 * v.get(basis(i)))
}

/// The bivector of the matrix `g`: the sum of `g[i][j] wi ^ wj*`.
fn bivector(g: &Matrix) -> Value<f64> {
    let mut sum = Value::zero(Mother::default());
    for (i, row) in g.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            if *entry != 0.0 {
                sum += (null(i, false) ^ null(j, true)) * *entry;
            }
        }
    }
    sum
}

/// The rotor that does what the matrix `exp(g)` does.
fn rotor(g: &Matrix) -> Value<f64> {
    let mut rotor = bivector(g).exp();
    rotor.simplify_epsilon(1e-14);
    rotor
}

/// The same value in single precision.
fn single(value: &Value<f64>) -> Value<f32> {
    Value::from_blades(
        Mother::default(),
        value.iter().map(|(blade, c)| (blade, *c as f32)),
    )
    .expect("the blades of a value are distinct and in its algebra")
}

// ---------------------------------------------------------------------------------------------
// Plain matrices, to check against and to race
// ---------------------------------------------------------------------------------------------

const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    array::from_fn(|i| array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

fn scaled(a: &Matrix, s: f64) -> Matrix {
    a.map(|row| row.map(|entry| entry * s))
}

fn transposed(a: &Matrix) -> Matrix {
    array::from_fn(|i| array::from_fn(|j| a[j][i]))
}

fn apply(a: &Matrix, x: [f64; 4]) -> [f64; 4] {
    array::from_fn(|i| (0..4).map(|k| a[i][k] * x[k]).sum())
}

/// The matrix exponential: a Taylor series of `a / 1024`, squared ten times.
fn exponential(a: &Matrix) -> Matrix {
    let small = scaled(a, 1.0 / 1024.0);
    let (mut sum, mut term) = (IDENTITY, IDENTITY);
    for n in 1..=12 {
        term = scaled(&multiply(&term, &small), 1.0 / f64::from(n));
        sum = array::from_fn(|i| array::from_fn(|j| sum[i][j] + term[i][j]));
    }
    (0..10).fold(sum, |power, _| multiply(&power, &power))
}

/// The largest difference between two sets of coordinates.
fn distance(a: [f64; 4], b: [f64; 4]) -> f64 {
    (0..4).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------------------------
// The four motions
// ---------------------------------------------------------------------------------------------

/// A named 4 × 4 matrix `g`; the motion is `exp(t g)` for t from 0 to 1.
struct Motion {
    name: &'static str,
    generator: Matrix,
}

fn motions() -> [Motion; 4] {
    let mut shear = [[0.0; 4]; 4];
    shear[0][2] = 0.9; // x grows with z
    let grow = 2.0_f64.ln();
    let mut stretch = [[0.0; 4]; 4];
    (stretch[0][0], stretch[1][1], stretch[2][2]) = (-0.5 * grow, -0.5 * grow, 0.6 * grow);
    let mut taper = [[0.0; 4]; 4];
    taper[3][2] = 0.45; // the fourth coordinate grows with z, as in a camera
    let mut all = [[0.0; 4]; 4];
    for g in [&shear, &stretch, &taper] {
        all = array::from_fn(|i| array::from_fn(|j| all[i][j] + 0.8 * g[i][j]));
    }
    (all[0][1], all[1][0]) = (-1.2, 1.2); // a turn about the z axis
    [
        Motion {
            name: "shear",
            generator: shear,
        },
        Motion {
            name: "stretch",
            generator: stretch,
        },
        Motion {
            name: "perspective",
            generator: taper,
        },
        Motion {
            name: "all, and a turn",
            generator: all,
        },
    ]
}

/// Checks, in double precision, everything the doc comment claims about one motion, and returns
/// the largest difference from the matrix route.
fn check(g: &Matrix) -> f64 {
    let (r, m) = (rotor(g), exponential(g));
    let inverse_transpose = transposed(&exponential(&scaled(g, -1.0)));
    let unit = (&r * r.reversed()).scalar();
    assert!(
        (unit - 1.0).abs() < 1e-10,
        "the rotor times its reverse is {unit}"
    );

    let xs = [[0.3, -1.2, 0.7, 1.0], [1.5, 0.4, -0.6, 1.0]];
    let n = [0.5, -0.3, 0.8];
    let mut worst: f64 = 0.0;
    for x in xs {
        // A plane through x: its last coefficient is minus n · x.
        let p = [n[0], n[1], n[2], -(n[0] * x[0] + n[1] * x[1] + n[2] * x[2])];
        let (moved_point, moved_plane) = (r.sandwich(&point(x)), r.sandwich(&plane(p)));
        worst = worst.max(distance(coordinates(&moved_point), apply(&m, x)));
        worst = worst.max(distance(
            coordinates(&moved_plane),
            apply(&inverse_transpose, p),
        ));
        let incidence = (&moved_point | &moved_plane).scalar();
        assert!(
            incidence.abs() < 1e-10,
            "a moved point is {incidence} off its moved plane"
        );
    }
    assert!(worst < 1e-9, "the rotor and the matrix differ by {worst}");

    // The line through two points moves with the same sandwich.
    let (a, b) = (point(xs[0]), point(xs[1]));
    let mut difference = r.sandwich(&(&a ^ &b)) - (r.sandwich(&a) ^ r.sandwich(&b));
    difference.simplify_epsilon(1e-9);
    assert!(
        difference.is_zero(),
        "the moved line is not the line through the moved points"
    );
    worst
}

/// Composing rotors is composing matrices: checked, and timed for the printed comparison.
/// Returns the nanoseconds per product of two rotors and of two matrices.
fn compose(first: &Matrix, second: &Matrix) -> (f64, f64) {
    let (r1, r2) = (rotor(first), rotor(second));
    let (m1, m2) = (exponential(first), exponential(second));
    let (both, expected) = (&r2 * &r1, multiply(&m2, &m1));
    let x = [0.3, -1.2, 0.7, 1.0];
    let error = distance(coordinates(&both.sandwich(&point(x))), apply(&expected, x));
    assert!(
        error < 1e-9,
        "composed rotors differ from matrices by {error}"
    );

    const ROUNDS: u32 = 2000;
    let start = Instant::now();
    let mut blades = 0;
    for _ in 0..ROUNDS {
        blades += (black_box(&r2) * black_box(&r1)).iter().count();
    }
    let rotors = start.elapsed().as_secs_f64() * 1e9 / f64::from(ROUNDS);
    let start = Instant::now();
    let mut sum = 0.0;
    for _ in 0..ROUNDS * 100 {
        // `black_box` keeps the compiler from working the product out ahead of time.
        sum += black_box(multiply(black_box(&m2), black_box(&m1)))[3][3];
    }
    let matrices = start.elapsed().as_secs_f64() * 1e9 / f64::from(ROUNDS * 100);
    assert!(blades > 0 && sum.is_finite(), "the timed products ran");
    (rotors, matrices)
}

// ---------------------------------------------------------------------------------------------
// The surface: samples of a checkered cube with a ball on top
// ---------------------------------------------------------------------------------------------

/// Surface samples: where each is, the plane touching the surface there, and its colour.
#[derive(Default)]
struct Surface {
    points: Vec<[f32; 4]>,
    planes: Vec<[f32; 4]>,
    colors: Vec<Vec3>,
}

impl Surface {
    fn push(&mut self, at: Vec3, normal: Vec3, color: Vec3) {
        let offset = -(normal[0] * at[0] + normal[1] * at[1] + normal[2] * at[2]);
        self.points.push([at[0], at[1], at[2], 1.0]);
        self.planes.push([normal[0], normal[1], normal[2], offset]);
        self.colors.push(color);
    }

    /// A cube from -1 to 1 with checkered faces, and a ball of radius 0.55 resting on it.
    fn new(density: usize) -> Self {
        let mut surface = Self::default();
        let step = 2.0 / density as f32;
        for axis in 0..3 {
            for side in [-1.0_f32, 1.0] {
                for i in 0..density {
                    for j in 0..density {
                        let (u, v) = ((i as f32 + 0.5) * step - 1.0, (j as f32 + 0.5) * step - 1.0);
                        let (mut at, mut normal) = ([0.0; 3], [0.0; 3]);
                        (at[axis], at[(axis + 1) % 3], at[(axis + 2) % 3]) = (side, u, v);
                        normal[axis] = side;
                        let dark = ((2.0 * (u + 1.0)) as i32 + (2.0 * (v + 1.0)) as i32) % 2 == 0;
                        let mut color = [0.92, 0.9, 0.84];
                        if dark {
                            color = [0.15, 0.15, 0.2];
                            color[axis] = 0.75;
                        }
                        surface.push(at, normal, color);
                    }
                }
            }
        }
        let (rings, radius) = (2 * density, 0.55_f32);
        for i in 0..rings {
            let polar = PI * (i as f32 + 0.5) / rings as f32;
            let around = ((2 * rings) as f32 * polar.sin()).ceil() as usize;
            for j in 0..around {
                let turn = TAU * (j as f32 + 0.5) / around as f32;
                let normal = [
                    polar.sin() * turn.cos(),
                    polar.sin() * turn.sin(),
                    polar.cos(),
                ];
                let at = [
                    radius * normal[0],
                    radius * normal[1],
                    1.0 + radius + radius * normal[2],
                ];
                let stripe = ((8.0 * turn / TAU) as i32 + i as i32 * 6 / rings as i32) % 2;
                let color = if stripe == 0 {
                    [0.95, 0.62, 0.1]
                } else {
                    [0.98, 0.85, 0.5]
                };
                surface.push(at, normal, color);
            }
        }
        surface
    }

    /// The samples' points (`dual` false) or planes (`dual` true) as a batch of vectors.
    fn batch(&self, dual: bool) -> Batch<f32, Mother> {
        let (rows, sign) = if dual {
            (&self.planes, -0.5)
        } else {
            (&self.points, 0.5)
        };
        // The blade set of a batch is that of any value storing the same blades.
        let template =
            Value::<f32>::from_blades(Mother::default(), (0..8).map(|k| (basis(k), 1.0)))
                .expect("e1 to e8 are in the algebra");
        let mut planes = Vec::with_capacity(8 * rows.len());
        for k in 0..8 {
            let weight = if k < 4 { 0.5 } else { sign };
            planes.extend(rows.iter().map(|row| weight * row[k % 4]));
        }
        Batch::from_planes(
            Mother::default(),
            template.blades().clone(),
            rows.len(),
            planes,
        )
        .expect("one plane per basis vector")
    }
}

/// The four coordinates of every element of a batch of points or planes.
fn rows(batch: &Batch<f32, Mother>) -> Vec<[f32; 4]> {
    let part = |i: usize| batch.plane(basis(i)).expect("the batch stores e1 to e4");
    let parts = [part(0), part(1), part(2), part(3)];
    (0..batch.len())
        .map(|n| array::from_fn(|i| 2.0 * parts[i][n]))
        .collect()
}

/// Moves the surface by one rotor: its points and its planes, with the same sandwich.
fn moved<B: Backend<f32>>(
    backend: &B,
    rotor: &Value<f32>,
    points: &B::Buffer<Mother>,
    planes: &B::Buffer<Mother>,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let sandwich = |vectors| backend.sandwich_by_value_kept(rotor, vectors, Grades::only(1));
    let (points, planes) = (sandwich(points), sandwich(planes));
    (
        rows(&backend.download(&points)),
        rows(&backend.download(&planes)),
    )
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: Vec3) -> Vec3 {
    let length = dot(a, a).sqrt();
    a.map(|c| c / length)
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A grid of square panels with a depth buffer.
struct Image {
    panel: usize,
    width: usize,
    height: usize,
    colors: Vec<Vec3>,
    depths: Vec<f32>,
}

impl Image {
    const GAP: usize = 4;

    fn new(panel: usize, columns: usize, rows: usize) -> Self {
        let width = columns * panel + (columns - 1) * Self::GAP;
        let height = rows * panel + (rows - 1) * Self::GAP;
        Self {
            panel,
            width,
            height,
            colors: vec![[1.0; 3]; width * height],
            depths: vec![f32::INFINITY; width * height],
        }
    }

    /// Draws moved surface samples into the panel at `column`, `row`, seen from a fixed direction
    /// and lit using the moved planes' normals.
    fn draw(
        &mut self,
        (column, row): (usize, usize),
        points: &[[f32; 4]],
        planes: &[[f32; 4]],
        colors: &[Vec3],
    ) {
        let (left, top) = (
            column * (self.panel + Self::GAP),
            row * (self.panel + Self::GAP),
        );
        for y in top..top + self.panel {
            for x in left..left + self.panel {
                self.colors[y * self.width + x] = [0.11, 0.12, 0.15];
            }
        }
        let toward = unit([0.62, -0.7, 0.36]); // from the scene to the viewer
        let right = unit(cross([0.0, 0.0, 1.0], toward));
        let up = cross(toward, right);
        let light = unit([0.2, -0.45, 0.87]);
        let scale = self.panel as f32 / 7.4;
        for ((p, plane), color) in points.iter().zip(planes).zip(colors) {
            let at = [p[0] / p[3], p[1] / p[3], p[2] / p[3] - 0.45];
            let mut normal = unit([plane[0], plane[1], plane[2]]);
            // A plane is the same plane with its sign flipped; face the viewer.
            if dot(normal, toward) < 0.0 {
                normal = normal.map(|c| -c);
            }
            let shade = 0.3 + 0.7 * dot(normal, light).max(0.0);
            let (sx, sy) = (
                0.5 * self.panel as f32 + scale * dot(at, right),
                0.5 * self.panel as f32 - scale * dot(at, up),
            );
            let depth = -dot(at, toward);
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let (px, py) = (sx + dx - 0.5, sy + dy - 0.5);
                if px < 0.0 || py < 0.0 || px >= self.panel as f32 || py >= self.panel as f32 {
                    continue;
                }
                let index = (top + py as usize) * self.width + left + px as usize;
                if depth < self.depths[index] {
                    self.depths[index] = depth;
                    self.colors[index] = color.map(|c| c * shade);
                }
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
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            size: 300,
            backend: "cpu".to_owned(),
            out: "target/mother.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            match flag.as_str() {
                "--size" => {
                    options.size = text
                        .parse()
                        .ok()
                        .filter(|n| *n >= 32)
                        .unwrap_or_else(|| panic!("--size needs a number from 32, not {text}"));
                }
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// The same motion with plain matrices on one thread: a 4 × 4 matrix for the points and its
/// inverse transpose for the planes. Returns the time in nanoseconds per sample and the result.
fn by_matrix(g: &Matrix, surface: &Surface) -> (f64, Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let single = |m: Matrix| m.map(|row| row.map(|entry| entry as f32));
    let apply = |m: &[[f32; 4]; 4], rows: &[[f32; 4]]| -> Vec<[f32; 4]> {
        rows.iter()
            .map(|x| array::from_fn(|i| (0..4).map(|k| m[i][k] * x[k]).sum()))
            .collect()
    };
    let mut best = f64::INFINITY;
    let mut result = (Vec::new(), Vec::new());
    for _ in 0..9 {
        let start = Instant::now();
        let forward = single(exponential(g));
        let normals = single(transposed(&exponential(&scaled(g, -1.0))));
        result = (
            apply(&forward, &surface.points),
            apply(&normals, &surface.planes),
        );
        best = best.min(start.elapsed().as_secs_f64());
    }
    (best * 1e9 / surface.points.len() as f64, result.0, result.1)
}

fn run<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    const STEPS: usize = 4;
    let motions = motions();
    let surface = Surface::new(options.size / 2);
    let points = backend.upload(&surface.batch(/* dual= */ false));
    let planes = backend.upload(&surface.batch(/* dual= */ true));
    println!(
        "{} surface samples, each a point and the plane touching the surface there, on {name}\n",
        surface.points.len()
    );
    println!("motion             blades in its rotor   differs from exp of the 4 × 4 matrix by");

    let mut image = Image::new(options.size, STEPS, motions.len());
    let mut last = (Vec::new(), Vec::new());
    let mut rotor_time = f64::INFINITY;
    for (row, motion) in motions.iter().enumerate() {
        let worst = check(&motion.generator);
        println!(
            "{:<18} {:>3} of 256            {worst:.1e}",
            motion.name,
            rotor(&motion.generator).iter().count()
        );
        for column in 0..STEPS {
            let share = column as f64 / (STEPS - 1) as f64;
            let rotor = single(&rotor(&scaled(&motion.generator, share)));
            let start = Instant::now();
            last = moved(backend, &rotor, &points, &planes);
            rotor_time = rotor_time.min(start.elapsed().as_secs_f64());
            image.draw((column, row), &last.0, &last.1, &surface.colors);
        }
    }

    // The last panel again with plain matrices: the same positions and the same normals.
    let (matrix_time, matrix_points, matrix_planes) = by_matrix(&motions[3].generator, &surface);
    let mut worst: f32 = 0.0;
    for (ours, theirs) in [(&last.0, &matrix_points), (&last.1, &matrix_planes)] {
        for (a, b) in ours.iter().zip(theirs) {
            worst = (0..4).fold(worst, |w, i| w.max((a[i] - b[i]).abs()));
        }
    }
    assert!(
        worst < 2e-4,
        "the batched rotor and the matrices differ by {worst}"
    );
    let rotor_time = rotor_time * 1e9 / surface.points.len() as f64;
    let (compose_rotors, compose_matrices) = compose(&motions[3].generator, &motions[0].generator);

    println!(
        "\nIn every case the planes moved by the inverse transpose of that matrix, the points stayed \
         on their planes,\nand the line through two points moved with them. The batch agrees with \
         plain matrices within {worst:.0e}.\n"
    );
    println!("No speed claim: the matrices are faster.");
    println!(
        "    one sample, its point and its plane   {rotor_time:>7.1} ns by rotor   {matrix_time:>6.1} ns by two 4 × 4 matrices"
    );
    println!(
        "    composing two motions                 {compose_rotors:>7.0} ns by rotor   {compose_matrices:>6.1} ns by 4 × 4 matrices\n"
    );

    write_bmp(
        Path::new(&options.out),
        image.width,
        image.height,
        &image.colors,
    )
    .unwrap_or_else(|error| panic!("cannot write {}: {error}", options.out));
    println!(
        "{}: one row per motion, and from left to right none, a third, two thirds and all of it",
        options.out
    );
}

fn main() {
    let options = Options::parse();
    println!("The mother algebra of 3D space, signature (4, 4, 0): 8 dimensions, 256 basis blades");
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
