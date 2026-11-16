//! Nine points in, a curved surface out: fits quadric surfaces with one outer product in a
//! 15-dimensional algebra, then ray traces them with batched inner products.
//!
//! Quadric conformal geometric algebra (QCGA, signature (9, 6, 0)) embeds a point of space as a
//! vector that carries x², y², z², xy, xz and yz next to x, y and z. Every quadric surface, from an
//! ellipsoid to a saddle to a plane, then becomes a single vector `Q`, and the inner product
//! `point | Q` is the surface's equation evaluated at the point.
//!
//! Two facts make that useful:
//!
//! * The outer product of nine points (and a constant blade) is the quadric through them. No
//!   linear system is set up or solved: the surface is `dual(Io ^ p1 ^ ... ^ p9)`.
//! * A ray `o + t d`, embedded, is a parabola `A + t B + t² C` in the 15D space, so the surface's
//!   equation along the ray is the quadratic `(A|Q) + t (B|Q) + t² (C|Q)`. Three inner products
//!   per ray give the hit for any quadric, and three more give the surface normal.
//!
//! The algebra has 2¹⁵ = 32,768 basis blades. A dense library would store all of them per value
//! and visit 2³⁰ coefficient pairs per product, and generating code for one algebra is not
//! practical at this size. Here the widest value of the fit stores a few thousand blades, a point stores 15, and the renderer
//! runs its products over a quarter of a million rays at a time on any [`Backend`].
//!
//! Run with `cargo run --release --example quadrics`, which writes `target/quadrics.bmp`.
//! Options: `--width N --height N --samples N` (the image, and N × N rays per pixel),
//! `--frames N` (an orbit of N images), `--out PATH`, and `--backend cpu|simd|gpu` (the last two
//! need `--features simd` and `--features gpu`; `--features rayon` runs `cpu` and `simd` on every
//! core).

use std::array;
use std::env;
use std::f32::consts::TAU;
use std::fs;
use std::io;
use std::path::Path;
use std::time::Instant;

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, Coefficient, CpuBackend, Grades, Multivector, Product, Qcga,
};

/// The dimension of QCGA: 3 for space plus 6 pairs of null vectors.
const DIM: usize = 15;
/// Rays traced per batch.
const CHUNK: usize = 1 << 18;
/// The nearest a hit may be to its ray's origin, in units of the direction's length.
const NEAREST: f32 = 1e-3;
/// The object index of a ray that hit nothing.
const MISS: usize = usize::MAX;

type Value<T> = Multivector<T, Qcga>;
/// The coefficients of a vector on e1 to e15.
type Row<T> = [T; DIM];
type Vec3 = [f32; 3];

// ---------------------------------------------------------------------------------------------
// The embedding
// ---------------------------------------------------------------------------------------------

fn half<T: Coefficient>() -> T {
    T::one() / (T::one() + T::one())
}

/// The vector with `linear` on e1 to e3, `infinity[i]` on the null vector e∞i and `origin[i]` on
/// its partner eoi, where e∞i = e(4+i) + e(10+i) and eoi = (e(10+i) - e(4+i)) / 2 for i from 0 to
/// 5, so that e∞i · eoi = -1.
fn row<T: Coefficient>(linear: [T; 3], infinity: [T; 6], origin: [T; 6]) -> Row<T> {
    let mut out = [T::zero(); DIM];
    out[..3].copy_from_slice(&linear);
    for i in 0..6 {
        out[3 + i] = infinity[i] - half::<T>() * origin[i];
        out[9 + i] = infinity[i] + half::<T>() * origin[i];
    }
    out
}

/// The symmetric pairing of two positions on the six e∞: `pair(x, x)` holds x²/2, y²/2, z²/2,
/// xy, xz and yz.
fn pair<T: Coefficient>(u: [T; 3], v: [T; 3]) -> [T; 6] {
    let h = half::<T>();
    [
        h * u[0] * v[0],
        h * u[1] * v[1],
        h * u[2] * v[2],
        h * (u[0] * v[1] + u[1] * v[0]),
        h * (u[0] * v[2] + u[2] * v[0]),
        h * (u[1] * v[2] + u[2] * v[1]),
    ]
}

/// The embedding of the point `x`: x + pair(x, x) + eo1 + eo2 + eo3.
fn point<T: Coefficient>(x: [T; 3]) -> Row<T> {
    let (i, o) = (T::one(), T::zero());
    row(x, pair(x, x), [i, i, i, o, o, o])
}

/// The basis vector e(k+1).
fn basis_vector(k: usize) -> BladeIndex {
    BladeIndex::new(1 << k)
}

/// The vector with the given coefficients, storing only the non-zero ones.
fn value<T: Coefficient>(row: Row<T>) -> Value<T> {
    let stored = row.into_iter().enumerate().filter(|(_, c)| !c.is_zero());
    Value::from_blades(Qcga::default(), stored.map(|(k, c)| (basis_vector(k), c)))
        .expect("e1 to e15 are in the algebra")
}

// ---------------------------------------------------------------------------------------------
// Quadrics as vectors
// ---------------------------------------------------------------------------------------------

/// The ten coefficients of a quadric's equation, on x², y², z², xy, xz, yz, x, y, z and 1.
type Equation = [f64; 10];

/// The quadric with the given equation, as the vector whose inner product with a point is the
/// equation's value there.
fn quadric(e: Equation) -> Value<f64> {
    let constant = -e[9] / 3.0;
    value(row(
        [e[6], e[7], e[8]],
        [constant, constant, constant, 0.0, 0.0, 0.0],
        [-2.0 * e[0], -2.0 * e[1], -2.0 * e[2], -e[3], -e[4], -e[5]],
    ))
}

/// The equation of a quadric vector: the inverse of [`quadric`].
fn equation(q: &Value<f64>) -> Equation {
    let c: [f64; DIM] = array::from_fn(|k| q.get(basis_vector(k)));
    let origin = |i: usize| c[9 + i] - c[3 + i];
    let infinity = |i: usize| 0.5 * (c[3 + i] + c[9 + i]);
    [
        -0.5 * origin(0),
        -0.5 * origin(1),
        -0.5 * origin(2),
        -origin(3),
        -origin(4),
        -origin(5),
        c[0],
        c[1],
        c[2],
        -(infinity(0) + infinity(1) + infinity(2)),
    ]
}

/// The sphere of the given centre and radius, negative inside.
fn sphere(centre: [f64; 3], radius: f64) -> Value<f64> {
    let [x, y, z] = centre;
    let constant = x * x + y * y + z * z - radius * radius;
    quadric([
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        -2.0 * x,
        -2.0 * y,
        -2.0 * z,
        constant,
    ])
}

/// A quadric fitted through nine points.
struct Fit {
    quadric: Value<f64>,
    /// The most blades any intermediate outer product stored.
    widest: usize,
}

/// The quadric through nine points: the dual of `Io ^ p1 ^ ... ^ p9`.
///
/// `Io = (eo1 - eo2) ^ (eo2 - eo3) ^ eo4 ^ eo5 ^ eo6` spans the five directions no point's
/// embedding distinguishes, so the 14-blade leaves exactly one direction over: its dual, the
/// vector orthogonal to all nine points.
fn quadric_through(points: &[[f64; 3]; 9]) -> Fit {
    let origin = |i: usize| {
        let mut weights = [0.0; 6];
        weights[i] = 1.0;
        value(row([0.0; 3], [0.0; 6], weights))
    };
    let mut blade =
        (origin(0) - origin(1)) ^ (origin(1) - origin(2)) ^ origin(3) ^ origin(4) ^ origin(5);
    let mut widest = 0;
    for p in points {
        blade = blade ^ value(point(*p));
        widest = widest.max(blade.iter().count());
    }
    let mut quadric = blade.dual();
    // A quadric is the same surface at any scale; make its largest coefficient 1.
    let largest = quadric
        .coefficients()
        .iter()
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    assert!(largest > 0.0, "the nine points do not determine a quadric");
    quadric /= largest;
    quadric.simplify_epsilon(1e-12);
    Fit { quadric, widest }
}

/// The equation as text, scaled so its largest coefficient is 1.
fn describe(e: Equation) -> String {
    const TERMS: [&str; 10] = ["x²", "y²", "z²", "xy", "xz", "yz", "x", "y", "z", ""];
    let largest = e.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    let sign = if e.iter().find(|c| c.abs() > 1e-9 * largest) < Some(&0.0) {
        -1.0
    } else {
        1.0
    };
    let mut text = String::new();
    for (c, term) in e.iter().zip(TERMS) {
        let c = sign * c / largest;
        if c.abs() < 1e-9 {
            continue;
        }
        let (operator, c) = match (text.is_empty(), c < 0.0) {
            (true, false) => ("", c),
            (true, true) => ("-", -c),
            (false, false) => (" + ", c),
            (false, true) => (" - ", -c),
        };
        text = format!("{text}{operator}{c:.3}{term}");
    }
    format!("{text} = 0")
}

// ---------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------

/// Something a ray can hit: a quadric, optionally cut off outside a sphere.
struct Object {
    surface: Value<f32>,
    surface_row: Row<f32>,
    clip: Option<Value<f32>>,
    color: Vec3,
    checkered: bool,
}

impl Object {
    fn new(surface: &Value<f64>, clip: Option<&Value<f64>>, color: Vec3) -> Self {
        let surface_row = array::from_fn(|k| surface.get(basis_vector(k)) as f32);
        let single = |q: &Value<f64>| value(array::from_fn(|k| q.get(basis_vector(k)) as f32));
        Self {
            surface: value(surface_row),
            surface_row,
            clip: clip.map(single),
            color,
            checkered: false,
        }
    }
}

/// The `k`-th of nine well-spread samples of the unit square.
fn sample(k: usize) -> (f64, f64) {
    let k = k as f64 + 1.0;
    ((0.754_877_666 * k).fract(), (0.569_840_291 * k).fract())
}

/// Fits a quadric through nine samples of `surface`, checks it against other points of the
/// surface, and reports it.
fn fit(name: &str, surface: impl Fn(f64, f64) -> [f64; 3]) -> (Value<f64>, [[f64; 3]; 9]) {
    let points: [[f64; 3]; 9] = array::from_fn(|k| {
        let (u, v) = sample(k);
        surface(u, v)
    });
    let start = Instant::now();
    let Fit { quadric, widest } = quadric_through(&points);
    let elapsed = start.elapsed();
    // Nine points are all the fit saw; the surface's other points must satisfy it too.
    for k in 9..40 {
        let (u, v) = sample(k);
        let residual = (value(point(surface(u, v))) | &quadric).scalar();
        assert!(
            residual.abs() < 1e-9,
            "the fitted {name} misses a point of its surface by {residual}"
        );
    }
    println!("{name} through 9 points: widest intermediate {widest} blades, {elapsed:.1?}");
    println!("    {}", describe(equation(&quadric)));
    (quadric, points)
}

/// Three fitted surfaces with their nine points marked, on a checkered ground plane.
fn scene() -> Vec<Object> {
    let turn = f64::from(TAU);
    let mut objects = Vec::new();

    let mut ground = Object::new(
        &quadric([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        Some(&sphere([0.0, 0.0, 0.0], 40.0)),
        [0.7, 0.7, 0.68],
    );
    ground.checkered = true;
    objects.push(ground);

    let mut add = |name: &str,
                   color: Vec3,
                   clip: Option<Value<f64>>,
                   surface: &dyn Fn(f64, f64) -> [f64; 3]| {
        let (fitted, points) = fit(name, surface);
        objects.push(Object::new(&fitted, clip.as_ref(), color));
        for p in points {
            objects.push(Object::new(&sphere(p, 0.07), None, [0.08, 0.08, 0.1]));
        }
    };

    add("ellipsoid", [0.8, 0.17, 0.1], None, &|u, v| {
        let (polar, around) = (0.3 + 2.5 * u, turn * v);
        [
            -2.9 + 1.25 * polar.sin() * around.cos(),
            0.2 + 0.95 * polar.sin() * around.sin(),
            1.3 + 1.3 * polar.cos(),
        ]
    });
    add(
        "hyperboloid",
        [0.08, 0.36, 0.8],
        Some(sphere([0.0, 0.0, 1.55], 1.5)),
        &|u, v| {
            let (around, along) = (turn * u, 2.4 * v - 1.2);
            [
                0.42 * along.cosh() * around.cos(),
                0.42 * along.cosh() * around.sin(),
                1.55 + 0.75 * along.sinh(),
            ]
        },
    );
    add(
        "saddle",
        [0.9, 0.55, 0.04],
        Some(sphere([2.9, -0.2, 1.4], 1.3)),
        &|u, v| {
            let (x, y) = (1.7 * u - 0.85, 1.7 * v - 0.85);
            [2.9 + x, -0.2 + y, 1.4 + 0.55 * (x * x - y * y)]
        },
    );
    objects
}

// ---------------------------------------------------------------------------------------------
// Rays as batches
// ---------------------------------------------------------------------------------------------

/// A batch of vectors that stores only the basis vectors some row uses.
fn batch(rows: impl Iterator<Item = Row<f32>>) -> Batch<f32, Qcga> {
    let rows: Vec<Row<f32>> = rows.collect();
    let used: [bool; DIM] = array::from_fn(|k| rows.iter().any(|row| row[k] != 0.0));
    // The blade set of a batch is that of any value storing the same blades.
    let template = value(used.map(|stored| if stored { 1.0_f32 } else { 0.0 }));
    let mut planes = Vec::with_capacity(template.coefficients().len() * rows.len());
    for k in (0..DIM).filter(|k| used[*k]) {
        planes.extend(rows.iter().map(|row| row[k]));
    }
    Batch::from_planes(
        Qcga::default(),
        template.blades().clone(),
        rows.len(),
        planes,
    )
    .expect("one plane per stored blade")
}

/// The scalars of a batch of scalars; a product that is zero by structure stores none.
fn scalars<B: Backend<f32>>(backend: &B, buffer: &B::Buffer<Qcga>, len: usize) -> Vec<f32> {
    backend
        .download(buffer)
        .plane(BladeIndex::SCALAR)
        .map_or_else(|| vec![0.0; len], <[f32]>::to_vec)
}

/// Rays `o + t d`, embedded: the point at parameter t is `curve[0] + t curve[1] + t² curve[2]`.
struct Rays<B: Backend<f32>> {
    curve: [B::Buffer<Qcga>; 3],
    len: usize,
}

impl<B: Backend<f32>> Rays<B> {
    fn new(backend: &B, origins: &[Vec3], directions: &[Vec3]) -> Self {
        let both = origins.iter().zip(directions);
        let constant = batch(origins.iter().map(|o| point(*o)));
        let linear = batch(both.map(|(o, d)| row(*d, pair(*o, *d).map(|c| 2.0 * c), [0.0; 6])));
        let quadratic = batch(
            directions
                .iter()
                .map(|d| row([0.0; 3], pair(*d, *d), [0.0; 6])),
        );
        Self {
            curve: [constant, linear, quadratic].map(|b| backend.upload(&b)),
            len: origins.len(),
        }
    }

    /// Queues the three inner products that give `q`'s equation along every ray.
    fn queue(&self, backend: &B, q: &Value<f32>) -> [B::Buffer<Qcga>; 3] {
        let inner =
            |curve| backend.product_by_value_kept(Product::Inner, q, curve, Grades::only(0));
        [
            inner(&self.curve[0]),
            inner(&self.curve[1]),
            inner(&self.curve[2]),
        ]
    }

    /// The nearest hit of every ray before parameter `farthest`: its parameter and its object,
    /// [`MISS`] for none.
    fn trace(&self, backend: &B, objects: &[Object], farthest: f32) -> (Vec<f32>, Vec<usize>) {
        // Queue every product first, so a GPU runs them in one submission.
        let queued: Vec<_> = objects
            .iter()
            .map(|o| {
                let clip = o.clip.as_ref().map(|c| self.queue(backend, c));
                (self.queue(backend, &o.surface), clip)
            })
            .collect();
        let download = |buffers: &[B::Buffer<Qcga>; 3]| {
            [0, 1, 2].map(|power| scalars(backend, &buffers[power], self.len))
        };
        let mut nearest = vec![farthest; self.len];
        let mut hit = vec![MISS; self.len];
        for (object, (surface, clip)) in queued.iter().enumerate() {
            let surface = download(surface);
            let clip = clip.as_ref().map(download);
            for i in 0..self.len {
                let at = |c: &[Vec<f32>; 3]| [c[0][i], c[1][i], c[2][i]];
                // A clipping sphere keeps the part of the ray between its two roots.
                let (from, to) = match clip.as_ref().map(|c| roots(at(c))) {
                    None => (NEAREST, nearest[i]),
                    Some(Some([enter, exit])) => (enter.max(NEAREST), exit.min(nearest[i])),
                    Some(None) => continue,
                };
                let Some(candidates) = roots(at(&surface)) else {
                    continue;
                };
                if let Some(t) = candidates.into_iter().find(|t| *t > from && *t < to) {
                    nearest[i] = t;
                    hit[i] = object;
                }
            }
        }
        (nearest, hit)
    }
}

/// The real roots of `c[0] + c[1] t + c[2] t²` in ascending order.
fn roots([c0, c1, c2]: [f32; 3]) -> Option<[f32; 2]> {
    if c2.abs() <= 1e-6 * c1.abs() {
        return (c1 != 0.0).then(|| [-c0 / c1; 2]);
    }
    let discriminant = c1 * c1 - 4.0 * c2 * c0;
    if discriminant < 0.0 {
        return None;
    }
    let q = -0.5 * (c1 + c1.signum() * discriminant.sqrt());
    let (first, second) = (q / c2, if q == 0.0 { 0.0 } else { c0 / q });
    Some([first.min(second), first.max(second)])
}

/// The unit normals of `objects[hit[i]]` at `points[i]`.
///
/// The embedding's derivative along axis k at a point h is the vector `e_k + 2 pair(h, e_k)`, and
/// its inner product with the quadric is the k-th component of the equation's gradient. Each
/// element pairs with the quadric its own ray hit, so these are elementwise products of two
/// batches, and a derivative stores 7 of the 15 basis vectors.
fn normals<B: Backend<f32>>(
    backend: &B,
    objects: &[Object],
    hit: &[usize],
    points: &[Vec3],
) -> Vec<Vec3> {
    let surfaces = backend.upload(&batch(
        hit.iter().map(|object| objects[*object].surface_row),
    ));
    let gradient = [0, 1, 2].map(|axis| {
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let derivative = batch(
            points
                .iter()
                .map(|h| row(unit, pair(*h, unit).map(|c| 2.0 * c), [0.0; 6])),
        );
        let derivative = backend.upload(&derivative);
        backend.product_kept(Product::Inner, &derivative, &surfaces, Grades::only(0))
    });
    let gradient = gradient.map(|component| scalars(backend, &component, points.len()));
    (0..points.len())
        .map(|i| unit([gradient[0][i], gradient[1][i], gradient[2][i]]))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------------------------

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: Vec3, b: Vec3) -> f32 {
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
    if length > 0.0 {
        scale(a, 1.0 / length)
    } else {
        a
    }
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

const LIGHT: Vec3 = [5.0, -7.0, 11.0];

fn sky(direction: Vec3) -> Vec3 {
    let up = (unit(direction)[2] * 2.5).clamp(0.0, 1.0);
    mix([0.82, 0.88, 0.95], [0.32, 0.52, 0.85], up)
}

/// The colors seen along rays from `eye`.
fn shade<B: Backend<f32>>(
    backend: &B,
    objects: &[Object],
    eye: Vec3,
    directions: &[Vec3],
) -> Vec<Vec3> {
    let primary = Rays::new(backend, &vec![eye; directions.len()], directions);
    let (distance, hit) = primary.trace(backend, objects, f32::INFINITY);
    let mut colors: Vec<Vec3> = directions.iter().map(|d| sky(*d)).collect();

    // Only the rays that hit something go on.
    let lit: Vec<usize> = (0..hit.len()).filter(|i| hit[*i] != MISS).collect();
    if lit.is_empty() {
        return colors;
    }
    let hit: Vec<usize> = lit.iter().map(|i| hit[*i]).collect();
    let points: Vec<Vec3> = lit
        .iter()
        .map(|i| add(eye, scale(directions[*i], distance[*i])))
        .collect();
    let mut normal = normals(backend, objects, &hit, &points);
    for (n, i) in normal.iter_mut().zip(&lit) {
        // A quadric vector has no preferred side; face the viewer.
        if dot(*n, directions[*i]) > 0.0 {
            *n = scale(*n, -1.0);
        }
    }

    // Shadow rays run from just off the surface to the light, which is at parameter 1.
    let origins: Vec<Vec3> = points
        .iter()
        .zip(&normal)
        .map(|(p, n)| add(*p, scale(*n, 2e-3)))
        .collect();
    let to_light: Vec<Vec3> = origins.iter().map(|o| sub(LIGHT, *o)).collect();
    let shadow = Rays::new(backend, &origins, &to_light);
    let (_, blocker) = shadow.trace(backend, objects, 1.0);

    for (k, i) in lit.iter().enumerate() {
        let object = &objects[hit[k]];
        let (p, n, view) = (points[k], normal[k], unit(directions[*i]));
        let mut base = object.color;
        if object.checkered && (p[0].floor() + p[1].floor()).rem_euclid(2.0) < 1.0 {
            base = scale(base, 0.55);
        }
        let light = unit(to_light[k]);
        let lit_here = if blocker[k] == MISS { 1.0 } else { 0.0 };
        let diffuse = dot(n, light).max(0.0) * lit_here;
        let halfway = unit(sub(light, view));
        let specular = dot(n, halfway).max(0.0).powi(60) * lit_here;
        let surface = add(scale(base, 0.3 + 0.7 * diffuse), [0.35 * specular; 3]);
        // Fade into the sky with distance, so the ground has no visible edge.
        let fog = 1.0 - (-(distance[*i] / 45.0).powi(2)).exp();
        colors[*i] = mix(surface, sky(directions[*i]), fog);
    }
    colors
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

struct Options {
    width: usize,
    height: usize,
    samples: usize,
    frames: usize,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            width: 960,
            height: 540,
            samples: 2,
            frames: 1,
            backend: "cpu".to_owned(),
            out: "target/quadrics.bmp".to_owned(),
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
                "--width" => options.width = number(),
                "--height" => options.height = number(),
                "--samples" => options.samples = number(),
                "--frames" => options.frames = number(),
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// One frame: the directions of every ray, traced a chunk at a time, averaged per pixel.
fn frame<B: Backend<f32>>(
    backend: &B,
    objects: &[Object],
    options: &Options,
    angle: f32,
) -> Vec<Vec3> {
    let Options {
        width,
        height,
        samples,
        ..
    } = *options;
    let target = [0.0, 0.0, 1.1];
    let eye = [13.0 * angle.cos(), 13.0 * angle.sin(), 4.2];
    let forward = unit(sub(target, eye));
    let right = unit(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let extent = (0.5 * 38.0_f32.to_radians()).tan();
    let (columns, rows) = (width * samples, height * samples);
    let direction = |index: usize| {
        let (column, line) = (index % columns, index / columns);
        let x = (2.0 * (column as f32 + 0.5) / columns as f32 - 1.0) * extent;
        let y =
            (1.0 - 2.0 * (line as f32 + 0.5) / rows as f32) * extent * height as f32 / width as f32;
        unit(add(forward, add(scale(right, x), scale(up, y))))
    };

    let mut image = vec![[0.0; 3]; width * height];
    let weight = 1.0 / (samples * samples) as f32;
    let mut start = 0;
    while start < columns * rows {
        let end = (start + CHUNK).min(columns * rows);
        let directions: Vec<Vec3> = (start..end).map(direction).collect();
        let colors = shade(backend, objects, eye, &directions);
        for (index, color) in (start..end).zip(colors) {
            let pixel = (index / columns / samples) * width + index % columns / samples;
            image[pixel] = add(image[pixel], scale(color, weight));
        }
        start = end;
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

fn render<B: Backend<f32>>(backend: &B, name: &str, objects: &[Object], options: &Options) {
    let rays = options.width * options.height * options.samples * options.samples;
    for index in 0..options.frames {
        let angle = TAU * (-0.21 + index as f32 / options.frames as f32);
        let start = Instant::now();
        let image = frame(backend, objects, options, angle);
        let elapsed = start.elapsed();
        let path = if options.frames == 1 {
            options.out.clone()
        } else {
            let path = Path::new(&options.out);
            let stem = path.with_extension("");
            format!("{}_{index:03}.bmp", stem.display())
        };
        write_bmp(Path::new(&path), options.width, options.height, &image)
            .unwrap_or_else(|error| panic!("cannot write {path}: {error}"));
        println!(
            "{path}: {rays} rays against {} quadrics in {elapsed:.2?} on {name}",
            objects.len()
        );
    }
}

fn main() {
    let options = Options::parse();
    println!("QCGA, signature (9, 6, 0): 15 dimensions, 32768 basis blades");
    let objects = scene();
    match options.backend.as_str() {
        "cpu" => render(&CpuBackend::parallel(), "CpuBackend", &objects, &options),
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let name = format!("SimdBackend ({})", backend.instruction_set());
            render(&backend, &name, &objects, &options);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            render(&backend, &name, &objects, &options);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
