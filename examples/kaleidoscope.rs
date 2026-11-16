//! One kaleidoscope, three geometries: the same code tiles the Euclidean plane, the sphere and the
//! hyperbolic plane with mirrored triangles, and the only thing that changes is a signature string
//! read at runtime.
//!
//! A kaleidoscope is three mirrors that enclose a triangle. Whatever lies in the triangle is
//! reflected again and again until the copies cover the whole space. For the copies to fit
//! together, the mirrors must meet at angles π/p, π/q and π/r, and those angles decide the space:
//! a triangle's angles sum to π in the plane, to more on a sphere and to less in the hyperbolic
//! plane. So (2, 3, 6) is a Euclidean kaleidoscope, (2, 3, 5) a spherical one (the mirror planes
//! of an icosahedron) and (2, 3, 7) a hyperbolic one.
//!
//! In a 3D geometric algebra used projectively, all three are the same program:
//!
//! * a line is a vector `a e1 + b e2 + c e3`, and a point is a bivector
//!   `x e23 - y e13 + w e12`;
//! * the outer product `line ^ point` is `(a x + b y + c w) e123`, whose sign says which side of
//!   the line the point is on, in any metric;
//! * the sandwich `line * point * line` is the point's mirror image in the line;
//! * `exp(t/2 e23)` slides the whole picture a distance t.
//!
//! The geometry is the square of e3: 0 gives the Euclidean plane (signature `2,0,1>`), +1 the
//! sphere (`3,0,0>`) and -1 the hyperbolic plane (`2,1,0>`). That number comes from the signature
//! string, a runtime value, so [`kaleidoscope`] is one function called three times with three
//! strings. It never asks which geometry it is in, apart from choosing a size for the Euclidean
//! triangle, which that geometry alone leaves free. The same holds for the picture: the point
//! under the pixel at u is `(2u, 1 - e3² |u|²)`, which is the plane itself, the stereographic map
//! of the sphere, or the Poincaré disk.
//!
//! To colour a pixel, its point is folded into the triangle: while it is on the wrong side of a
//! mirror, reflect it. The number of reflections is the triangle's distance from the first one,
//! and its parity gives the two shades. All pixels fold at once as a batch on any [`Backend`]:
//! one outer product and one sandwich per mirror, with the choice of which pixels to reflect made
//! on the host in between. Pixels that have arrived leave the batch.
//!
//! This example makes no speed claim. A reflection written out by hand for one fixed metric,
//! `p - 2 (l · p) G l`, costs fewer multiplications than the general sandwich and needs no trips
//! between the backend and the host, and the example runs that loop too, as a cross-check, and
//! prints its time: on one core it took a sixth to a seventh of the batched fold's time. What the
//! algebra buys is that one formula covers a null, a positive and a negative e3.
//!
//! Run with `cargo run --release --example kaleidoscope`, which writes `target/kaleidoscope.bmp`:
//! the Euclidean plane, the sphere and the hyperbolic plane, side by side. Options:
//! `--width N --height N` (the image, three panels wide), `--samples N` (N × N points per pixel),
//! `--shift T` (how far the view slides off the centre, in hundredths of each geometry's unit of
//! length), `--out PATH`, and `--backend cpu|simd|gpu` (the last two need `--features simd` and
//! `--features gpu`; `--features rayon` runs `cpu` and `simd` on every core).

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::io;
use std::path::Path;
use std::str::FromStr;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{Backend, Batch, BladeIndex, CpuBackend, Dyn3, Grades, Multivector, Product};

/// Half the height of a panel in the coordinate u of the picture.
const EXTENT: f32 = 1.03;
/// The smallest weight `1 + e3² |u|²` a drawn point may have: in the hyperbolic plane the weight
/// falls to zero at the edge of the disk, where a point needs ever more reflections.
const EDGE: f32 = 0.012;
/// The distance from the centre to the third mirror of a Euclidean triangle, the one length that
/// geometry leaves free.
const SIZE: f64 = 0.55;
/// A point is on the wrong side of a mirror when it is this far past it, relative to the size of
/// its coordinates.
const TOLERANCE: f32 = 1e-6;
/// The most rounds of three reflections a fold may take.
const MAX_ROUNDS: usize = 400;
/// The half-width of the mirror lines, in each geometry's unit of length.
const LINE: f32 = 0.022;

type Value<T> = Multivector<T, Dyn3>;
/// The coefficients of a batch of points on e12, e13 and e23.
type Planes = [Vec<f32>; 3];
type Vec3 = [f32; 3];

/// The bivector blades, in the order a batch stores them.
const POINT_BLADES: [BladeIndex; 3] = [BladeIndex::E12, BladeIndex::E13, BladeIndex::E23];

// ---------------------------------------------------------------------------------------------
// Lines, points and mirrors
// ---------------------------------------------------------------------------------------------

/// The line `a x + b y + c w = 0` as a vector.
fn line(metric: Dyn3, [a, b, c]: [f64; 3]) -> Value<f64> {
    let blades = [
        (BladeIndex::E1, a),
        (BladeIndex::E2, b),
        (BladeIndex::E3, c),
    ];
    let mut line = Value::from_blades(metric, blades).expect("e1, e2 and e3 are in the algebra");
    line.simplify_epsilon(1e-12);
    line
}

/// The point with homogeneous coordinates (x, y, w) as a bivector, so that `line ^ point` is
/// `(a x + b y + c w) e123`.
fn point(metric: Dyn3, [x, y, w]: [f64; 3]) -> Value<f64> {
    let blades = [
        (BladeIndex::E12, w),
        (BladeIndex::E13, -y),
        (BladeIndex::E23, x),
    ];
    Value::from_blades(metric, blades).expect("e12, e13 and e23 are in the algebra")
}

/// The same value in single precision, for the batches.
fn single(value: &Value<f64>) -> Value<f32> {
    let blades = value.iter().map(|(blade, c)| (blade, *c as f32));
    Value::from_blades(value.metric(), blades).expect("the blades of a value of this algebra")
}

/// A distance between two points that grows with the metric's distance d: d itself in the plane,
/// sin d on the sphere and sinh d in the hyperbolic plane. It is the size of the line through
/// both over the sizes of the points.
fn separation(p: &Value<f64>, q: &Value<f64>) -> f64 {
    (p & q).norm() / (p.norm() * q.norm())
}

/// Three mirrors and a view, in the algebra a signature string names.
struct Geometry {
    metric: Dyn3,
    /// The square of e3: 0, 1 or -1.
    square: f64,
    /// Unit lines whose positive sides enclose the triangle.
    mirrors: [Value<f64>; 3],
    /// The motion that places the picture's points in the geometry.
    view: Value<f64>,
}

impl Geometry {
    /// The mirrors of the triangle with angles π/p, π/q and π/r, the last at the centre, and a
    /// view slid by `shift`.
    ///
    /// Two unit lines that meet at an angle θ have inner product -cos θ. Mirrors 1 and 2 pass
    /// through the centre, which fixes them, and the two angles of mirror 3 fix its e1 and e2
    /// parts. Being a unit line then leaves `e3² c² = 1 - a² - b²` for its e3 part: the sign of
    /// the right side must be the sign of e3², which is how the angles choose the geometry.
    fn new(signature: &str, triangle: [u32; 3], shift: f64) -> Self {
        let e3 = Value::<f64>::from_str(&format!("{signature}e3"))
            .unwrap_or_else(|error| panic!("{signature} is not a 3D signature: {error:?}"));
        let metric = e3.metric();
        let square = (&e3 * &e3).scalar();

        let [with_first, with_second, centre] = triangle.map(|n| PI / f64::from(n));
        let a = -with_first.cos();
        let b = (a * centre.cos() - with_second.cos()) / centre.sin();
        let rest = 1.0 - a * a - b * b;
        let [p, q, r] = triangle;
        let c = if square == 0.0 {
            assert!(
                rest.abs() < 1e-12,
                "the angles of a ({p}, {q}, {r}) triangle do not sum to π, so {signature} cannot \
                 hold it"
            );
            SIZE
        } else {
            assert!(
                rest / square > 1e-12,
                "the angles of a ({p}, {q}, {r}) triangle sum to the wrong side of π for \
                 {signature}"
            );
            (rest / square).sqrt()
        };
        let mirrors = [
            line(metric, [1.0, 0.0, 0.0]),
            line(metric, [-centre.cos(), centre.sin(), 0.0]),
            line(metric, [a, b, c]),
        ];

        // e23 and e13 are the points at the horizon of the picture, and turning about a point
        // there is a slide: 1 + x, cos/sin or cosh/sinh, as `exp` finds from the bivector's
        // square.
        let direction = point(metric, [0.8, 0.6, 0.0]);
        let view = (direction * (0.5 * shift)).exp();
        Self {
            metric,
            square,
            mirrors,
            view,
        }
    }

    /// Checks the mirrors and the view with single values in double precision.
    fn check(&self, triangle: [u32; 3]) {
        let [first, second, third] = &self.mirrors;
        let corners = [
            (first, second, triangle[2]),
            (first, third, triangle[0]),
            (second, third, triangle[1]),
        ];
        for (m, n, order) in corners {
            let angle = PI / f64::from(order);
            let cosine = -(m | n).scalar();
            assert!(
                (cosine - angle.cos()).abs() < 1e-12,
                "two mirrors should meet at π/{order}, not at an angle of cosine {cosine}"
            );
            // Two reflections make a turn by twice the angle between the mirrors, so `order` of
            // them make a full turn, which a rotor shows as -1.
            let step = m * n;
            let mut turn = step.clone();
            for _ in 1..order {
                turn = &turn * &step;
            }
            let full = turn.iter().all(|(blade, c)| {
                let expected = if blade == BladeIndex::SCALAR {
                    1.0
                } else {
                    0.0
                };
                (c.abs() - expected).abs() < 1e-9
            });
            assert!(
                full,
                "{order} double reflections should be a full turn, not {turn}"
            );
        }

        let places = [[0.1, 0.2, 1.0], [-0.3, 0.25, 1.0], [0.4, -0.1, 1.0]];
        let points = places.map(|p| point(self.metric, p));
        for mirror in &self.mirrors {
            let unit = (mirror * mirror).scalar();
            assert!(
                (unit - 1.0).abs() < 1e-12,
                "a mirror should square to 1, not {unit}"
            );
            // The sandwich of a point is its mirror image with the weight's sign flipped, since a
            // reflection turns the plane over. Negated, it is the same distance past the mirror.
            for p in &points {
                let image = -mirror.sandwich(p);
                let (before, after) = (
                    (mirror ^ p).pseudoscalar(),
                    (mirror ^ &image).pseudoscalar(),
                );
                assert!(
                    (before + after).abs() < 1e-12,
                    "a point {before} from a mirror has its image {after} from it"
                );
            }
        }
        // Reflections and the view's slide keep every distance of their own metric.
        let motions = self.mirrors.iter().chain([&self.view]);
        for motion in motions {
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let before = separation(&points[p], &points[q]);
                let after = separation(&motion.sandwich(&points[p]), &motion.sandwich(&points[q]));
                assert!(
                    before > 0.1 && (before - after).abs() < 1e-12,
                    "{motion} changed a distance from {before} to {after}"
                );
            }
        }
    }

    /// What the square of e3 makes of the algebra.
    fn name(&self) -> &'static str {
        match self.square {
            s if s > 0.0 => "sphere",
            s if s < 0.0 => "hyperbolic plane",
            _ => "Euclidean plane",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Points as batches
// ---------------------------------------------------------------------------------------------

/// A batch of points from their coefficients.
fn batch(metric: Dyn3, planes: &Planes) -> Batch<f32, Dyn3> {
    // The blade set of a batch is that of any value storing the same blades.
    let template = Value::from_blades(metric, POINT_BLADES.map(|blade| (blade, 1.0_f32)))
        .expect("e12, e13 and e23 are in the algebra");
    Batch::from_planes(metric, *template.blades(), planes[0].len(), planes.concat())
        .expect("one plane per bivector blade")
}

/// The coefficients of a batch on one blade; a product that is zero there by structure stores
/// none.
fn plane(batch: &Batch<f32, Dyn3>, blade: BladeIndex) -> Vec<f32> {
    batch
        .plane(blade)
        .map_or_else(|| vec![0.0; batch.len()], <[f32]>::to_vec)
}

/// The coefficients of a batch of points.
fn planes(batch: &Batch<f32, Dyn3>) -> Planes {
    POINT_BLADES.map(|blade| plane(batch, blade))
}

/// The size of point `i`'s coordinates, which a tolerance is relative to.
fn size(points: &Planes, i: usize) -> f32 {
    points[0][i].abs() + points[1][i].abs() + points[2][i].abs()
}

/// Points folded into the triangle.
struct Fold {
    points: Planes,
    /// The number of reflections each point took.
    flips: Vec<u32>,
    rounds: usize,
    /// The elements all the batch products ran over.
    elements: usize,
}

/// Reflects every point in whichever mirrors it is behind until it is in front of all three.
///
/// A reflection in a mirror the point is behind always brings it one triangle nearer, so the
/// number of reflections is the same in whatever order the mirrors are tried.
fn fold<B: Backend<f32>>(
    backend: &B,
    metric: Dyn3,
    mirrors: &[Value<f32>; 3],
    start: &Planes,
) -> Fold {
    let len = start[0].len();
    let mut out = Fold {
        points: start.clone(),
        flips: vec![0; len],
        rounds: 0,
        elements: 0,
    };
    // The points still on their way, and which point of `out` each one is.
    let mut current = start.clone();
    let mut ids: Vec<usize> = (0..len).collect();
    while !ids.is_empty() {
        assert!(
            out.rounds < MAX_ROUNDS,
            "{} points are still outside the triangle after {MAX_ROUNDS} rounds",
            ids.len()
        );
        out.rounds += 1;
        let mut moved = vec![false; ids.len()];
        for mirror in mirrors {
            let points = backend.upload(&batch(metric, &current));
            // Queue both products, so a GPU runs them in one submission.
            let side =
                backend.product_by_value_kept(Product::Outer, mirror, &points, Grades::only(3));
            let image = backend.sandwich_by_value_kept(mirror, &points, Grades::only(2));
            let side = plane(&backend.download(&side), BladeIndex::E123);
            let image = planes(&backend.download(&image));
            out.elements += 2 * ids.len();
            for (j, id) in ids.iter().enumerate() {
                if side[j] < -TOLERANCE * size(&current, j) {
                    // The sandwich flips the sign of a point's weight; see `Geometry::check`.
                    for (coefficients, image) in current.iter_mut().zip(&image) {
                        coefficients[j] = -image[j];
                    }
                    out.flips[*id] += 1;
                    moved[j] = true;
                }
            }
        }
        // A point no mirror moved is in the triangle; only the others go on.
        let mut kept = 0;
        for j in 0..ids.len() {
            for (k, coefficients) in current.iter_mut().enumerate() {
                if moved[j] {
                    coefficients[kept] = coefficients[j];
                } else {
                    out.points[k][ids[j]] = coefficients[j];
                }
            }
            if moved[j] {
                ids[kept] = ids[j];
                kept += 1;
            }
        }
        ids.truncate(kept);
        for coefficients in &mut current {
            coefficients.truncate(kept);
        }
    }
    out
}

/// The fold written out by hand, with no algebra: a point is its coordinates (x, y, w), a mirror
/// its coefficients l = (a, b, c), and the reflection is `p - 2 (l · p) G l` with G the diagonal
/// metric (1, 1, e3²). Returns the number of reflections of each point.
fn fold_by_hand(mirrors: &[Vec3; 3], square: f32, start: &Planes) -> Vec<u32> {
    let coordinates = |i: usize| [start[2][i], -start[1][i], start[0][i]];
    (0..start[0].len())
        .map(coordinates)
        .map(|mut p| {
            let mut flips = 0;
            for _ in 0..MAX_ROUNDS {
                let before = flips;
                for [a, b, c] in mirrors {
                    let side = a * p[0] + b * p[1] + c * p[2];
                    if side < -TOLERANCE * (p[0].abs() + p[1].abs() + p[2].abs()) {
                        p[0] -= 2.0 * side * a;
                        p[1] -= 2.0 * side * b;
                        p[2] -= 2.0 * side * square * c;
                        flips += 1;
                    }
                }
                if flips == before {
                    break;
                }
            }
            flips
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// One panel
// ---------------------------------------------------------------------------------------------

const BACKGROUND: Vec3 = [0.012, 0.014, 0.02];
const INK: Vec3 = [0.01, 0.01, 0.015];
/// The colours toward the corner opposite each mirror.
const TINTS: [Vec3; 3] = [[1.0, 0.42, 0.05], [0.03, 0.5, 0.6], [0.55, 0.08, 0.5]];

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

/// The colour of a point of the triangle from its distances to the three mirrors, shaded by the
/// number of reflections that brought it there.
fn colour(flips: u32, distances: [f32; 3]) -> Vec3 {
    let total = distances.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    let mut colour = [0.0; 3];
    for (distance, tint) in distances.iter().zip(TINTS) {
        colour = add(colour, scale(tint, distance / total));
    }
    if flips == 0 {
        // The one triangle that is not a reflection.
        colour = mix(colour, [1.0; 3], 0.65);
    } else if flips % 2 == 1 {
        colour = scale(colour, 0.3);
    }
    let nearest = distances.iter().fold(f32::INFINITY, |m, d| m.min(*d));
    let t = (nearest / LINE).clamp(0.0, 1.0);
    mix(INK, colour, t * t * (3.0 - 2.0 * t))
}

struct Options {
    width: usize,
    height: usize,
    samples: usize,
    shift: f64,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            width: 1536,
            height: 512,
            samples: 2,
            shift: 0.3,
            backend: "cpu".to_owned(),
            out: "target/kaleidoscope.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let number = || {
                text.parse::<usize>()
                    .unwrap_or_else(|_| panic!("{flag} needs a whole number, not {text}"))
            };
            let positive = || {
                let n = number();
                assert!(n > 0, "{flag} needs a positive number");
                n
            };
            match flag.as_str() {
                "--width" => options.width = positive(),
                "--height" => options.height = positive(),
                "--samples" => options.samples = positive(),
                "--shift" => options.shift = number() as f64 / 100.0,
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        assert!(
            options.width >= 3,
            "--width needs room for three panels, so at least 3"
        );
        options
    }
}

/// One panel of the image and what its fold did.
struct Panel {
    image: Vec<Vec3>,
    /// The most reflections any point took.
    most: u32,
}

/// Draws the kaleidoscope of the triangle with angles π/p, π/q and π/r in the geometry that
/// `signature` names: `2,0,1>`, `3,0,0>` or `2,1,0>`.
fn kaleidoscope<B: Backend<f32>>(
    backend: &B,
    signature: &str,
    triangle: [u32; 3],
    options: &Options,
) -> Panel {
    let geometry = Geometry::new(signature, triangle, options.shift);
    geometry.check(triangle);
    let metric = geometry.metric;
    let square = geometry.square as f32;
    let mirrors = geometry.mirrors.each_ref().map(single);
    let [p, q, r] = triangle;
    let angles: f64 = triangle.iter().map(|n| 1.0 / f64::from(*n)).sum();
    println!(
        "{signature:<7} e3² = {square:>2}: the {}, where a ({p}, {q}, {r}) triangle's angles sum \
         to {angles:.4} π",
        geometry.name()
    );
    let rounded = geometry.mirrors.each_ref().map(|mirror| {
        let mut mirror = mirror.clone();
        mirror.round_to_decimals(4);
        mirror.to_string()
    });
    println!("    mirrors  {}", rounded.join("   "));

    // The point under each sample of the picture, in one formula for all three geometries.
    let (width, height, samples) = (options.width / 3, options.height, options.samples);
    let (columns, rows) = (width * samples, height * samples);
    let mut ids = Vec::new();
    let mut picture = Planes::default();
    for index in 0..columns * rows {
        let (column, row) = (index % columns, index / columns);
        let x = EXTENT * (2.0 * (column as f32 + 0.5) - columns as f32) / rows as f32;
        let y = EXTENT * (1.0 - 2.0 * (row as f32 + 0.5) / rows as f32);
        let curved = square * (x * x + y * y);
        if 1.0 + curved > EDGE {
            ids.push(index);
            picture[0].push(1.0 - curved);
            picture[1].push(-2.0 * y);
            picture[2].push(2.0 * x);
        }
    }
    let len = ids.len();

    // Slide the view, fold, then measure each folded point against the three mirrors. A point's
    // square is minus its weight squared, in the metric's own sense of weight.
    let start = Instant::now();
    let weight = |points: &B::Buffer<Dyn3>| {
        backend.product_kept(Product::Geometric, points, points, Grades::only(0))
    };
    let placed = backend.upload(&batch(metric, &picture));
    let placed = backend.sandwich_by_value_kept(&single(&geometry.view), &placed, Grades::only(2));
    let weight_before = plane(&backend.download(&weight(&placed)), BladeIndex::SCALAR);
    let placed = planes(&backend.download(&placed));
    let fold_start = Instant::now();
    let folded = fold(backend, metric, &mirrors, &placed);
    let fold_time = fold_start.elapsed();
    let points = backend.upload(&batch(metric, &folded.points));
    let sides = mirrors.each_ref().map(|mirror| {
        backend.product_by_value_kept(Product::Outer, mirror, &points, Grades::only(3))
    });
    let weight_after = plane(&backend.download(&weight(&points)), BladeIndex::SCALAR);
    let sides = sides.map(|side| plane(&backend.download(&side), BladeIndex::E123));
    let elapsed = start.elapsed();

    let mut image = vec![BACKGROUND; width * height];
    let share = 1.0 / (samples * samples) as f32;
    for (i, index) in ids.iter().enumerate() {
        let scale_before = size(&placed, i);
        let scale_after = size(&folded.points, i);
        let side = [sides[0][i], sides[1][i], sides[2][i]];
        assert!(
            side.iter().all(|s| *s >= -4.0 * TOLERANCE * scale_after),
            "a folded point is outside the triangle: {side:?} at scale {scale_after}"
        );
        // Reflections keep a point's weight. Single precision loses some of it where the weight
        // is small next to the coordinates, at the edge of the hyperbolic disk.
        let drift = (weight_after[i] - weight_before[i]).abs();
        assert!(
            drift <= 1e-4 * scale_before * scale_before,
            "the fold changed a point's square from {} to {}",
            weight_before[i],
            weight_after[i]
        );
        let unit = (-weight_after[i]).max(f32::MIN_POSITIVE).sqrt();
        let colour = colour(folded.flips[i], side.map(|s| s.max(0.0) / unit));
        let pixel = (index / columns / samples) * width + index % columns / samples;
        image[pixel] = add(
            image[pixel],
            scale(add(colour, scale(BACKGROUND, -1.0)), share),
        );
    }

    // The same fold by hand, as a cross-check and an honest time to compare with.
    let rows_of = geometry.mirrors.each_ref().map(|mirror| {
        [BladeIndex::E1, BladeIndex::E2, BladeIndex::E3].map(|blade| mirror.get(blade) as f32)
    });
    let hand_start = Instant::now();
    let by_hand = fold_by_hand(&rows_of, square, &placed);
    let hand_time = hand_start.elapsed();
    let agree = by_hand
        .iter()
        .zip(&folded.flips)
        .filter(|(a, b)| a == b)
        .count();
    assert!(
        agree as f64 >= 0.995 * len as f64,
        "the fold by hand agrees on only {agree} of {len} points"
    );

    let reflections: u64 = folded.flips.iter().map(|flips| u64::from(*flips)).sum();
    let most = folded.flips.iter().copied().max().unwrap_or(0);
    println!(
        "    {len} points folded by {reflections} reflections, at most {most} each, in {} rounds \
         of batch products over {} elements",
        folded.rounds, folded.elements
    );
    println!(
        "    {} in all, {} of it the fold; the fold by hand took {} and agrees on {:.3}% of the \
         points",
        readable(elapsed),
        readable(fold_time),
        readable(hand_time),
        100.0 * agree as f64 / len as f64
    );
    Panel { image, most }
}

/// A duration in milliseconds.
fn readable(time: Duration) -> String {
    format!("{:.0} ms", 1e3 * time.as_secs_f64())
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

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

fn run<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    println!("One function, three signatures, on {name}\n");
    let start = Instant::now();
    // The whole example: the same call, with a null, a positive and a negative e3.
    let panels = [
        kaleidoscope(backend, "2,0,1>", [2, 3, 6], options),
        kaleidoscope(backend, "3,0,0>", [2, 3, 5], options),
        kaleidoscope(backend, "2,1,0>", [2, 3, 7], options),
    ];
    let elapsed = start.elapsed();
    // The sphere's kaleidoscope is finite: 120 triangles, the farthest 15 reflections away.
    assert!(
        panels[1].most <= 15,
        "no triangle of the sphere's (2, 3, 5) tiling is {} reflections away",
        panels[1].most
    );

    let (width, height) = (options.width / 3, options.height);
    let mut image = Vec::with_capacity(3 * width * height);
    for row in 0..height {
        for panel in &panels {
            image.extend_from_slice(&panel.image[row * width..(row + 1) * width]);
        }
    }
    write_bmp(Path::new(&options.out), 3 * width, height, &image)
        .unwrap_or_else(|error| panic!("cannot write {}: {error}", options.out));
    println!(
        "\n{}: {} by {height}, three geometries in {:.2?}",
        options.out,
        3 * width,
        elapsed
    );
}

fn main() {
    let options = Options::parse();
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
