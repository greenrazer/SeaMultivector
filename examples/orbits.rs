//! Every orbit is the shadow of a circle in four dimensions, and one 4D rotation turns a comet
//! into a planet.
//!
//! A planet's path is an ellipse with the Sun off to one side, and it hurries when it is near the
//! Sun. Give it a fourth coordinate, how far its place on the orbit has run ahead of an even
//! clock, and the path becomes a perfect circle. The ellipse is what is left of the circle when
//! the fourth coordinate is dropped: its shadow.
//!
//! All orbits with the same energy are circles of the same size, so they differ only in how the
//! circle is tilted, and a rotation in 4D takes any of them to any other. Flat, the circle's
//! shadow is a round orbit. Tilted, it is a comet's. On edge, it is a straight fall into the Sun.
//!
//! Fock found this hidden symmetry in the hydrogen atom in 1935, and Moser described it for
//! planets in 1970.
//!
//! # In the algebra of 4D space
//!
//! Measure in units where the Sun's pull and the orbit's half-length are both 1. With place `x`,
//! velocity `p`, distance `r = |x|` and `s = x · p`, these are perpendicular unit vectors:
//!
//! ```text
//! u = r p + (1 - r) e4
//! w = x / r - s p + s e4
//! ```
//!
//! and everything about the orbit follows from the plane `B = w ∧ u` they span:
//!
//! * the bodies move by the rotor `exp(-B a / 2)`, which turns `w` by the angle `a`;
//! * `B = L + e ∧ e4`. The first part is the angular momentum `x ∧ p`, and `e` is the
//!   eccentricity vector, which points to where the orbit is nearest the Sun. The two conserved
//!   quantities of an orbit are the two halves of one 4D bivector;
//! * the place is `w - e` without its fourth part, which is the lead over the clock, so the time
//!   is `a` minus the change of that part. This is Kepler's equation;
//! * turning `w` and `B` by any 4D rotor gives another orbit of the same energy and period.
//!
//! Nothing divides by the distance after the start, so a fall straight into the Sun, where the
//! force is infinite, is one more circle. The body falls in and comes back out the way it came.
//! A simulation has to shorten its steps near the Sun, and the example shows what happens to one
//! that doesn't.
//!
//! # What this is not
//!
//! This is two bodies, one much the heavier. A third one breaks the symmetry. Kepler's equation
//! still has to be solved to find the angle at a given time, and the textbook's formulas with the
//! orbit's two axes are just as exact and faster. What the algebra shows is why they work.
//!
//! Run with `cargo run --release --example orbits`, which checks all this against a step by step
//! simulation and writes `target/orbits.bmp`. Options: `--frames N` (the animation as N images),
//! `--width N --height N` and `--out PATH`.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{array, env, fs, io, mem, thread};

use seagrass_math::{BladeIndex, Multivector, Signature};

type Value = Multivector<f64, Signature<4, 0, 0>>;
type Vec3 = [f64; 3];
type Vec4 = [f64; 4];
type Rgb = [f32; 3];

/// The eccentricity of the comet the animation starts with.
const COMET: f64 = 0.92;
/// How many sparks the last scene throws.
const SPARKS: usize = 420;

fn vector(x: Vec4) -> Value {
    let parts = x.into_iter().enumerate();
    Value::from_blades(Signature, parts.map(|(k, c)| (BladeIndex::new(1 << k), c)))
        .expect("the four axes are in the algebra")
}

fn numbers(x: &Value) -> Vec4 {
    array::from_fn(|k| x.get(BladeIndex::new(1 << k)))
}

/// The rotor that turns the axis `from` towards the axis `to`.
fn rotor(from: Vec4, to: Vec4, angle: f64) -> Value {
    ((vector(from) ^ vector(to)) * (-angle / 2.0)).exp()
}

/// An orbit as a circle in 4D.
#[derive(Clone)]
struct Orbit {
    /// Half the orbit's length, with the Sun's pull as 1.
    size: f64,
    /// Where on the circle, from its middle, the body starts.
    start: Value,
    /// The plane of the circle.
    plane: Value,
}

impl Orbit {
    /// The orbit of a body at a place with a velocity.
    fn new(place: Vec3, velocity: Vec3) -> Self {
        let distance = dot(place, place).sqrt();
        let size = 1.0 / (2.0 / distance - dot(velocity, velocity));
        assert!(
            size > 0.0 && size.is_finite(),
            "a body this fast leaves the Sun and never comes back"
        );
        let x = place.map(|c| c / size);
        let p = velocity.map(|c| c * size.sqrt());
        let (r, s) = (distance / size, dot(x, p));
        let u = vector([r * p[0], r * p[1], r * p[2], 1.0 - r]);
        let w: Vec3 = array::from_fn(|k| x[k] / r - s * p[k]);
        let start = vector([w[0], w[1], w[2], s]);
        let plane = &start ^ &u;
        Self { size, start, plane }
    }

    /// Another orbit of the same energy: this one, turned in 4D.
    fn turned(&self, rotor: &Value) -> Self {
        Self {
            size: self.size,
            start: rotor.sandwich(&self.start),
            plane: rotor.sandwich(&self.plane),
        }
    }

    /// The vector towards the nearest point to the Sun, as long as the orbit is eccentric.
    fn eccentricity(&self) -> Vec4 {
        numbers(&(&self.plane | &vector([0.0, 0.0, 0.0, 1.0])))
    }

    /// The point of the circle at an angle from the start, from the circle's middle.
    fn on_circle(&self, angle: f64) -> Value {
        (&self.plane * (-angle / 2.0)).exp().sandwich(&self.start)
    }

    /// The place at an angle from the start, and the lead over the clock as fourth coordinate.
    fn place(&self, angle: f64) -> Vec4 {
        let (w, e) = (numbers(&self.on_circle(angle)), self.eccentricity());
        array::from_fn(|k| self.size * (w[k] - e[k]))
    }

    fn velocity(&self, angle: f64) -> Vec3 {
        let u = numbers(&(&self.on_circle(angle) | &self.plane));
        array::from_fn(|k| u[k] / ((1.0 - u[3]) * self.size.sqrt()))
    }

    /// The angle reached at a time after the start: Kepler's equation, by Newton's method kept
    /// between bounds.
    fn angle(&self, time: f64) -> f64 {
        let clock = time / self.size.powf(1.5);
        let lead = self.start.get(BladeIndex::new(1 << 3));
        let near = (&self.start | &self.plane).get(BladeIndex::new(1 << 3));
        let (mut low, mut high) = (clock - 2.0, clock + 2.0);
        let mut angle = clock;
        for _ in 0..80 {
            let (sin, cos) = angle.sin_cos();
            let late = angle - (lead * cos + near * sin - lead) - clock;
            if late > 0.0 {
                high = angle;
            } else {
                low = angle;
            }
            let newton = angle - late / (1.0 - near * cos + lead * sin);
            let next = if newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            if (next - angle).abs() < 1e-15 * (1.0 + angle.abs()) {
                break;
            }
            angle = next;
        }
        angle
    }
}

/// Newton's law, one step at a time, by the classic Runge-Kutta method.
fn simulate(mut place: Vec3, mut velocity: Vec3, time: f64, steps: usize) -> Vec3 {
    let pull = |x: Vec3| x.map(|c| -c / dot(x, x).powf(1.5));
    let ahead = |x: Vec3, v: Vec3, h: f64| -> Vec3 { array::from_fn(|k| x[k] + h * v[k]) };
    let h = time / steps as f64;
    for _ in 0..steps {
        let (v1, a1) = (velocity, pull(place));
        let (v2, a2) = (
            ahead(velocity, a1, 0.5 * h),
            pull(ahead(place, v1, 0.5 * h)),
        );
        let (v3, a3) = (
            ahead(velocity, a2, 0.5 * h),
            pull(ahead(place, v2, 0.5 * h)),
        );
        let (v4, a4) = (ahead(velocity, a3, h), pull(ahead(place, v3, h)));
        place = array::from_fn(|k| place[k] + h / 6.0 * (v1[k] + 2.0 * (v2[k] + v3[k]) + v4[k]));
        velocity =
            array::from_fn(|k| velocity[k] + h / 6.0 * (a1[k] + 2.0 * (a2[k] + a3[k]) + a4[k]));
    }
    place
}

/// The textbook's way: a body starting nearest the Sun, from the two axes of its ellipse.
fn textbook(eccentricity: f64, time: f64) -> Vec3 {
    let mut angle = time;
    for _ in 0..50 {
        let step = (angle - eccentricity * angle.sin() - time) / (1.0 - eccentricity * angle.cos());
        angle -= step;
        if step.abs() < 1e-15 {
            break;
        }
    }
    let width = (1.0 - eccentricity * eccentricity).sqrt();
    [angle.cos() - eccentricity, width * angle.sin(), 0.0]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The comet, starting where it is nearest the Sun.
fn comet() -> Orbit {
    let speed = ((1.0 + COMET) / (1.0 - COMET)).sqrt();
    Orbit::new([1.0 - COMET, 0.0, 0.0], [0.0, speed, 0.0])
}

/// The comet's orbit turned in 4D until it has another eccentricity.
fn reshaped(comet: &Orbit, eccentricity: f64) -> Orbit {
    let angle = eccentricity.asin() - COMET.asin();
    comet.turned(&rotor([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], angle))
}

/// Sparks thrown from one place in every direction, all at the speed of a round orbit there.
fn sparks() -> Vec<Orbit> {
    let turn = PI * (3.0 - 5.0_f64.sqrt());
    let throw = |k: usize| {
        let up = 1.0 - (2 * k + 1) as f64 / SPARKS as f64;
        let (sin, cos) = (turn * k as f64).sin_cos();
        let flat = (1.0 - up * up).sqrt();
        Orbit::new([-1.0, 0.0, 0.0], [flat * cos, flat * sin, up])
    };
    (0..SPARKS).map(throw).collect()
}

/// Compares the circles with the simulation, and the rotated orbits with the laws of motion.
fn check() {
    let place3 = |orbit: &Orbit, time: f64| -> Vec3 {
        let [x, y, z, _] = orbit.place(orbit.angle(time));
        [x, y, z]
    };

    println!("One circle, tilted in 4D                    off from a simulation of Newton's law");
    let comet = comet();
    for (name, eccentricity) in [
        ("a comet, as launched", COMET),
        ("turned: an asteroid", 0.5),
        ("turned: a planet", 0.0),
    ] {
        let orbit = reshaped(&comet, eccentricity);
        let e = orbit.eccentricity();
        assert!(
            (apart(&e, &[0.0; 4]) - eccentricity).abs() < 1e-12,
            "the rotor should give the eccentricity {eccentricity}, not {e:?}"
        );
        let start = place3(&orbit, 0.0);
        let mut worst = 0.0_f64;
        for part in 1..=8 {
            let time = TAU * f64::from(part) / 8.0;
            let simulated = simulate(start, orbit.velocity(0.0), time, 200_000);
            worst = worst.max(apart(&simulated, &place3(&orbit, time)));
        }
        println!(
            "  {name:<22} eccentricity {eccentricity:<4}      {worst:.0e} of the orbit's half-length"
        );
        assert!(worst < 1e-8, "{name} should follow Newton's law");
    }

    let thrown = Orbit::new([0.7, -0.4, 0.9], [0.5, 0.6, -0.3]);
    let (time, start) = (4.0, [0.7, -0.4, 0.9]);
    let simulated = simulate(start, [0.5, 0.6, -0.3], time, 200_000);
    assert!(
        apart(&simulated, &place3(&thrown, time)) < 1e-10,
        "an orbit of any size and direction should follow Newton's law"
    );

    let close: f64 = 0.9999;
    let speed = ((1.0 + close) / (1.0 - close)).sqrt();
    let (start, launch) = ([1.0 - close, 0.0, 0.0], [0.0, speed, 0.0]);
    let grazing = Orbit::new(start, launch);
    println!("\nOnce round a comet's orbit that all but hits the Sun (eccentricity {close})");
    for steps in [10_000, 1_000_000] {
        let missed = apart(&simulate(start, launch, TAU, steps), &start);
        println!("  simulated in {steps:>7} even steps: misses its start by {missed:.0e}");
    }
    let missed = apart(&place3(&grazing, TAU), &start);
    println!("  as a circle, in one step:           misses its start by {missed:.0e}");
    assert!(missed < 1e-7, "the circle should close");

    let fall = reshaped(&comet, 1.0);
    let (inside, back) = (place3(&fall, 0.0), place3(&fall, PI));
    assert!(
        apart(&inside, &[0.0; 3]) < 1e-9 && apart(&back, &[-2.0, 0.0, 0.0]) < 1e-9,
        "a body falling straight into the Sun should come back out"
    );

    let sparks = sparks();
    let spread = |time: f64| {
        let far = sparks
            .iter()
            .map(|spark| apart(&place3(spark, time), &[-1.0, 0.0, 0.0]));
        far.fold(0.0, f64::max)
    };
    let (halfway, home) = (spread(PI), spread(TAU));
    println!(
        "\n{SPARKS} sparks thrown every way at one speed: up to {halfway:.1} from the start after \
         half a year, {home:.0e} after a whole one"
    );
    assert!(
        home < 1e-6,
        "sparks of one energy should come home together"
    );

    let count = 200_000;
    let time_of = |f: &dyn Fn(f64) -> f64| {
        let start = Instant::now();
        let sum: f64 = (0..count).map(|k| f(1e-4 * f64::from(k))).sum();
        black_box(sum);
        1e9 * start.elapsed().as_secs_f64() / f64::from(count)
    };
    let circle = time_of(&|t| place3(&comet, t)[0]);
    let ellipse = time_of(&|t| textbook(COMET, t)[0]);
    println!("\n{circle:.0} ns per place as a 4D circle, {ellipse:.0} ns by the textbook");
}

const SPACE: Rgb = [0.004, 0.005, 0.012];
const SUN: Rgb = [1.0, 0.72, 0.28];
const BODY: Rgb = [0.55, 0.85, 1.0];
const CIRCLE: Rgb = [1.0, 0.42, 0.62];
const PANEL: Rgb = [0.008, 0.010, 0.020];
const FLOOR: Rgb = [0.10, 0.13, 0.22];

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<Rgb>,
}

impl Canvas {
    fn new(width: usize, height: usize, colour: Rgb) -> Self {
        Self {
            width,
            height,
            pixels: vec![colour; width * height],
        }
    }

    /// A line with a head, ending at `ends[1]`.
    fn arrow(&mut self, ends: [[f64; 2]; 2], radius: f64, colour: Rgb, strength: f64) {
        let [a, b] = ends;
        let d = [b[0] - a[0], b[1] - a[1]];
        let length = d[0].hypot(d[1]).max(1e-9);
        let [x, y] = d.map(|c| 6.0 * radius * c / length);
        let barb = |side: f64| [b[0] - x - side * 0.5 * y, b[1] - y + side * 0.5 * x];
        self.path(&[a, b, barb(1.0), b, barb(-1.0)], radius, colour, strength);
    }

    /// Adds light inside a closed outline.
    fn fill(&mut self, outline: &[[f64; 2]], colour: Rgb, strength: f64) {
        for (k, pixel) in self.pixels.iter_mut().enumerate() {
            let (x, y) = ((k % self.width) as f64 + 0.5, (k / self.width) as f64 + 0.5);
            let crossings = outline.windows(2).filter(|pair| {
                let ([ax, ay], [bx, by]) = (pair[0], pair[1]);
                (ay <= y) != (by <= y) && x < ax + (y - ay) / (by - ay) * (bx - ax)
            });
            if crossings.count() % 2 == 1 {
                for (old, new) in pixel.iter_mut().zip(colour) {
                    *old += strength as f32 * new;
                }
            }
        }
    }

    /// Copies a smaller canvas in, with its top left corner at a pixel.
    fn paste(&mut self, part: &Self, x: usize, y: usize) {
        for (k, row) in part.pixels.chunks_exact(part.width).enumerate() {
            let start = (y + k) * self.width + x;
            self.pixels[start..start + part.width].copy_from_slice(row);
        }
    }

    /// Visits the pixels around a line, with how far each is from it.
    fn near(&self, [a, b]: [[f64; 2]; 2], reach: f64, mut visit: impl FnMut(usize, f64)) {
        let low = |k: usize| (a[k].min(b[k]) - reach).max(0.0) as usize;
        let high =
            |k: usize, end: usize| ((a[k].max(b[k]) + reach + 1.0).max(0.0) as usize).min(end);
        let d = [b[0] - a[0], b[1] - a[1]];
        let square = (d[0] * d[0] + d[1] * d[1]).max(1e-12);
        for y in low(1)..high(1, self.height) {
            for x in low(0)..high(0, self.width) {
                let p = [x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]];
                let t = ((p[0] * d[0] + p[1] * d[1]) / square).clamp(0.0, 1.0);
                visit(y * self.width + x, (p[0] - t * d[0]).hypot(p[1] - t * d[1]));
            }
        }
    }

    /// Adds light to the pixels around a line, as `share` of the distance says.
    fn light(&mut self, ends: [[f64; 2]; 2], reach: f64, colour: Rgb, share: impl Fn(f64) -> f64) {
        let mut pixels = mem::take(&mut self.pixels);
        self.near(ends, reach, |k, away| {
            for (old, new) in pixels[k].iter_mut().zip(colour) {
                *old += share(away).max(0.0) as f32 * new;
            }
        });
        self.pixels = pixels;
    }

    fn line(&mut self, ends: [[f64; 2]; 2], radius: f64, colour: Rgb, strength: f64) {
        self.light(ends, radius + 0.5, colour, |away| {
            strength * (radius + 0.5 - away).clamp(0.0, 1.0)
        });
    }

    fn glow(&mut self, at: [f64; 2], radius: f64, colour: Rgb, strength: f64) {
        self.light([at, at], 4.0 * radius, colour, |away| {
            let near = (away / radius).powi(2);
            strength * ((-near).exp() + 0.25 * (-0.3 * near).exp())
        });
    }

    /// Joined lines, without the brighter dots that adding them one by one leaves at the joints.
    fn path(&mut self, points: &[[f64; 2]], radius: f64, colour: Rgb, strength: f64) {
        let mut covered = vec![0.0_f64; self.pixels.len()];
        for pair in points.windows(2) {
            self.near([pair[0], pair[1]], radius + 0.5, |k, away| {
                covered[k] = covered[k].max((radius + 0.5 - away).clamp(0.0, 1.0));
            });
        }
        for (pixel, share) in self.pixels.iter_mut().zip(covered) {
            for (old, new) in pixel.iter_mut().zip(colour) {
                *old += (strength * share) as f32 * new;
            }
        }
    }
}

/// The parts of the picture that explain it: the lead over the clock, the clock, and the arrows.
const AHEAD: Rgb = [1.0, 0.70, 0.10];
const BEHIND: Rgb = [0.35, 0.45, 1.0];
const CLOCK: Rgb = [0.55, 0.60, 0.68];
const MOTION: Rgb = [0.25, 0.95, 0.45];

/// A camera circling a point, looking a little down on it.
struct Camera {
    axes: [Vec3; 3],
    target: Vec3,
    distance: f64,
    scale: f64,
    middle: [f64; 2],
}

impl Camera {
    fn new(yaw: f64, pitch: f64, target: Vec3, scale: f64, middle: [f64; 2]) -> Self {
        let ((sy, cy), (sp, cp)) = (yaw.sin_cos(), pitch.sin_cos());
        Self {
            axes: [
                [cy, sy, 0.0],
                [-sy * sp, cy * sp, cp],
                [-sy * cp, cy * cp, -sp],
            ],
            target,
            distance: 9.0,
            scale,
            middle,
        }
    }

    fn see(&self, x: Vec3) -> [f64; 2] {
        let from: Vec3 = array::from_fn(|k| x[k] - self.target[k]);
        let [right, up, away] = self.axes.map(|axis| dot(axis, from));
        let zoom = self.scale * self.distance / (self.distance + away);
        [self.middle[0] + zoom * right, self.middle[1] - zoom * up]
    }

    /// Where a direction far away is seen, if it is in front.
    fn far(&self, way: Vec3) -> Option<[f64; 2]> {
        let [right, up, away] = self.axes.map(|axis| dot(axis, way));
        let zoom = self.scale * self.distance / 4.0 / away;
        (away > 0.1).then(|| [self.middle[0] + zoom * right, self.middle[1] - zoom * up])
    }
}

/// What the animation shows at one time.
struct Moment {
    eccentricity: f64,
    /// The time since the body was nearest the Sun, or since the sparks were thrown.
    clock: f64,
    sparks: bool,
    yaw: f64,
    brightness: f32,
}

/// The first two scenes, which build the circle: when the lead over the clock has been raised, and
/// when the arrows have gone round.
const RAISED: f64 = 14.0;
const INTRO: f64 = 28.0;

/// The length of the scenes after those, and the length of a year in it, in seconds.
const LENGTH: f64 = 44.0;
const YEAR: f64 = 6.0;
/// When the sparks take over.
const FINALE: f64 = 30.5;

/// The eccentricity at some times. In between it moves smoothly from one to the next.
const SHAPES: [(f64, f64); 6] = [
    (9.0, COMET),
    (13.5, 0.0),
    (17.5, 0.0),
    (21.5, 1.0),
    (30.5, 1.0),
    (LENGTH, 1.0),
];

fn moment(time: f64) -> Moment {
    let after = SHAPES.iter().position(|(at, _)| *at >= time);
    let eccentricity = match after {
        Some(0) => COMET,
        None => 1.0,
        Some(k) => {
            let ((t0, e0), (t1, e1)) = (SHAPES[k - 1], SHAPES[k]);
            let t = (time - t0) / (t1 - t0);
            let (a0, a1) = (e0.asin(), e1.asin());
            (a0 + (a1 - a0) * t * t * (3.0 - 2.0 * t)).sin()
        }
    };
    let sparks = time >= FINALE;
    let since = if sparks {
        (time - FINALE - 0.8).max(0.0)
    } else {
        time + 0.5 * YEAR
    };
    let cut = (time - FINALE).abs().min(time).min(LENGTH - time);
    Moment {
        eccentricity,
        clock: since * TAU / YEAR,
        sparks,
        yaw: 0.35 + 0.012 * time,
        brightness: (cut / 0.5).clamp(0.0, 1.0) as f32,
    }
}

fn draw_sky(canvas: &mut Canvas, camera: &Camera, unit: f64) {
    let mut state = 7_u64;
    let mut random = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as f64 / (1_u64 << 31) as f64
    };
    for _ in 0..900 {
        let way = [random(), random(), random()].map(|c| 2.0 * c - 1.0);
        let strength = 0.03 + 0.5 * random().powi(6);
        if let Some(at) = camera.far(way) {
            canvas.glow(at, 0.8 * unit, [0.8, 0.88, 1.0], strength);
        }
    }
}

fn draw_sun(canvas: &mut Canvas, at: [f64; 2], unit: f64) {
    canvas.glow(at, 9.0 * unit, SUN, 1.3);
    canvas.glow(at, 34.0 * unit, SUN, 0.12);
}

/// How far something that starts at a time and takes a while has come, from 0 to 1.
fn progress(time: f64, start: f64, length: f64) -> f64 {
    let t = ((time - start) / length).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn draw_grid(canvas: &mut Canvas, camera: &Camera, level: f64, unit: f64) {
    for k in -4..=4 {
        let (at, reach) = (0.5 * f64::from(k), 2.0);
        let across = [[at - 0.5, -reach], [at - 0.5, reach]];
        let along = [[-reach - 0.5, at], [reach - 0.5, at]];
        for ends in [across, along] {
            let ends = ends.map(|[x, y]| camera.see([x, y, level]));
            canvas.line(ends, 0.6 * unit, FLOOR, 1.0);
        }
    }
}

/// The circle, point by point. On the left the comet, carried straight out to the circle around
/// its orbit, and a clock going evenly round that circle. On the right the arc between them, stood
/// on end over the comet.
fn draw_raising(
    time: f64,
    [left, right]: &mut [Canvas; 2],
    [above, four]: &[Camera; 2],
    unit: f64,
) {
    const PARTS: usize = 180;
    let orbit = comet();
    let clock = TAU * ((time - 1.0) / (RAISED - 3.0)).clamp(0.0, 1.0);
    let angle = orbit.angle(clock);
    let here = orbit.place(angle);
    let shade = |lead: f64| if lead > 0.0 { AHEAD } else { BEHIND };
    let round = |angle: f64| above.see([angle.cos() - COMET, angle.sin(), 0.0]);
    let whole: Vec<Vec4> = (0..=PARTS)
        .map(|k| orbit.place(TAU * k as f64 / PARTS as f64))
        .collect();
    let flat = |camera: &Camera| -> Vec<[f64; 2]> {
        whole
            .iter()
            .map(|[x, y, _, _]| camera.see([*x, *y, 0.0]))
            .collect()
    };
    let arc = |from: f64, to: f64| -> Vec<[f64; 2]> {
        (0..=60)
            .map(|k| round(from + (to - from) * f64::from(k) / 60.0))
            .collect()
    };

    left.path(&flat(above), 1.0 * unit, BODY, 0.4);
    left.path(&arc(0.0, TAU), 0.8 * unit, CLOCK, 0.3);
    draw_sun(left, above.see([0.0; 3]), unit);
    let body = above.see([here[0], here[1], 0.0]);
    left.line([body, round(angle)], 0.8 * unit, BODY, 0.5);
    left.path(&arc(clock, angle), 3.0 * unit, shade(here[3]), 0.9);
    let middle = above.see([-COMET, 0.0, 0.0]);
    left.line([middle, round(clock)], 1.4 * unit, CLOCK, 0.7);
    left.glow(round(clock), 4.0 * unit, CLOCK, 1.0);
    left.glow(round(angle), 6.0 * unit, CIRCLE, 1.5);
    left.glow(body, 5.5 * unit, BODY, 1.5);

    draw_grid(right, four, 0.0, unit);
    right.path(&flat(four), 1.1 * unit, BODY, 0.55);
    right.glow(four.see([0.0; 3]), 5.0 * unit, SUN, 1.0);
    let lifted = |[x, y, _, lead]: Vec4| four.see([x, y, lead]);
    let stick = |[x, y, _, lead]: Vec4| [four.see([x, y, 0.0]), four.see([x, y, lead])];
    let step = TAU / 48.0;
    for k in 0..=(angle / step) as usize {
        let place = orbit.place(step * k as f64);
        right.line(stick(place), 0.8 * unit, shade(place[3]), 0.35);
    }
    let traced: Vec<[f64; 2]> = (0..=PARTS)
        .map(|k| lifted(orbit.place(angle * k as f64 / PARTS as f64)))
        .collect();
    right.path(&traced, 1.8 * unit, CIRCLE, 0.9);
    right.line(stick(here), 2.6 * unit, shade(here[3]), 0.9);
    right.glow(four.see([here[0], here[1], 0.0]), 4.0 * unit, BODY, 1.0);
    right.glow(lifted(here), 7.0 * unit, CIRCLE, 1.6);
}

/// The circle, the way [`Orbit::new`] finds it: one place and one velocity make two arrows in 4D,
/// the arrows span the circle's plane, and turning them in it is the motion.
fn draw_arrows(time: f64, [left, right]: &mut [Canvas; 2], [space, four]: &[Camera; 2], unit: f64) {
    const PARTS: usize = 180;
    let since = time - RAISED;
    let orbit = comet();
    let angle = 1.9 + TAU * progress(since, 9.0, 4.2);
    let (here, velocity) = (orbit.place(angle), orbit.velocity(angle));
    let level = -1.35 * progress(since, 0.5, 2.0);
    let whole: Vec<Vec4> = (0..=PARTS)
        .map(|k| orbit.place(TAU * k as f64 / PARTS as f64))
        .collect();
    let picture =
        |see: &dyn Fn(Vec4) -> [f64; 2]| whole.iter().map(|x| see(*x)).collect::<Vec<_>>();
    let seen = |[x, y, z, _]: Vec4| space.see([x, y, z]);
    let floor = |[x, y, _, _]: Vec4| four.see([x, y, level]);
    let lifted = |[x, y, _, lead]: Vec4| four.see([x, y, lead]);

    left.path(&picture(&seen), 0.8 * unit, BODY, 0.3);
    draw_sun(left, space.see([0.0; 3]), unit);
    let shown = progress(since, 1.0, 1.0);
    let ahead: Vec4 = [here[0] + velocity[0], here[1] + velocity[1], 0.0, 0.0];
    left.arrow([seen([0.0; 4]), seen(here)], 1.6 * unit, BODY, 0.8 * shown);
    left.arrow([seen(here), seen(ahead)], 1.6 * unit, MOTION, 0.8 * shown);
    left.glow(seen(here), 5.5 * unit, BODY, 1.5);

    draw_grid(right, four, level, unit);
    let ring = picture(&lifted);
    right.fill(&ring, CIRCLE, 0.10 * progress(since, 6.5, 1.0));
    right.path(&picture(&floor), 1.1 * unit, BODY, 0.55);
    right.path(&ring, 1.8 * unit, CIRCLE, 0.9);
    right.glow(floor([0.0; 4]), 5.0 * unit, SUN, 1.0);
    right.line(
        [lifted(here), floor(here)],
        0.9 * unit,
        [0.9, 0.9, 1.0],
        0.3,
    );
    right.glow(floor(here), 4.0 * unit, BODY, 1.0);
    let shown = progress(since, 3.6, 1.0);
    let middle = orbit.eccentricity().map(|c| -c);
    let along = numbers(&(&orbit.on_circle(angle) | &orbit.plane));
    let ahead: Vec4 = array::from_fn(|k| middle[k] + along[k]);
    right.arrow(
        [lifted(middle), lifted(here)],
        2.0 * unit,
        CIRCLE,
        0.9 * shown,
    );
    right.arrow(
        [lifted(middle), lifted(ahead)],
        2.0 * unit,
        MOTION,
        0.8 * shown,
    );
    right.glow(lifted(here), 7.0 * unit, CIRCLE, 1.6);
}

/// One body: the orbit in space on the left, and the circle over its shadow on the right.
fn draw_body(
    moment: &Moment,
    [left, right]: &mut [Canvas; 2],
    [space, four]: &[Camera; 2],
    unit: f64,
) {
    const PARTS: usize = 180;
    let floor = |[x, y, _, _]: Vec4| four.see([x, y, -1.35]);
    let lifted = |[x, y, _, lead]: Vec4| four.see([x, y, lead]);
    let orbit = reshaped(&comet(), moment.eccentricity);
    let angle = orbit.angle(moment.clock);
    let here = orbit.place(angle);
    let whole: Vec<Vec4> = (0..=PARTS)
        .map(|k| orbit.place(TAU * k as f64 / PARTS as f64))
        .collect();

    draw_grid(right, four, -1.35, unit);
    for k in (0..PARTS).step_by(6) {
        right.line(
            [lifted(whole[k]), floor(whole[k])],
            0.5 * unit,
            CIRCLE,
            0.06,
        );
    }
    let picture =
        |see: &dyn Fn(Vec4) -> [f64; 2]| whole.iter().map(|x| see(*x)).collect::<Vec<_>>();
    right.path(&picture(&floor), 1.1 * unit, BODY, 0.55);
    right.path(&picture(&lifted), 1.8 * unit, CIRCLE, 0.9);
    let sun = floor([0.0; 4]);
    right.glow(sun, 5.0 * unit, SUN, 1.0);
    right.line(
        [lifted(here), floor(here)],
        0.9 * unit,
        [0.9, 0.9, 1.0],
        0.45,
    );
    right.glow(floor(here), 4.0 * unit, BODY, 1.0);
    right.glow(lifted(orbit.place(moment.clock)), 4.0 * unit, CLOCK, 1.3);
    right.glow(lifted(here), 7.0 * unit, CIRCLE, 1.6);

    let seen = |[x, y, z, _]: Vec4| space.see([x, y, z]);
    left.path(&picture(&seen), 0.8 * unit, BODY, 0.16);
    draw_sun(left, space.see([0.0; 3]), unit);
    for k in 0..60 {
        let (late, next) = (0.012 * f64::from(k), 0.012 * f64::from(k + 1));
        let ends = [late, next].map(|t| seen(orbit.place(orbit.angle(moment.clock - t))));
        let fade = 1.0 - f64::from(k) / 60.0;
        left.line(ends, 1.3 * unit, BODY, 0.5 * fade * fade);
    }
    let distance = apart(&here[..3], &[0.0; 3]).max(0.05);
    let tail = 0.32 * moment.eccentricity / (0.35 + distance);
    for k in 0..24 {
        let far = |k: i32| 1.0 + tail * f64::from(k) / 24.0 / distance;
        let ends = [k, k + 1].map(|k| seen(here.map(|c| far(k) * c)));
        let fade = 1.0 - f64::from(k) / 24.0;
        left.line(
            ends,
            (1.0 + 0.2 * f64::from(k)) * unit,
            [0.7, 0.9, 1.0],
            0.3 * fade * fade,
        );
    }
    left.glow(seen(here), 5.5 * unit, BODY, 1.5);
}

/// The sparks: their orbits in space on the left, and their circles on the right.
fn draw_sparks(
    moment: &Moment,
    [left, right]: &mut [Canvas; 2],
    [space, four]: &[Camera; 2],
    unit: f64,
) {
    const TRAIL: usize = 9;
    draw_sun(left, space.see([0.0; 3]), unit);
    for (k, spark) in sparks().iter().enumerate() {
        let turn = TAU * k as f64 / SPARKS as f64;
        let shade = |shift: f64| (0.55 + 0.45 * (turn + shift).cos()) as f32;
        let colour = [shade(0.0), shade(-2.1), shade(2.1)];
        let points: Vec<(Vec4, Vec4)> = (0..=TRAIL)
            .map(|k| {
                let angle = spark.angle((moment.clock - 0.03 * k as f64).max(0.0));
                (spark.place(angle), numbers(&spark.on_circle(angle)))
            })
            .collect();
        for (part, pair) in points.windows(2).enumerate() {
            let fade = 0.6 * (1.0 - part as f64 / TRAIL as f64).powi(2);
            let place = |[x, y, z, _]: Vec4| space.see([x, y, z]);
            let circle = |[x, y, _, lead]: Vec4| four.see([1.35 * x - 0.5, 1.35 * y, 1.35 * lead]);
            left.line(
                [place(pair[0].0), place(pair[1].0)],
                0.7 * unit,
                colour,
                fade,
            );
            right.line(
                [circle(pair[0].1), circle(pair[1].1)],
                0.7 * unit,
                colour,
                fade,
            );
            if part == 0 {
                left.glow(place(pair[0].0), 1.7 * unit, colour, 0.8);
                right.glow(circle(pair[0].1), 1.7 * unit, colour, 0.8);
            }
        }
    }
}

fn draw(time: f64, width: usize, height: usize) -> Canvas {
    let half = width / 2;
    let (w, h) = (half as f64, height as f64);
    let unit = h / 900.0;
    let scale = (w / 3.7).min(h / 3.6);
    let middle = [0.5 * w, 0.53 * h];
    let mut halves = [SPACE, PANEL].map(|colour| Canvas::new(half, height, colour));
    let space = |yaw: f64| Camera::new(yaw, 0.6, [-0.5, 0.0, 0.0], scale, middle);
    let four =
        |yaw: f64, level: f64| Camera::new(yaw, 0.36, [-0.5, 0.0, level], 0.92 * scale, middle);

    let cut = |start: f64, end: f64| ((time - start).min(end - time) / 0.5).clamp(0.0, 1.0) as f32;
    let brightness = if time < RAISED {
        let above = Camera::new(0.0, FRAC_PI_2, [-COMET, 0.0, 0.0], 1.25 * scale, middle);
        draw_raising(time, &mut halves, &[above, four(0.6, 0.0)], unit);
        cut(0.0, RAISED)
    } else if time < INTRO {
        let level = -0.35 * progress(time - RAISED, 0.5, 2.0);
        let cameras = [space(0.35), four(0.6, level)];
        draw_sky(&mut halves[0], &cameras[0], unit);
        draw_arrows(time, &mut halves, &cameras, unit);
        cut(RAISED, INTRO)
    } else {
        let moment = moment(time - INTRO);
        let level = if moment.sparks { 0.0 } else { -0.35 };
        let cameras = [space(moment.yaw), four(moment.yaw + 0.25, level)];
        draw_sky(&mut halves[0], &cameras[0], unit);
        if moment.sparks {
            draw_sparks(&moment, &mut halves, &cameras, unit);
        } else {
            draw_body(&moment, &mut halves, &cameras, unit);
        }
        moment.brightness
    };

    let mut canvas = Canvas::new(width, height, PANEL);
    for (k, part) in halves.iter().enumerate() {
        canvas.paste(part, k * half, 0);
    }
    for pixel in &mut canvas.pixels {
        *pixel = pixel.map(|c| brightness * c);
    }
    canvas
}

/// Four moments of the animation in one picture.
fn still(width: usize, height: usize) -> Canvas {
    let (w, h) = (width / 2, height / 2);
    let mut canvas = Canvas::new(width, height, PANEL);
    for (k, time) in [7.0, 16.0, 26.4, 33.4]
        .map(|time| INTRO + time)
        .into_iter()
        .enumerate()
    {
        canvas.paste(&draw(time, w, h), k % 2 * w, k / 2 * h);
    }
    canvas
}

fn write_bmp(path: &Path, canvas: &Canvas) -> io::Result<()> {
    let (width, height) = (canvas.width, canvas.height);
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
    for row in canvas.pixels.chunks_exact(width).rev() {
        for [r, g, b] in row {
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

/// The path of image `index` of `frames`: the given one, or with frames numbered from 0000.
fn frame_path(out: &str, index: usize, frames: usize) -> PathBuf {
    let path = Path::new(out);
    if frames == 1 {
        return path.to_owned();
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{stem}_{index:04}.bmp"))
}

struct Options {
    frames: usize,
    width: usize,
    height: usize,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            frames: 1,
            width: 1600,
            height: 900,
            out: "target/orbits.bmp".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let positive = || match text.parse::<usize>() {
                Ok(n) if n > 0 => n,
                _ => panic!("{flag} needs a positive whole number, not {text}"),
            };
            match flag.as_str() {
                "--frames" => options.frames = positive(),
                "--width" => options.width = positive(),
                "--height" => options.height = positive(),
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

fn main() {
    let options = Options::parse();
    check();
    let save = |index: usize, canvas: &Canvas| {
        let path = frame_path(&options.out, index, options.frames);
        write_bmp(&path, canvas)
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    };
    if options.frames == 1 {
        save(0, &still(options.width, options.height));
    } else {
        let workers = thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
        thread::scope(|scope| {
            for worker in 0..workers {
                let (save, options) = (&save, &options);
                scope.spawn(move || {
                    for index in (worker..options.frames).step_by(workers) {
                        let time = (INTRO + LENGTH) * index as f64 / options.frames as f64;
                        save(index, &draw(time, options.width, options.height));
                    }
                });
            }
        });
    }
    println!(
        "\n{}: orbits on the left, their circles on the right",
        options.out
    );
}
