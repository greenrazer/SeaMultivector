//! One physics engine, three dimensions: a box is thrown, tumbles, bounces and comes to rest in
//! 2D, 3D and 4D, and the only thing that changes is the signature.
//!
//! Rigid body dynamics is usually taught once for the plane, where spin is a number, and again
//! for space, where it is a vector and inertia a 3 × 3 matrix. Neither carries over to 4D. In
//! projective geometric algebra, signature (d, 0, 1), there is one set of equations:
//!
//! * the pose is a motor `M`, and a corner `x` of the body is at `M x reverse(M)`;
//! * the rate of motion is a bivector `B`, linear and angular velocity in one value, with
//!   `M' = M B / 2`, and the corner moves at `B × x`, the commutator, which is the grade of `B x`
//!   that `x` itself has;
//! * momentum is the sum over the mass points of `m x & x'`, the join of each point with its
//!   velocity. That is a linear map `I` of `B`, and it is all there is to inertia;
//! * a force `f` at a point `x` is the join `x & f`, torque included, and then
//!   `I(B') = x & f - B × I(B)`.
//!
//! [`Body::step`], the contact impulses and friction are written from those four lines, once, for
//! any [`Metric`]. `main` runs them for [`Pga2`], [`Pga3`] and [`Pga4`]. No code asks for the
//! dimension except to know how many axes to loop over.
//!
//! The result can be checked by eye. A box at rest lies on a side: an edge in 2D (2 corners on the
//! floor), a face in 3D (4), and in 4D a whole cube (8). The example asserts those counts.
//!
//! It also checks a free tumble against the textbook n-dimensional equations (Arnold), which use
//! a rotation matrix `R`, an antisymmetric matrix of rates and `L' = [L, W]`, written out here
//! with plain arrays. Both must put every corner in the same place. The matrices are also timed,
//! and are faster: they skip the translation, which moves in a parabola by itself, and are
//! compiled for one dimension at a time.
//!
//! The box is `2^d` point masses at its corners. Collisions are with the floor only, one corner
//! at a time by impulses, with Coulomb friction.
//!
//! Run with `cargo run --release --example rigid_bodies`, which writes
//! `target/rigid_bodies.bmp`: the three throws side by side, 4D drawn by the same oblique
//! projection as 3D with one more axis. Options: `--seconds N`, `--frames N` (the throw as N
//! images, evenly spaced in time), `--width N --height N` and `--out PATH`.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{array, env, fs, io};

use seagrass_math::{BladeIndex, Grades, Metric, Multivector, Pga2, Pga3, Pga4, Product};

type Value<M> = Multivector<f64, M>;
type Rgb = [f32; 3];

/// Steps per second.
const RATE: usize = 480;
const STEP: f64 = 1.0 / RATE as f64;
/// Half the box's size along each axis; a d-dimensional box uses the first d.
const HALF: [f64; 4] = [0.45, 0.17, 0.32, 0.25];
/// The mass of the whole box.
const MASS: f64 = 2.0;
const GRAVITY: f64 = 9.81;
/// The axis that points up.
const UP: usize = 1;
/// Where the box starts and how fast it is thrown.
const START: [f64; 4] = [0.0, 2.1, 0.0, 0.0];
const THROW: [f64; 4] = [1.5, 1.5, 0.0, 0.0];
/// The spin at the start: radians per second from one axis toward another. A d-dimensional box
/// uses the planes it has.
const SPIN: [(usize, usize, f64); 6] = [
    (0, 1, -3.1),
    (1, 2, 1.3),
    (0, 2, 0.8),
    (2, 3, 1.1),
    (1, 3, -0.9),
    (0, 3, 1.4),
];
const RESTITUTION: f64 = 0.45;
const FRICTION: f64 = 0.5;
/// An approach slower than this does not bounce.
const BOUNCE_SPEED: f64 = 0.25;
/// Rounds of impulses over the touching corners per step.
const CONTACT_ROUNDS: usize = 12;
/// A corner this close to the floor counts as touching it.
const TOUCHING: f64 = 2e-3;

/// The blades of the algebra (d, 0, 1) that the physics needs by name.
struct Space<M: Metric> {
    metric: M,
    dim: usize,
    /// The null vector's blade bit.
    null: u32,
    origin: Value<M>,
}

impl<M: Metric + Default> Space<M> {
    fn new() -> Self {
        let metric = M::default();
        assert_eq!(
            (metric.negative(), metric.zero()),
            (0, 1),
            "the physics needs a signature (d, 0, 1)"
        );
        let null = 1 << metric.positive();
        Self {
            metric,
            dim: usize::from(metric.positive()),
            null,
            origin: Multivector::basis(metric, BladeIndex::new(null - 1)),
        }
    }

    fn value(&self, blades: impl IntoIterator<Item = (u32, f64)>) -> Value<M> {
        let blades = blades.into_iter().map(|(b, c)| (BladeIndex::new(b), c));
        Multivector::from_blades(self.metric, blades).expect("every blade is in the algebra")
    }

    /// The motor that moves everything by `d`: `1 + d e_null / 2`.
    fn translator(&self, d: &[f64]) -> Value<M> {
        let shifts = (0..self.dim).map(|k| (1 << k | self.null, 0.5 * d[k]));
        self.value(shifts.chain([(0, 1.0)]))
    }

    /// The point at `x`: the origin, moved there.
    fn point(&self, x: &[f64]) -> Value<M> {
        self.translator(x)
            .sandwich_kept(&self.origin, self.point_grade())
    }

    /// The direction `v`, a point at infinity: the difference of two points.
    fn direction(&self, v: &[f64]) -> Value<M> {
        self.point(v) - &self.origin
    }

    fn point_grade(&self) -> Grades {
        Grades::only(self.dim as u32)
    }

    /// The weight of a point, 1 unless rounding changed it: its meet with the null plane.
    fn weight(&self, x: &Value<M>) -> f64 {
        (self.value([(self.null, 1.0)]) ^ x).pseudoscalar()
    }

    /// Coordinate `axis` of a point or direction: its meet with the plane through the origin
    /// across that axis.
    fn along(&self, axis: usize, x: &Value<M>) -> f64 {
        let unit = (self.value([(self.null, 1.0)]) ^ &self.origin).pseudoscalar();
        (self.value([(1 << axis, 1.0)]) ^ x).pseudoscalar() / unit
    }

    fn coordinates(&self, x: &Value<M>) -> [f64; 4] {
        array::from_fn(|axis| {
            if axis < self.dim {
                self.along(axis, x)
            } else {
                0.0
            }
        })
    }

    /// The rate of motion with this spin and linear velocity.
    fn rate(&self, spin: &[(usize, usize, f64)], velocity: &[f64]) -> Value<M> {
        let turns = spin
            .iter()
            .filter(|(i, j, _)| i.max(j) < &self.dim)
            .map(|(i, j, speed)| (1 << i | 1 << j, -speed));
        let slides = (0..self.dim).map(|k| (1 << k | self.null, velocity[k]));
        self.value(turns.chain(slides))
    }
}

/// `B × x = (B x - x B) / 2` for a bivector `B`: the part of `B x` that has the grade of `x`.
fn commutator<M: Metric>(b: &Value<M>, x: &Value<M>, grade: Grades) -> Value<M> {
    b.product_kept(Product::Geometric, x, grade)
}

/// The inertia of a body: how much of which momentum each kind of motion carries. A box has it
/// diagonal, one momentum blade per bivector blade.
struct Inertia<M: Metric> {
    metric: M,
    /// The motion's blade, the momentum's blade, and the momentum per unit of motion.
    entries: Vec<(BladeIndex, BladeIndex, f64)>,
}

impl<M: Metric + Default> Inertia<M> {
    /// Adds up `m x & (B × x)` over the mass points for every basis bivector `B`.
    fn new(space: &Space<M>, points: &[Value<M>], mass: f64) -> Self {
        let bivectors = (0..2 * space.null).filter(|bits| bits.count_ones() == 2);
        let entries = bivectors.map(|bits| {
            let b = space.value([(bits, 1.0)]);
            let mut momentum = Value::zero(space.metric);
            for x in points {
                momentum += (x & &commutator(&b, x, space.point_grade())) * mass;
            }
            momentum.remove_approx_zeros(1e-12);
            let mut blades = momentum.iter();
            let (blade, amount) = blades.next().expect("every motion of a box has momentum");
            assert!(
                blades.next().is_none(),
                "a box's inertia should be diagonal, not map {b} to {momentum}"
            );
            (BladeIndex::new(bits), blade, *amount)
        });
        Self {
            metric: space.metric,
            entries: entries.collect(),
        }
    }

    fn momentum(&self, rate: &Value<M>) -> Value<M> {
        let blades = self.entries.iter().map(|(b, l, i)| (*l, rate.get(*b) * i));
        Multivector::from_blades(self.metric, blades).expect("the blades of a momentum")
    }

    fn rate(&self, momentum: &Value<M>) -> Value<M> {
        let blades = self
            .entries
            .iter()
            .map(|(b, l, i)| (*b, momentum.get(*l) / i));
        Multivector::from_blades(self.metric, blades).expect("the blades of a rate")
    }
}

/// A box: where it is, how it moves, and what it is made of.
struct Body<M: Metric> {
    space: Space<M>,
    /// From the body's frame to the world.
    pose: Value<M>,
    /// The rate of motion, in the body's frame.
    rate: Value<M>,
    corners: Vec<Value<M>>,
    inertia: Inertia<M>,
    /// The pull of gravity in the world, a point at infinity scaled by the body's weight.
    gravity: Value<M>,
}

impl<M: Metric + Default> Body<M> {
    /// The box as it is thrown, in a world with or without gravity.
    fn thrown(gravity: f64) -> Self {
        let space = Space::<M>::new();
        let count = 1 << space.dim;
        let corners: Vec<Value<M>> = (0..count)
            .map(|k| space.point(&corner(k, space.dim)))
            .collect();
        let inertia = Inertia::new(&space, &corners, MASS / f64::from(count));
        let mut down = [0.0; 4];
        down[UP] = -gravity * MASS;
        Self {
            pose: space.translator(&START),
            rate: space.rate(&SPIN, &THROW),
            gravity: space.direction(&down),
            corners,
            inertia,
            space,
        }
    }

    /// The derivatives of the pose and the rate.
    fn change(&self, pose: &Value<M>, rate: &Value<M>) -> [Value<M>; 2] {
        let space = &self.space;
        let pull = pose
            .reversed()
            .sandwich_kept(&self.gravity, space.point_grade());
        let force = &space.origin & &pull;
        let momentum = self.inertia.momentum(rate);
        let turning = commutator(rate, &momentum, Grades::only(space.dim as u32 - 1));
        [pose * rate * 0.5, self.inertia.rate(&(force - turning))]
    }

    /// One Runge-Kutta step of free flight.
    fn step(&mut self, h: f64) {
        let ahead = |[pose, rate]: &[Value<M>; 2], h: f64| {
            self.change(&(&self.pose + pose * h), &(&self.rate + rate * h))
        };
        let k1 = self.change(&self.pose, &self.rate);
        let k2 = ahead(&k1, 0.5 * h);
        let k3 = ahead(&k2, 0.5 * h);
        let k4 = ahead(&k3, h);
        let [pose, rate] =
            array::from_fn(|i| (&k1[i] + (&k2[i] + &k3[i]) * 2.0 + &k4[i]) * (h / 6.0));
        self.pose += &pose;
        self.pose.normalize();
        self.rate += &rate;
    }

    fn to_world(&self, x: &Value<M>) -> Value<M> {
        self.pose.sandwich_kept(x, self.space.point_grade())
    }

    /// The world velocity of the body's point `x` when the body moves at `rate`.
    fn velocity(&self, rate: &Value<M>, x: &Value<M>) -> [f64; 4] {
        let moving = commutator(rate, x, self.space.point_grade());
        self.space.coordinates(&self.to_world(&moving))
    }

    /// The change of rate from a unit impulse along the world direction `v` at the body's
    /// point `x`: the same join as a force's.
    fn kick(&self, x: &Value<M>, v: &[f64]) -> Value<M> {
        let direction = self
            .pose
            .reversed()
            .sandwich_kept(&self.space.direction(v), self.space.point_grade());
        self.inertia.rate(&(x & &direction))
    }

    /// Stops the corners below the floor: an impulse up against the approach, and one along the
    /// floor against the slide, at most [`FRICTION`] times the first.
    fn collide(&mut self) {
        let heights = self.heights();
        let deepest = heights.iter().copied().fold(0.0, f64::min);
        if deepest == 0.0 {
            return;
        }
        let mut up = [0.0; 4];
        up[UP] = 1.0;
        for round in 0..CONTACT_ROUNDS {
            for (corner, _) in self.corners.iter().zip(&heights).filter(|(_, h)| **h < 0.0) {
                let approach = -self.velocity(&self.rate, corner)[UP];
                if approach <= 0.0 {
                    continue;
                }
                let bounce = if round == 0 && approach > BOUNCE_SPEED {
                    RESTITUTION
                } else {
                    0.0
                };
                let push = self.kick(corner, &up);
                let impulse = (1.0 + bounce) * approach / self.velocity(&push, corner)[UP];
                self.rate += &(push * impulse);

                let mut slide = self.velocity(&self.rate, corner);
                slide[UP] = 0.0;
                let speed = length(&slide);
                if speed > 1e-9 {
                    let back = slide.map(|v| -v / speed);
                    let drag = self.kick(corner, &back);
                    let slowed = dot(&self.velocity(&drag, corner), &back);
                    let friction = (speed / slowed).min(FRICTION * impulse);
                    self.rate += &(drag * friction);
                }
            }
        }
        let lift = up.map(|u| -u * deepest);
        self.pose = self.space.translator(&lift) * &self.pose;
    }

    fn places(&self) -> Vec<[f64; 4]> {
        let places = self.corners.iter().map(|x| self.to_world(x));
        places.map(|x| self.space.coordinates(&x)).collect()
    }

    /// Every corner's height above the floor.
    fn heights(&self) -> Vec<f64> {
        let corners = self.corners.iter();
        corners
            .map(|x| self.space.along(UP, &self.to_world(x)))
            .collect()
    }

    /// Kinetic and potential energy, summed over the corners from their speeds and heights.
    fn energy(&self) -> f64 {
        let mass = MASS / self.corners.len() as f64;
        let height: f64 = self.heights().iter().sum();
        let motion: f64 = self
            .corners
            .iter()
            .map(|x| self.velocity(&self.rate, x))
            .map(|v| 0.5 * dot(&v, &v))
            .sum();
        mass * (motion + GRAVITY * height)
    }

    /// The momentum in the world, linear and angular in one value.
    fn momentum(&self) -> Value<M> {
        self.pose.sandwich(&self.inertia.momentum(&self.rate))
    }
}

/// Corner `k` of a box centred on the origin: bit c of `k` picks the side on axis c.
fn corner(k: u32, dim: usize) -> [f64; 4] {
    array::from_fn(|axis| match (axis < dim, k >> axis & 1) {
        (false, _) => 0.0,
        (true, 0) => -HALF[axis],
        (true, _) => HALF[axis],
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn length(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

type Matrix<const D: usize> = [[f64; D]; D];

fn multiply<const D: usize>(a: &Matrix<D>, b: &Matrix<D>) -> Matrix<D> {
    array::from_fn(|i| array::from_fn(|j| (0..D).map(|k| a[i][k] * b[k][j]).sum()))
}

fn add<const D: usize>(a: &Matrix<D>, b: &Matrix<D>, scale: f64) -> Matrix<D> {
    array::from_fn(|i| array::from_fn(|j| a[i][j] + scale * b[i][j]))
}

/// The textbook tumble of a free body in D dimensions, with no algebra: the rotation matrix `R`
/// and the body's angular momentum `L = W J + J W`, with `J` the diagonal second moments of the
/// mass, follow `R' = R W` and `L' = L W - W L`.
struct Textbook<const D: usize> {
    rotation: Matrix<D>,
    momentum: Matrix<D>,
}

impl<const D: usize> Textbook<D> {
    fn moment(axis: usize) -> f64 {
        MASS * HALF[axis] * HALF[axis]
    }

    fn thrown() -> Self {
        let mut momentum = [[0.0; D]; D];
        for (i, j, speed) in SPIN.into_iter().filter(|(i, j, _)| *i.max(j) < D) {
            let amount = speed * (Self::moment(i) + Self::moment(j));
            (momentum[j][i], momentum[i][j]) = (amount, -amount);
        }
        Self {
            rotation: array::from_fn(|i| array::from_fn(|j| if i == j { 1.0 } else { 0.0 })),
            momentum,
        }
    }

    fn change(rotation: &Matrix<D>, momentum: &Matrix<D>) -> [Matrix<D>; 2] {
        let rate: Matrix<D> = array::from_fn(|i| {
            array::from_fn(|j| momentum[i][j] / (Self::moment(i) + Self::moment(j)))
        });
        let (lw, wl) = (multiply(momentum, &rate), multiply(&rate, momentum));
        [multiply(rotation, &rate), add(&lw, &wl, -1.0)]
    }

    fn step(&mut self, h: f64) {
        let ahead = |[r, l]: &[Matrix<D>; 2], h: f64| {
            Self::change(&add(&self.rotation, r, h), &add(&self.momentum, l, h))
        };
        let k1 = Self::change(&self.rotation, &self.momentum);
        let k2 = ahead(&k1, 0.5 * h);
        let k3 = ahead(&k2, 0.5 * h);
        let k4 = ahead(&k3, h);
        for (k, weight) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
            self.rotation = add(&self.rotation, &k[0], weight * h / 6.0);
            self.momentum = add(&self.momentum, &k[1], weight * h / 6.0);
        }
    }

    /// Every corner after `time` seconds of flight without gravity.
    fn places(&self, time: f64) -> Vec<[f64; 4]> {
        let place = |k| {
            let x = corner(k, D);
            let mut out = [0.0; 4];
            for (axis, out) in out.iter_mut().enumerate().take(D) {
                *out = START[axis] + THROW[axis] * time + dot(&self.rotation[axis], &x);
            }
            out
        };
        (0..1 << D).map(place).collect()
    }
}

/// Checks a tumble without gravity against the textbook and against its own conserved momentum,
/// and times a step of both.
fn check_free_flight<M: Metric + Default, const D: usize>() {
    let mut body = Body::<M>::thrown(0.0);
    let mut textbook = Textbook::<D>::thrown();
    let (before, energy) = (body.momentum(), body.energy());
    let potential = |body: &Body<M>| {
        let heights = body.heights();
        MASS * GRAVITY * heights.iter().sum::<f64>() / heights.len() as f64
    };
    let kinetic = energy - potential(&body);
    let steps = 4 * RATE;
    for _ in 0..steps {
        body.step(STEP);
        textbook.step(STEP);
    }
    let theirs = textbook.places(steps as f64 * STEP);
    let gap = body
        .places()
        .iter()
        .zip(&theirs)
        .map(|(a, b)| length(&array::from_fn::<f64, 4, _>(|k| a[k] - b[k])))
        .fold(0.0, f64::max);
    assert!(
        gap < 1e-6,
        "after 4 s the algebra and the textbook disagree by {gap} on a corner in {D}D"
    );
    let change = (body.momentum() - &before)
        .coefficients()
        .iter()
        .fold(0.0, |m: f64, c| m.max(c.abs()));
    assert!(
        change < 1e-7,
        "a free {D}D body changed momentum by {change}"
    );
    let kinetic_change = (body.energy() - potential(&body) - kinetic).abs();
    assert!(
        kinetic_change < 1e-7 * kinetic,
        "a free {D}D body changed its kinetic energy by {kinetic_change}"
    );

    let micros = |step: &mut dyn FnMut()| {
        let rounds = (0..5).map(|_| {
            let start = Instant::now();
            for _ in 0..steps {
                step();
            }
            1e6 * start.elapsed().as_secs_f64() / steps as f64
        });
        rounds.fold(f64::INFINITY, f64::min)
    };
    let ours = micros(&mut || body.step(black_box(STEP)));
    let matrices = micros(&mut || textbook.step(black_box(STEP)));
    black_box((&body.pose, &textbook.rotation));
    println!(
        "    free tumble   4 s, corners within {gap:.0e} of the textbook's, momentum kept to \
         {change:.0e}"
    );
    println!("    one step      {ours:.2} µs, or {matrices:.2} µs with matrices, rotation only");
}

/// What a throw left behind, for the picture.
struct Throw {
    dim: usize,
    /// The corners at every step.
    path: Vec<Vec<[f64; 4]>>,
}

/// Throws the box and lets it bounce until it rests.
fn throw<M: Metric + Default>(seconds: usize) -> Throw {
    let mut body = Body::<M>::thrown(GRAVITY);
    let start = body.energy();
    let mut path = vec![body.places()];
    let mut landed = None;
    let mut rest = None;
    for step in 1..=seconds * RATE {
        body.step(STEP);
        body.collide();
        let heights = body.heights();
        let touching = heights.iter().filter(|h| **h < TOUCHING).count();
        if touching > 0 {
            landed.get_or_insert(step);
        }
        let fastest = body
            .corners
            .iter()
            .map(|x| length(&body.velocity(&body.rate, x)))
            .fold(0.0, f64::max);
        if fastest > 0.05 {
            rest = None;
        } else {
            rest.get_or_insert(step);
        }
        path.push(body.places());
    }
    let end = body.energy();
    assert!(
        end < start,
        "bouncing should lose energy, not take it from {start} to {end}"
    );
    let dim = body.space.dim;
    let weight = body.space.weight(&body.to_world(&body.corners[0])).abs();
    assert!(
        (weight - 1.0).abs() < 1e-6,
        "the pose should stay a rigid motion, not scale a point by {weight}"
    );
    let down = body.heights().iter().filter(|h| **h < TOUCHING).count();
    let at = |step: Option<usize>| step.map_or(f64::NAN, |step| step as f64 * STEP);
    println!(
        "    thrown        lands after {:.2} s, still after {:.2} s, on {down} of its {} corners",
        at(landed),
        at(rest),
        1 << dim,
    );
    assert!(
        rest.is_some(),
        "the {dim}D box is still moving after {seconds} s"
    );
    assert_eq!(
        down,
        1 << (dim - 1),
        "a {dim}D box at rest should lie on a whole side"
    );
    Throw { dim, path }
}

const BACKGROUND: Rgb = [0.012, 0.014, 0.022];
const FLOOR: Rgb = [0.10, 0.12, 0.17];
/// The colour of the edges along each axis.
const EDGES: [Rgb; 4] = [
    [0.95, 0.42, 0.10],
    [0.92, 0.88, 0.75],
    [0.10, 0.55, 0.75],
    [0.85, 0.15, 0.50],
];
/// Where a step along each axis goes on the picture. The last two are the oblique ones.
const OBLIQUE: [[f64; 2]; 4] = [[1.0, 0.0], [0.0, 1.0], [0.42, 0.30], [-0.36, 0.42]];

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<Rgb>,
}

impl Canvas {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![BACKGROUND; width * height],
        }
    }

    /// A round-ended line `radius` pixels thick on either side, blended in with `alpha`.
    fn line(&mut self, [a, b]: [[f64; 2]; 2], radius: f64, colour: Rgb, alpha: f32) {
        let margin = radius + 1.0;
        let low = |k: usize| (a[k].min(b[k]) - margin).max(0.0) as usize;
        let high = |k: usize, end: usize| ((a[k].max(b[k]) + margin).max(0.0) as usize).min(end);
        let d = [b[0] - a[0], b[1] - a[1]];
        let square = dot(&d, &d).max(1e-12);
        for y in low(1)..high(1, self.height) {
            for x in low(0)..high(0, self.width) {
                let p = [x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]];
                let t = (dot(&p, &d) / square).clamp(0.0, 1.0);
                let away = length(&[p[0] - t * d[0], p[1] - t * d[1]]);
                let cover = (radius + 0.5 - away).clamp(0.0, 1.0) as f32 * alpha;
                let pixel = &mut self.pixels[y * self.width + x];
                for (old, new) in pixel.iter_mut().zip(colour) {
                    *old += cover * (new - *old);
                }
            }
        }
    }
}

/// The pairs of corners of a d-dimensional box that differ on one axis, with that axis.
fn edges(dim: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..dim).flat_map(move |axis| {
        (0..1 << dim)
            .filter(move |k| k >> axis & 1 == 0)
            .map(move |k| (k, k | 1 << axis, axis))
    })
}

/// The steps of `count` moments, evenly spaced along the way the box's centre travels, the last
/// at rest.
fn moments(path: &[Vec<[f64; 4]>], count: usize) -> Vec<usize> {
    let centre = |corners: &[[f64; 4]]| -> [f64; 4] {
        let (first, opposite) = (corners[0], corners[corners.len() - 1]);
        array::from_fn(|k| 0.5 * (first[k] + opposite[k]))
    };
    let mut travelled = vec![0.0];
    for pair in path.windows(2) {
        let (a, b) = (centre(&pair[0]), centre(&pair[1]));
        let step: [f64; 4] = array::from_fn(|k| b[k] - a[k]);
        travelled.push(travelled[travelled.len() - 1] + length(&step));
    }
    let whole = travelled[travelled.len() - 1];
    let last = count - 1;
    (0..last)
        .map(|k| {
            let goal = whole * k as f64 / last as f64;
            travelled.partition_point(|t| *t < goal)
        })
        .chain([path.len() - 1])
        .collect()
}

/// Draws a throw up to step `now` into the panel that starts at column `left`: the floor, the
/// path of one corner, and the box at a few moments it has passed, brightest where it is.
fn draw(throw: &Throw, now: usize, canvas: &mut Canvas, left: f64, width: f64) {
    let shots = moments(&throw.path, 8);
    let bound = |axis: usize, pick: fn(f64, f64) -> f64| {
        let places = shots.iter().flat_map(|step| &throw.path[*step]);
        places.map(|x| x[axis]).fold(0.0, pick)
    };
    let floor: Vec<[f64; 4]> = (0..1 << throw.dim)
        .map(|k: usize| {
            array::from_fn(|axis| match (axis, k >> axis & 1) {
                (UP, _) => 0.0,
                (axis, _) if axis >= throw.dim => 0.0,
                (axis, 0) => bound(axis, f64::min) - 0.1,
                (axis, _) => bound(axis, f64::max) + 0.1,
            })
        })
        .collect();

    let flat = |x: &[f64; 4]| -> [f64; 2] {
        array::from_fn(|k| x.iter().zip(OBLIQUE).map(|(x, step)| x * step[k]).sum())
    };
    let drawn = || {
        let boxes = shots.iter().flat_map(|step| &throw.path[*step]);
        boxes.chain(&floor).map(flat)
    };
    let low: [f64; 2] = array::from_fn(|k| drawn().map(|p| p[k]).fold(f64::MAX, f64::min));
    let high: [f64; 2] = array::from_fn(|k| drawn().map(|p| p[k]).fold(f64::MIN, f64::max));
    let height = canvas.height as f64;
    let scale = (0.92 * width / (high[0] - low[0])).min(0.88 * height / (high[1] - low[1]));
    let middle: [f64; 2] = array::from_fn(|k| 0.5 * (low[k] + high[k]));
    let place = |x: &[f64; 4]| {
        let [right, up] = flat(x);
        [
            left + 0.5 * width + scale * (right - middle[0]),
            0.5 * height - scale * (up - middle[1]),
        ]
    };

    for (a, b, _) in edges(throw.dim).filter(|(_, _, axis)| *axis != UP) {
        canvas.line([place(&floor[a]), place(&floor[b])], 1.0, FLOOR, 1.0);
    }
    for pair in throw.path[..=now].windows(5).step_by(4) {
        let ends = [place(&pair[0][0]), place(&pair[4][0])];
        canvas.line(ends, 0.6, [0.5, 0.55, 0.65], 0.6);
    }
    let last = shots.len() - 1;
    let passed = shots.iter().enumerate().filter(|(_, step)| **step < now);
    let ghosts = passed.map(|(shot, step)| (*step, 0.2 + 0.35 * shot as f32 / last as f32, 1.3));
    for (step, alpha, radius) in ghosts.chain([(now, 1.0, 2.4)]) {
        let corners = &throw.path[step];
        for (a, b, axis) in edges(throw.dim) {
            let ends = [place(&corners[a]), place(&corners[b])];
            canvas.line(ends, radius, EDGES[axis], alpha);
        }
    }
}

/// Writes a 24-bit BMP, which every image viewer and browser opens.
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
    seconds: usize,
    width: usize,
    height: usize,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            frames: 1,
            seconds: 6,
            width: 1680,
            height: 560,
            out: "target/rigid_bodies.bmp".to_owned(),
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
                "--seconds" => options.seconds = positive(),
                "--width" => options.width = positive(),
                "--height" => options.height = positive(),
                "--frames" => options.frames = positive(),
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

fn main() {
    let options = Options::parse();
    println!("One engine, three signatures: a box thrown in 2D, 3D and 4D\n");
    let mut throws = Vec::new();
    println!("signature {}", Pga2::default());
    check_free_flight::<Pga2, 2>();
    throws.push(throw::<Pga2>(options.seconds));
    println!("signature {}", Pga3::default());
    check_free_flight::<Pga3, 3>();
    throws.push(throw::<Pga3>(options.seconds));
    println!("signature {}", Pga4::default());
    check_free_flight::<Pga4, 4>();
    throws.push(throw::<Pga4>(options.seconds));

    let panel = options.width as f64 / throws.len() as f64;
    for index in 0..options.frames {
        let mut canvas = Canvas::new(options.width, options.height);
        for (k, throw) in throws.iter().enumerate() {
            let now = (index + 1) * (throw.path.len() - 1) / options.frames;
            draw(throw, now, &mut canvas, k as f64 * panel, panel);
        }
        let path = frame_path(&options.out, index, options.frames);
        write_bmp(&path, &canvas)
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    }
    println!("\n{}: 2D, 3D and 4D, side by side", options.out);
}
