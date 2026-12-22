//! Where is the fuel? The tilting surface in an aircraft's tank, found from a few pressure
//! sensors, by joining points in four dimensions.
//!
//! A tank in flight has no level to read off a gauge. The fuel piles up against whatever the
//! aircraft is doing, and the telemetry is eight pressures, measured over that of the air in the
//! tank. But in fuel at rest in the aircraft
//! the pressure rises evenly along the felt gravity, so it is a linear function of the place,
//!
//! ```text
//! p = a x + b y + c z + d
//! ```
//!
//! and the surface is where it is zero. Four unknowns, so four sensors in the fuel are enough,
//! without knowing which way is down, how hard the aircraft pulls, or what the fuel weighs.
//!
//! The graph of that function is a flat 3D hyperplane in 4D space with axes x, y, z and p. In
//! projective geometric algebra, signature (4, 0, 1), here [`Pga4`]:
//!
//! * a reading is a point `(x, y, z, p)`;
//! * the field through four readings is their join, `a & b & c & d`;
//! * the surface is the field's meet with the hyperplane `p = 0`.
//!
//! That is the whole estimate, with no linear system. It also reports its own failures: four
//! sensors in one plane, such as all on the tank's floor, join to a hyperplane that stands
//! upright along p, whose p coefficient is zero, and which says nothing about the height.
//!
//! # Noise, and a sensor that sticks
//!
//! With more than four sensors in the fuel, join every four of them. A join's p coefficient is
//! the volume its sensors span, and the sum of all joins, each times its own p coefficient, is
//! exactly the least squares fit (Jacobi, 1841): the best estimate is a weighted sum of
//! hyperplanes. The example checks this against the normal equations.
//!
//! It makes a broken sensor easy to find. Leaving a sensor out of the fit is leaving out the
//! joins it is in, so every "what if this one is lying" costs a partial sum of joins that are
//! already there. Halfway through the flight one sensor sticks at its last value, and the example
//! finds which.
//!
//! # What this is not
//!
//! The flight, the noise and the tank are made up, and the fuel follows the aircraft with no
//! sloshing, so the surface is flat. Real fuel lags and makes waves, and a flat estimate is then
//! an average. The normal equations are also much faster than seventy joins, and leaving a sensor
//! out of them is not hard either. What the algebra gives is a derivation short enough to say in
//! a sentence, and at telemetry rates its cost does not matter.
//!
//! Run with `cargo run --release --example fuel_tank`, which writes `target/fuel_tank.bmp`: the
//! tank at six moments, with the estimated surface filled in blue and the true one outlined in
//! white, over the fuel quantity through the flight. Options: `--noise N` (the sensors' standard
//! error, in millimetres of fuel), `--seed N`, `--frames N` (the flight as N images, with the
//! aircraft beside its tank),
//! `--width N --height N` and `--out PATH`.

use std::f64::consts::TAU;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use std::{array, env, fs, io, thread};

use seagrass_math::{BladeIndex, Motor, Multivector, Pga3, Pga4};

type Value = Multivector<f64, Pga4>;
type Vec3 = [f64; 3];
type Rgb = [f32; 3];

/// The tank's length forward, width to the left, and height, in metres. The origin is the middle
/// of its floor.
const TANK: Vec3 = [2.4, 1.6, 0.8];
/// The sensors: the corners of the floor, and the walls part of the way up.
const SENSORS: [Vec3; 8] = [
    [1.1, 0.7, 0.0],
    [1.1, -0.7, 0.0],
    [-1.1, 0.7, 0.0],
    [-1.1, -0.7, 0.0],
    [1.2, 0.0, 0.25],
    [-1.2, 0.0, 0.25],
    [0.0, 0.8, 0.25],
    [0.0, -0.8, 0.25],
];
const COUNT: usize = SENSORS.len();
/// Telemetry samples per second, and the length of the flight in seconds.
const RATE: usize = 10;
const FLIGHT: usize = 240;
/// The fuel at the start and at the end, as a share of the tank.
const FUEL: [f64; 2] = [0.82, 0.50];
/// The sensor that sticks, and when, in seconds.
const STUCK: (usize, f64) = (6, 128.0);
/// A misfit is suspicious when it is this many times what the noise explains.
const SUSPICIOUS: f64 = 2.0;
/// Suspicious samples in a row before a sensor is taken for broken.
const PATIENCE: usize = 5;
/// Columns of fuel along and across the tank that a volume adds up.
const COLUMNS: usize = 40;

/// e4 is the pressure axis, and e5 the null vector of the projective model.
const PRESSURE: BladeIndex = BladeIndex::new(1 << 3);
const NULL: u32 = 1 << 4;
/// The blade e1234, the point at the origin.
const ORIGIN: u32 = NULL - 1;

fn value(blades: impl IntoIterator<Item = (BladeIndex, f64)>) -> Value {
    Value::from_blades(Pga4::default(), blades).expect("every blade is in the algebra")
}

/// The point in 4D of a sensor's place and what it reads.
fn reading([x, y, z]: Vec3, pressure: f64) -> Value {
    let along = [x, y, z, pressure].into_iter().enumerate().map(|(k, c)| {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        (BladeIndex::new((ORIGIN | NULL) ^ 1 << k), sign * c)
    });
    value(along.chain([(BladeIndex::new(ORIGIN), 1.0)]))
}

/// A pressure field `a x + b y + c z + d`, as the 4D hyperplane that is its graph:
/// `a e1 + b e2 + c e3 - e4 + d e5` and every multiple of it.
#[derive(Clone)]
struct Field(Value);

impl Field {
    /// The numbers a, b, c and d.
    fn numbers(&self) -> [f64; 4] {
        let scale = -1.0 / self.0.get(PRESSURE);
        [0, 1, 2, 4].map(|k| scale * self.0.get(BladeIndex::new(1 << k)))
    }

    fn pressure(&self, [x, y, z]: Vec3) -> f64 {
        let [a, b, c, d] = self.numbers();
        a * x + b * y + c * z + d
    }

    /// How high the surface is over a place on the floor.
    fn surface(&self, x: f64, y: f64) -> f64 {
        let [a, b, c, d] = self.numbers();
        -(a * x + b * y + d) / c
    }

    /// The fuel below the surface, as a share of the tank.
    fn fill(&self) -> f64 {
        let [a, b, c, d] = self.numbers();
        let middle = |k: usize, size: f64| size * ((k as f64 + 0.5) / COLUMNS as f64 - 0.5);
        let depths = (0..COLUMNS * COLUMNS).map(|k| {
            let (x, y) = (middle(k % COLUMNS, TANK[0]), middle(k / COLUMNS, TANK[1]));
            (-(a * x + b * y + d) / c).clamp(0.0, TANK[2]) / TANK[2]
        });
        depths.sum::<f64>() / (COLUMNS * COLUMNS) as f64
    }
}

/// The joins of every four of the sensors in the fuel, each with the sensors it is made of as a
/// bit set.
struct Joins(Vec<(u32, Value)>);

impl Joins {
    fn new(pressures: &[f64; COUNT], sensors: u32) -> Self {
        let points: Vec<(u32, Value)> = (0..COUNT)
            .filter(|k| sensors >> k & 1 == 1)
            .map(|k| (1 << k, reading(SENSORS[k], pressures[k])))
            .collect();
        let mut joins = vec![(0, None)];
        for (bit, point) in &points {
            let longer: Vec<(u32, Option<Value>)> = joins
                .iter()
                .filter(|(set, _): &&(u32, Option<Value>)| set.count_ones() < 4)
                .map(|(set, join)| {
                    let join = join.as_ref().map_or_else(|| point.clone(), |j| j & point);
                    (set | bit, Some(join))
                })
                .collect();
            joins.extend(longer);
        }
        let whole = joins.into_iter().filter(|(set, _)| set.count_ones() == 4);
        Self(whole.filter_map(|(set, join)| Some((set, join?))).collect())
    }

    /// The least squares field of the sensors not in `without`: the sum of their joins, each
    /// times its own p coefficient. `None` if they do not span the tank.
    fn fit(&self, without: u32) -> Option<Field> {
        let mut sum = Value::zero(Pga4::default());
        for (_, join) in self.0.iter().filter(|(set, _)| set & without == 0) {
            sum += join * join.get(PRESSURE);
        }
        (sum.get(PRESSURE).abs() > 1e-9).then_some(Field(sum))
    }
}

/// What one sample of telemetry says.
struct Estimate {
    field: Field,
    /// The sensors it was made from, as a bit set.
    used: u32,
}

/// The estimator: the noise to expect, and which sensors it has given up on.
struct Estimator {
    noise: f64,
    broken: u32,
    /// The sensor that last looked wrong, and for how many samples in a row.
    suspect: Option<(usize, usize)>,
}

impl Estimator {
    /// The root mean square of the misfit, with the four numbers a fit has free taken off.
    fn misfit(field: &Field, pressures: &[f64; COUNT], sensors: u32) -> f64 {
        let used = (0..COUNT).filter(|k| sensors >> k & 1 == 1);
        let sum: f64 = used
            .map(|k| (field.pressure(SENSORS[k]) - pressures[k]).powi(2))
            .sum();
        (sum / f64::from(sensors.count_ones().saturating_sub(4).max(1))).sqrt()
    }

    /// The field behind a sample. A sensor out of the fuel reads nothing, so only those well
    /// above the noise count. If the fit is worse than noise explains and one sensor's absence
    /// mends it, that sensor is left out, and after a few samples in a row, for good.
    fn estimate(&mut self, pressures: &[f64; COUNT]) -> Option<Estimate> {
        let wet = (0..COUNT)
            .filter(|k| pressures[*k] > 6.0 * self.noise + 1e-9)
            .fold(0, |set, k| set | 1 << k);
        let used = wet & !self.broken;
        let joins = Joins::new(pressures, used);
        let field = joins.fit(0)?;
        let allowed = SUSPICIOUS * self.noise + 1e-9;
        if used.count_ones() < 6 || Self::misfit(&field, pressures, used) < allowed {
            self.suspect = None;
            return Some(Estimate { field, used });
        }
        let without = (0..COUNT)
            .filter(|k| used >> k & 1 == 1)
            .filter_map(|k| {
                let field = joins.fit(1 << k)?;
                let misfit = Self::misfit(&field, pressures, used & !(1 << k));
                Some((misfit, k, field))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        let (_, k, field) = without;
        let seen = match self.suspect {
            Some((suspect, seen)) if suspect == k => seen + 1,
            _ => 1,
        };
        self.suspect = Some((k, seen));
        if seen >= PATIENCE {
            self.broken |= 1 << k;
        }
        Some(Estimate {
            field,
            used: used & !(1 << k),
        })
    }
}

/// Least squares the usual way: the 4 × 4 normal equations, by elimination.
fn normal_equations(pressures: &[f64; COUNT], sensors: u32) -> [f64; 4] {
    let mut rows = [[0.0; 5]; 4];
    for k in (0..COUNT).filter(|k| sensors >> k & 1 == 1) {
        let [x, y, z] = SENSORS[k];
        let terms = [x, y, z, 1.0, pressures[k]];
        for (row, a) in rows.iter_mut().zip(terms) {
            for (entry, b) in row.iter_mut().zip(terms) {
                *entry += a * b;
            }
        }
    }
    for column in 0..4 {
        let pivot = (column..4)
            .max_by(|a, b| rows[*a][column].abs().total_cmp(&rows[*b][column].abs()))
            .expect("a column has rows");
        rows.swap(column, pivot);
        let from = rows[column];
        for (_, row) in rows.iter_mut().enumerate().filter(|(k, _)| *k != column) {
            let share = row[column] / from[column];
            for (entry, from) in row.iter_mut().zip(from) {
                *entry -= share * from;
            }
        }
    }
    array::from_fn(|k| rows[k][4] / rows[k][k])
}

/// A part of the flight: its name, when it is in full swing, and the felt gravity then, in g:
/// forward, left and up. The rest is for the animation, in degrees: how far the nose is up and
/// the right wing down, and how fast the heading turns left, per second.
struct Phase {
    name: &'static str,
    time: f64,
    felt: Vec3,
    pitch: f64,
    bank: f64,
    turn: f64,
}

const PHASES: [Phase; 6] = [
    Phase {
        name: "take-off roll",
        time: 15.0,
        felt: [-0.28, 0.0, -1.0],
        pitch: 0.0,
        bank: 0.0,
        turn: 0.0,
    },
    Phase {
        name: "climb",
        time: 50.0,
        felt: [-0.21, 0.0, -0.98],
        pitch: 12.0,
        bank: 0.0,
        turn: 0.0,
    },
    Phase {
        name: "clean 45° turn",
        time: 90.0,
        felt: [-0.04, 0.0, -1.41],
        pitch: 2.3,
        bank: 45.0,
        turn: -2.2,
    },
    Phase {
        name: "sideslip",
        time: 140.0,
        felt: [-0.04, 0.24, -0.98],
        pitch: 2.3,
        bank: -14.0,
        turn: 0.0,
    },
    Phase {
        name: "descent",
        time: 180.0,
        felt: [0.10, -0.03, -0.99],
        pitch: -5.7,
        bank: 1.7,
        turn: 0.0,
    },
    Phase {
        name: "braking",
        time: 225.0,
        felt: [0.30, 0.04, -1.0],
        pitch: 0.0,
        bank: 0.0,
        turn: 0.0,
    },
];

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The phases before and after a time, and how far the flight has gone from one to the other.
fn phases_around(time: f64) -> (&'static Phase, &'static Phase, f64) {
    let next = PHASES.partition_point(|phase| phase.time < time);
    let (from, to) = (
        &PHASES[next.saturating_sub(1)],
        &PHASES[next.min(PHASES.len() - 1)],
    );
    let gap = (to.time - from.time).max(1.0);
    (from, to, smooth(1.6 * (time - from.time) / gap - 0.3))
}

/// The felt gravity at a time: each phase in turn, with a little turbulence.
fn felt_gravity(time: f64) -> Vec3 {
    let (from, to, t) = phases_around(time);
    array::from_fn(|k| {
        let bump = 0.012 * (TAU * time / (3.1 + k as f64)).sin();
        from.felt[k] + t * (to.felt[k] - from.felt[k]) + bump
    })
}

/// The true field at a time, in metres of fuel at 1 g: pressure rises along the felt gravity, and
/// the surface is where the tank holds the fuel that is left.
fn true_field(time: f64) -> Field {
    let [a, b, c] = felt_gravity(time);
    let fuel = FUEL[0] + (FUEL[1] - FUEL[0]) * time / FLIGHT as f64;
    let field = |d: f64| {
        let blades = [a, b, c, -1.0, d].into_iter().enumerate();
        Field(value(blades.map(|(k, n)| (BladeIndex::new(1 << k), n))))
    };
    let (mut low, mut high) = (-3.0, 5.0);
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if field(middle).fill() < fuel {
            low = middle;
        } else {
            high = middle;
        }
    }
    field(0.5 * (low + high))
}

/// A small deterministic random number generator (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A sample of the normal distribution with standard deviation 1.
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.next()).ln()).sqrt() * (TAU * self.next()).cos()
    }
}

/// One sample of the flight: what was true, what the sensors said, and what came of it.
struct Sample {
    time: f64,
    truth: Field,
    estimate: Estimate,
}

impl Sample {
    /// The largest error of the estimated surface over the corners of the tank, in metres,
    /// where the true surface is inside the tank.
    fn error(&self) -> f64 {
        let places = [-0.5, 0.0, 0.5].map(|x| [-0.5, 0.0, 0.5].map(|y| [x * TANK[0], y * TANK[1]]));
        let inside = places
            .into_iter()
            .flatten()
            .map(|[x, y]| (self.truth.surface(x, y), self.estimate.field.surface(x, y)))
            .filter(|(truth, _)| (0.0..=TANK[2]).contains(truth));
        inside.fold(0.0, |m, (a, b)| m.max((a - b).abs()))
    }
}

/// Checks the claims of the module's description without noise.
fn check() {
    let truth = true_field(100.0);
    let pressures = SENSORS.map(|place| truth.pressure(place));
    assert!(
        pressures.iter().all(|p| *p > 0.0),
        "the turn should leave every sensor in the fuel"
    );
    let join = |sensors: [usize; 4]| {
        let [a, b, c, d] = sensors.map(|k| reading(SENSORS[k], pressures[k]));
        &a & &b & &c & &d
    };
    let field = Field(join([0, 1, 2, 5]));
    for (ours, theirs) in field.numbers().iter().zip(truth.numbers()) {
        assert!(
            (ours - theirs).abs() < 1e-12,
            "four exact readings should give the field, not {ours} for {theirs}"
        );
    }
    let floor = join([0, 1, 2, 3]);
    assert!(
        floor.get(PRESSURE).abs() < 1e-12,
        "sensors that lie in a plane should not fix the pressure off it"
    );
    let mut random = Random(7);
    let noisy = pressures.map(|p| p + 0.02 * random.normal());
    for sensors in [0xff, 0x7f, 0xf6, 0x75] {
        let fit = Joins::new(&noisy, sensors).fit(0);
        let ours = fit.expect("these sensors span the tank").numbers();
        for (ours, theirs) in ours.iter().zip(normal_equations(&noisy, sensors)) {
            assert!(
                (ours - theirs).abs() < 1e-12,
                "the weighted joins should be the least squares fit: {ours} is not {theirs}"
            );
        }
    }
}

/// Checks that the aircraft of the animation leans the way its fuel feels. In the phases without
/// acceleration the felt gravity is the real one, seen from the aircraft; in the clean turn it is
/// the real one over the cosine of the bank, straight through the floor.
fn check_attitudes() {
    for phase in PHASES
        .iter()
        .filter(|phase| ["climb", "sideslip", "descent"].contains(&phase.name))
    {
        let lean = lean(phase.pitch.to_radians(), phase.bank.to_radians());
        let seen = moved(&lean.reversed(), [0.0, 0.0, -1.0]);
        let gap = minus(seen, phase.felt);
        assert!(
            dot(gap, gap).sqrt() < 0.02,
            "in the {} the aircraft sees gravity along {seen:?}, not {:?}",
            phase.name,
            phase.felt
        );
    }
    for phase in PHASES.iter().filter(|phase| phase.turn != 0.0) {
        let load = 1.0 / phase.bank.to_radians().cos();
        assert!(
            (load + phase.felt[2]).abs() < 0.02 && phase.felt[1] == 0.0,
            "a clean turn banked {}° pulls {load} g through the floor",
            phase.bank
        );
    }
}

/// Flies the whole profile, giving the estimator nothing but the pressures.
fn fly(noise: f64, seed: u64) -> (Vec<Sample>, Estimator, Option<f64>, [Duration; 2]) {
    let mut random = Random(seed);
    let mut estimator = Estimator {
        noise,
        broken: 0,
        suspect: None,
    };
    let (stuck, since) = STUCK;
    let mut held = None;
    let mut found = None;
    let mut spent = [Duration::ZERO; 2];
    let samples = (0..=FLIGHT * RATE).map(|k| {
        let time = k as f64 / RATE as f64;
        let truth = true_field(time);
        let mut pressures =
            SENSORS.map(|place| truth.pressure(place).max(0.0) + noise * random.normal());
        if time >= since {
            pressures[stuck] = *held.get_or_insert(pressures[stuck]);
        }
        let start = Instant::now();
        let estimate = estimator
            .estimate(&pressures)
            .unwrap_or_else(|| panic!("too few sensors in the fuel after {time} s"));
        spent[0] += start.elapsed();
        let start = Instant::now();
        black_box(normal_equations(&pressures, estimate.used));
        spent[1] += start.elapsed();
        if estimator.broken != 0 {
            found.get_or_insert(time);
        }
        Sample {
            time,
            truth,
            estimate,
        }
    });
    let samples = samples.collect();
    (samples, estimator, found, spent)
}

const BACKGROUND: Rgb = [0.012, 0.014, 0.022];
const FRAME: Rgb = [0.22, 0.26, 0.34];
const SURFACE: Rgb = [0.03, 0.32, 0.62];
const TRUTH: Rgb = [0.95, 0.97, 1.0];
const WET: Rgb = [0.15, 0.85, 0.55];
const DRY: Rgb = [0.35, 0.37, 0.42];
const BROKEN: Rgb = [1.0, 0.12, 0.08];

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<Rgb>,
}

impl Canvas {
    fn blend(&mut self, x: usize, y: usize, colour: Rgb, alpha: f32) {
        for (old, new) in self.pixels[y * self.width + x].iter_mut().zip(colour) {
            *old += alpha * (new - *old);
        }
    }

    /// A round-ended line `radius` pixels thick on either side.
    fn line(&mut self, [a, b]: [[f64; 2]; 2], radius: f64, colour: Rgb) {
        let margin = radius + 1.0;
        let low = |k: usize| (a[k].min(b[k]) - margin).max(0.0) as usize;
        let high = |k: usize, end: usize| ((a[k].max(b[k]) + margin).max(0.0) as usize).min(end);
        let d = [b[0] - a[0], b[1] - a[1]];
        let square = (d[0] * d[0] + d[1] * d[1]).max(1e-12);
        for y in low(1)..high(1, self.height) {
            for x in low(0)..high(0, self.width) {
                let p = [x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]];
                let t = ((p[0] * d[0] + p[1] * d[1]) / square).clamp(0.0, 1.0);
                let away = (p[0] - t * d[0]).hypot(p[1] - t * d[1]);
                self.blend(x, y, colour, (radius + 0.5 - away).clamp(0.0, 1.0) as f32);
            }
        }
    }

    /// Fills a polygon, given its corners in order.
    fn polygon(&mut self, corners: &[[f64; 2]], colour: Rgb, alpha: f32) {
        for (x, y) in self.inside(corners) {
            self.blend(x, y, colour, alpha);
        }
    }

    /// The pixels in a polygon, given its corners in order.
    fn inside(&self, corners: &[[f64; 2]]) -> Vec<(usize, usize)> {
        let mut pixels = Vec::new();
        let sides = || corners.iter().zip(corners.iter().cycle().skip(1));
        for y in 0..self.height {
            let row = y as f64 + 0.5;
            let mut crossings: Vec<f64> = sides()
                .filter(|(a, b)| (a[1] <= row) != (b[1] <= row))
                .map(|(a, b)| a[0] + (row - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
                .collect();
            crossings.sort_by(f64::total_cmp);
            for span in crossings.chunks_exact(2) {
                let end = (span[1].max(0.0) as usize).min(self.width);
                pixels.extend((span[0].max(0.0) as usize..end).map(|x| (x, y)));
            }
        }
        pixels
    }
}

/// The tank's corners: bit k of a corner's number picks the side on axis k.
fn tank_corner(k: usize) -> Vec3 {
    let side = |axis: usize| (k >> axis & 1) as f64;
    [
        TANK[0] * (side(0) - 0.5),
        TANK[1] * (side(1) - 0.5),
        TANK[2] * side(2),
    ]
}

/// The tank's edges, as pairs of corners.
fn tank_edges() -> impl Iterator<Item = [Vec3; 2]> {
    (0..3).flat_map(|axis| {
        (0..8)
            .filter(move |k| k >> axis & 1 == 0)
            .map(move |k| [tank_corner(k), tank_corner(k | 1 << axis)])
    })
}

/// The corners of the surface where it cuts the tank's edges, in order around their middle.
fn outline(field: &Field) -> Vec<Vec3> {
    let mut cuts: Vec<Vec3> = tank_edges()
        .filter_map(|[a, b]| {
            let (p, q) = (field.pressure(a), field.pressure(b));
            let t = p / (p - q);
            ((p < 0.0) != (q < 0.0)).then(|| array::from_fn(|k| a[k] + t * (b[k] - a[k])))
        })
        .collect();
    let count = cuts.len().max(1) as f64;
    let middle: [f64; 2] = array::from_fn(|k| cuts.iter().map(|c| c[k]).sum::<f64>() / count);
    let angle = |c: &Vec3| (c[1] - middle[1]).atan2(c[0] - middle[0]);
    cuts.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    cuts
}

/// The tank's four walls and its floor, each as corners in order.
const WALLS: [[usize; 4]; 5] = [
    [0, 1, 5, 4],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
    [2, 3, 7, 6],
    [0, 1, 3, 2],
];

/// The part of a wall that is in the fuel, as places on the picture.
fn wetted(wall: [usize; 4], field: &Field, place: impl Fn(Vec3) -> [f64; 2]) -> Vec<[f64; 2]> {
    let corners = wall.map(tank_corner);
    let mut wet = Vec::new();
    for (a, b) in corners.iter().zip(corners.iter().cycle().skip(1)) {
        let (p, q) = (field.pressure(*a), field.pressure(*b));
        if p >= 0.0 {
            wet.push(place(*a));
        }
        if (p < 0.0) != (q < 0.0) {
            let t = p / (p - q);
            wet.push(place(array::from_fn(|k| a[k] + t * (b[k] - a[k]))));
        }
    }
    wet
}

/// Draws the tank at one moment, centred at `at`.
fn draw_tank(canvas: &mut Canvas, sample: &Sample, broken: u32, at: [f64; 2], scale: f64) {
    let place = |[x, y, z]: Vec3| {
        [
            at[0] + scale * (0.86 * x - 0.52 * y),
            at[1] - scale * (z - 0.5 * TANK[2]) - scale * (0.26 * x + 0.34 * y),
        ]
    };
    let field = &sample.estimate.field;
    let surface: Vec<[f64; 2]> = outline(field).into_iter().map(place).collect();
    for wall in WALLS {
        canvas.polygon(&wetted(wall, field, place), SURFACE, 0.16);
    }
    canvas.polygon(&surface, SURFACE.map(|c| 1.5 * c), 0.55);
    for [a, b] in tank_edges() {
        canvas.line([place(a), place(b)], 0.8, FRAME);
    }
    let truth: Vec<[f64; 2]> = outline(&sample.truth).into_iter().map(place).collect();
    for (a, b) in truth.iter().zip(truth.iter().cycle().skip(1)) {
        canvas.line([*a, *b], 1.0, TRUTH);
    }
    for (k, sensor) in SENSORS.into_iter().enumerate() {
        let colour = if broken >> k & 1 == 1 {
            BROKEN
        } else if sample.estimate.used >> k & 1 == 1 {
            WET
        } else {
            DRY
        };
        canvas.line([place(sensor); 2], 0.022 * scale + 1.0, colour);
    }
}

/// Draws the tank as it is at sample `now` of the flight, or at each of the [`PHASES`] if there is
/// none, over the fuel quantity up to then.
fn draw(
    flight: &[Sample],
    now: Option<usize>,
    (broken, found): (u32, f64),
    options: &Options,
) -> Canvas {
    let (width, height) = (options.width, options.height);
    let mut canvas = Canvas {
        width,
        height,
        pixels: vec![BACKGROUND; width * height],
    };
    let (w, h) = (width as f64, height as f64);
    let known = |sample: &Sample| if sample.time >= found { broken } else { 0 };
    if let Some(now) = now {
        let sample = &flight[now];
        let scale = (0.5 * w / 3.3).min(0.62 * h / 1.9);
        let at = [0.75 * w, 0.43 * h];
        draw_tank(&mut canvas, sample, known(sample), at, scale);
    } else {
        let scale = (w / 3.0 / 3.3).min(0.38 * h / 1.9);
        for (k, phase) in PHASES.iter().enumerate() {
            let sample = &flight[(phase.time * RATE as f64) as usize];
            let column = (k % 3) as f64;
            let at = [w * (column + 0.5) / 3.0, h * [0.2, 0.58][k / 3]];
            draw_tank(&mut canvas, sample, known(sample), at, scale);
        }
    }
    let flown = &flight[..=now.unwrap_or(flight.len() - 1)];

    let place = |time: f64, fill: f64| {
        let along = time / FLIGHT as f64;
        let up = (fill - 0.45) / 0.4;
        [w * (0.04 + 0.92 * along), h * (0.97 - 0.17 * up)]
    };
    let end = FLIGHT as f64;
    canvas.line([place(0.0, 0.45), place(end, 0.45)], 0.7, FRAME);
    for phase in &PHASES {
        canvas.line(
            [place(phase.time, 0.45), place(phase.time, 0.47)],
            0.9,
            TRUTH,
        );
    }
    if flown[flown.len() - 1].time >= STUCK.1 {
        canvas.line([place(STUCK.1, 0.45), place(STUCK.1, 0.85)], 0.7, BROKEN);
    }
    for pair in flown.windows(2) {
        let ends =
            |of: fn(&Sample) -> &Field| [0, 1].map(|k| place(pair[k].time, of(&pair[k]).fill()));
        canvas.line(ends(|s| &s.estimate.field), 1.6, SURFACE.map(|c| 1.5 * c));
        canvas.line(ends(|s| &s.truth), 0.4, TRUTH);
    }
    canvas
}

/// How the aircraft sits in the world at one moment, for the animation.
struct Attitude {
    /// From the aircraft's axes to the world's.
    pose: Motor<f64, Pga3>,
    /// The place on the ground below, and the height above it.
    place: Vec3,
    heading: f64,
}

/// The aircraft at every sample. The angles are those of the [`PHASES`], but the speed and the
/// height are far smaller than real ones, so that the ground stays in sight.
fn attitudes() -> Vec<Attitude> {
    let step = 1.0 / RATE as f64;
    let ([mut x, mut y], mut heading) = ([0.0; 2], 0.0_f64);
    let samples = (0..=FLIGHT * RATE).map(|k| {
        let time = k as f64 * step;
        let (from, to, t) = phases_around(time);
        let between = |a: f64, b: f64| (a + t * (b - a)).to_radians();
        let speed = 18.0 * (smooth(time / 30.0) - smooth((time - 206.0) / 34.0));
        heading += step * between(from.turn, to.turn);
        x += step * speed * heading.cos();
        y += step * speed * heading.sin();
        let climbed = smooth((time - 28.0) / 47.0) - smooth((time - 160.0) / 46.0);
        let place = [x, y, 1.7 + 34.0 * climbed];
        let pose = Motor::new_translation_motor(place[0], place[1], place[2])
            * Motor::new_rotation_motor(0.0, 0.0, heading)
            * lean(between(from.pitch, to.pitch), between(from.bank, to.bank));
        Attitude {
            pose,
            place,
            heading,
        }
    });
    samples.collect()
}

/// The turn that lifts the nose by `pitch` and lowers the right wing by `bank`.
fn lean(pitch: f64, bank: f64) -> Motor<f64, Pga3> {
    Motor::new_rotation_motor(0.0, -pitch, 0.0) * Motor::new_rotation_motor(bank, 0.0, 0.0)
}

/// Where a motor takes the point `x`.
fn moved(motor: &Motor<f64, Pga3>, [x, y, z]: Vec3) -> Vec3 {
    let point = motor.apply(&Multivector::<f64, Pga3>::new_point(x, y, z));
    let weight = point.get(BladeIndex::E123);
    [
        -point.get(BladeIndex::E234) / weight,
        point.get(BladeIndex::E134) / weight,
        -point.get(BladeIndex::E124) / weight,
    ]
}

fn minus(a: Vec3, b: Vec3) -> Vec3 {
    array::from_fn(|k| a[k] - b[k])
}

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
    let size = dot(a, a).sqrt().max(1e-12);
    a.map(|c| c / size)
}

type Face = (Vec<Vec3>, Rgb);

const PAINT: Rgb = [0.72, 0.76, 0.82];
const WING: Rgb = [0.50, 0.56, 0.66];
const ACCENT: Rgb = [0.95, 0.36, 0.06];

/// A round body along x through `(x, radius, height)` stations, `side` to the left of the middle.
fn tube(stations: &[Vec3], side: f64, colour: Rgb) -> Vec<Face> {
    const SIDES: usize = 14;
    let ring = |[x, radius, height]: Vec3, k: usize| {
        let (sin, cos) = (TAU * k as f64 / SIDES as f64).sin_cos();
        [x, side + radius * cos, height + radius * sin]
    };
    let faces = stations.windows(2).flat_map(|pair| {
        let (a, b) = (pair[0], pair[1]);
        (0..SIDES).map(move |k| {
            let corners = vec![ring(a, k), ring(a, k + 1), ring(b, k + 1), ring(b, k)];
            (corners, colour)
        })
    });
    faces.collect()
}

/// A flat surface from the edge `root` to the edge `tip`.
fn blade_surface(root: [Vec3; 2], tip: [Vec3; 2], colour: Rgb) -> Face {
    (vec![root[0], root[1], tip[1], tip[0]], colour)
}

/// The aircraft in its own axes: x forward, y left and z up, in metres.
fn aircraft() -> Vec<Face> {
    let mut faces = tube(
        &[
            [5.4, 0.05, -0.15],
            [5.0, 0.42, -0.10],
            [4.2, 0.78, 0.0],
            [3.0, 1.0, 0.0],
            [-1.8, 1.0, 0.0],
            [-4.2, 0.52, 0.32],
            [-5.6, 0.12, 0.55],
        ],
        0.0,
        PAINT,
    );
    for side in [-1.0, 1.0] {
        let wing = [[1.5, 0.8 * side, -0.45], [-0.9, 0.8 * side, -0.45]];
        let wing_tip = [[-0.9, 6.2 * side, 0.15], [-1.8, 6.2 * side, 0.15]];
        faces.push(blade_surface(wing, wing_tip, WING));
        let tail = [[-4.1, 0.2 * side, 0.5], [-5.3, 0.2 * side, 0.5]];
        let tail_tip = [[-5.0, 2.3 * side, 0.65], [-5.7, 2.3 * side, 0.65]];
        faces.push(blade_surface(tail, tail_tip, WING));
        let engine = [
            [1.5, 0.34, -0.85],
            [1.1, 0.42, -0.85],
            [0.0, 0.38, -0.85],
            [-0.6, 0.2, -0.85],
        ];
        faces.extend(tube(&engine, 2.3 * side, ACCENT));
    }
    let fin = [[-3.6, 0.0, 0.6], [-5.4, 0.0, 0.6]];
    let fin_tip = [[-5.2, 0.0, 2.6], [-6.0, 0.0, 2.6]];
    faces.push(blade_surface(fin, fin_tip, ACCENT));
    faces
}

/// A camera beside the aircraft that turns with its heading, looking at it from the side the
/// drawing of the tank is seen from.
struct Chase {
    eye: Vec3,
    /// Right, up and forward.
    axes: [Vec3; 3],
    scale: f64,
    middle: [f64; 2],
}

impl Chase {
    fn new(attitude: &Attitude, width: usize, height: usize) -> Self {
        let (sin, cos) = attitude.heading.sin_cos();
        let [back, right, up] = [9.0, 14.0, 5.0];
        let away = [-back * cos + right * sin, -back * sin - right * cos, up];
        let forward = unit(away.map(|c| -c));
        let across = unit(cross(forward, [0.0, 0.0, 1.0]));
        Self {
            eye: array::from_fn(|k| attitude.place[k] + away[k]),
            axes: [across, cross(across, forward), forward],
            scale: 1.05 * width as f64,
            middle: [0.5 * width as f64, 0.5 * height as f64],
        }
    }

    fn see(&self, x: Vec3) -> [f64; 2] {
        let [right, up, forward] = self.axes.map(|axis| dot(axis, minus(x, self.eye)));
        let zoom = self.scale / forward.max(0.1);
        [self.middle[0] + zoom * right, self.middle[1] - zoom * up]
    }

    /// The direction a pixel looks in, one long along the middle of the view.
    fn look(&self, x: usize, y: usize) -> Vec3 {
        let right = (x as f64 + 0.5 - self.middle[0]) / self.scale;
        let up = (self.middle[1] - y as f64 - 0.5) / self.scale;
        let [a, b, c] = self.axes;
        array::from_fn(|k| c[k] + right * a[k] + up * b[k])
    }
}

const SKY: [Rgb; 2] = [[0.16, 0.27, 0.42], [0.035, 0.07, 0.15]];
const FIELDS: [Rgb; 4] = [
    [0.030, 0.075, 0.040],
    [0.050, 0.095, 0.040],
    [0.075, 0.090, 0.035],
    [0.025, 0.060, 0.045],
];
const ASPHALT: Rgb = [0.045, 0.048, 0.055];

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    array::from_fn(|k| a[k] + t as f32 * (b[k] - a[k]))
}

/// A runway along the ground, from one place toward a heading, starting and ending so many
/// metres from it.
struct Runway {
    place: Vec3,
    heading: f64,
    span: [f64; 2],
}

impl Runway {
    /// The colour of the runway at a place on the ground, if it is on it.
    fn colour(&self, x: f64, y: f64) -> Option<Rgb> {
        let (sin, cos) = self.heading.sin_cos();
        let (dx, dy) = (x - self.place[0], y - self.place[1]);
        let (along, across) = (dx * cos + dy * sin, dy * cos - dx * sin);
        if across.abs() > 7.0 || along < self.span[0] || along > self.span[1] {
            return None;
        }
        let dash = across.abs() < 0.22 && along.rem_euclid(12.0) < 6.0;
        let edge = (6.2..6.5).contains(&across.abs());
        Some(if dash || edge { TRUTH } else { ASPHALT })
    }
}

/// The colour of the ground: a patchwork of fields.
fn ground(x: f64, y: f64, runways: &[Runway; 2]) -> Rgb {
    if let Some(colour) = runways.iter().find_map(|runway| runway.colour(x, y)) {
        return colour;
    }
    let (column, row) = ((x / 34.0).floor(), (y / 26.0).floor());
    let mut seed = Random((column as i64 as u64) << 32 ^ (row as i64 as u64 & 0xffff_ffff));
    FIELDS[(seed.next() * FIELDS.len() as f64) as usize]
}

/// Draws the aircraft over the ground, with the tank and the estimated fuel seen through it.
fn draw_aircraft(attitude: &Attitude, runways: &[Runway; 2], field: &Field, canvas: &mut Canvas) {
    let (width, height) = (canvas.width, canvas.height);
    let camera = Chase::new(attitude, width, height);
    for (k, pixel) in canvas.pixels.iter_mut().enumerate() {
        let look = camera.look(k % width, k / width);
        *pixel = if look[2] < -1e-3 {
            let far = -camera.eye[2] / look[2];
            let (x, y) = (camera.eye[0] + far * look[0], camera.eye[1] + far * look[1]);
            mix(SKY[0], ground(x, y, runways), (-far / 260.0).exp())
        } else {
            mix(SKY[0], SKY[1], (3.0 * look[2]).clamp(0.0, 1.0))
        };
    }

    let body: Vec<Face> = aircraft()
        .into_iter()
        .map(|(corners, colour)| {
            let corners = corners.into_iter().map(|x| moved(&attitude.pose, x));
            (corners.collect(), colour)
        })
        .collect();
    let flat =
        |corners: &[Vec3]| -> Vec<[f64; 2]> { corners.iter().map(|x| camera.see(*x)).collect() };
    for (corners, _) in &body {
        let shadow: Vec<Vec3> = corners.iter().map(|[x, y, _]| [*x, *y, 0.0]).collect();
        canvas.polygon(&flat(&shadow), [0.012, 0.02, 0.016], 1.0);
    }

    let mut nearest = vec![0.0; canvas.pixels.len()];
    let sun = unit([0.2, -0.45, 0.85]);
    for (corners, colour) in &body {
        let normal = unit(cross(
            minus(corners[2], corners[0]),
            minus(corners[3], corners[1]),
        ));
        let toward = dot(normal, minus(camera.eye, corners[0])).signum();
        let light = 0.28 + 0.72 * (toward * dot(normal, sun)).max(0.0);
        let colour = colour.map(|c| c * light as f32);
        let depth = dot(normal, minus(corners[0], camera.eye));
        for (x, y) in canvas.inside(&flat(corners)) {
            let nearness = dot(normal, camera.look(x, y)) / depth;
            if nearness > nearest[y * width + x] {
                nearest[y * width + x] = nearness;
                canvas.blend(x, y, colour, 1.0);
            }
        }
    }

    let place = |[x, y, z]: Vec3| camera.see(moved(&attitude.pose, [x + 0.3, y, z - 0.45]));
    let tank: Vec<[Vec3; 2]> = tank_edges().collect();
    for wall in WALLS {
        canvas.polygon(&wetted(wall, field, place), SURFACE, 0.35);
    }
    let surface: Vec<[f64; 2]> = outline(field).into_iter().map(place).collect();
    canvas.polygon(&surface, SURFACE.map(|c| 1.6 * c), 0.85);
    for [a, b] in tank {
        canvas.line([place(a), place(b)], 1.2, BACKGROUND);
    }
    for (a, b) in surface.iter().zip(surface.iter().cycle().skip(1)) {
        canvas.line([*a, *b], 1.6, TRUTH);
    }
}

/// One image of the animation: the aircraft on the left, and its tank on the right.
fn draw_moment(
    flight: &[Sample],
    now: usize,
    path: &[Attitude],
    verdict: (u32, f64),
    options: &Options,
) -> Canvas {
    const FINER: usize = 2;
    let mut canvas = draw(flight, Some(now), verdict, options);
    let (width, height) = (options.width / 2, options.height * 3 / 4);
    let mut view = Canvas {
        width: FINER * width,
        height: FINER * height,
        pixels: vec![BACKGROUND; FINER * FINER * width * height],
    };
    let (first, last) = (&path[0], &path[path.len() - 1]);
    let runways = [(first, [-60.0, 480.0]), (last, [-420.0, 160.0])].map(|(at, span)| Runway {
        place: at.place,
        heading: at.heading,
        span,
    });
    draw_aircraft(&path[now], &runways, &flight[now].estimate.field, &mut view);
    let share = 1.0 / (FINER * FINER) as f32;
    for (k, pixel) in view.pixels.iter().enumerate() {
        let (x, y) = (k % view.width / FINER, k / view.width / FINER);
        let out = &mut canvas.pixels[y * options.width + x];
        if (k % view.width).is_multiple_of(FINER) && (k / view.width).is_multiple_of(FINER) {
            *out = [0.0; 3];
        }
        for (out, c) in out.iter_mut().zip(pixel) {
            *out += share * c;
        }
    }
    canvas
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
    noise: f64,
    seed: u64,
    width: usize,
    height: usize,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            frames: 1,
            noise: 0.004,
            seed: 1,
            width: 1500,
            height: 900,
            out: "target/fuel_tank.bmp".to_owned(),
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
                "--noise" => options.noise = 1e-3 * positive() as f64,
                "--seed" => options.seed = positive() as u64,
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
    check();
    check_attitudes();
    println!(
        "The fuel surface from {COUNT} pressures, each good to {:.0} mm of fuel\n",
        1e3 * options.noise
    );
    let (flight, estimator, found, [joins, equations]) = fly(options.noise, options.seed);

    println!("                 time   true fuel   estimate   surface off by   sensors used");
    for phase in &PHASES {
        let sample = &flight[(phase.time * RATE as f64) as usize];
        println!(
            "{:<15}{:>4.0} s   {:>7.1} %  {:>7.1} %   {:>11.1} mm   {:>12}",
            phase.name,
            sample.time,
            100.0 * sample.truth.fill(),
            100.0 * sample.estimate.field.fill(),
            1e3 * sample.error(),
            sample.estimate.used.count_ones()
        );
    }

    let count = flight.len() as f64;
    let square =
        |f: fn(&Sample) -> f64| (flight.iter().map(|s| f(s).powi(2)).sum::<f64>() / count).sqrt();
    let fuel = square(|s| s.truth.fill() - s.estimate.field.fill());
    let surface = square(Sample::error);
    println!(
        "\nOver {} samples the fuel is off by {:.2} % of the tank and the worst place on the \
         surface by {:.1} mm (root mean square)",
        flight.len(),
        100.0 * fuel,
        1e3 * surface
    );
    let (stuck, since) = STUCK;
    let found_at = found.expect("the stuck sensor should be found");
    println!(
        "Sensor {} stuck at {since:.0} s; the estimator gave up on it at {found_at:.1} s",
        stuck + 1
    );
    assert_eq!(
        estimator.broken,
        1 << stuck,
        "only the stuck sensor should be taken for broken"
    );
    println!(
        "{:.1} µs per sample, joins and search for liars; one fit by the normal equations takes \
         {:.2} µs",
        1e6 * joins.as_secs_f64() / count,
        1e6 * equations.as_secs_f64() / count
    );

    let verdict = (estimator.broken, found_at);
    let save = |index: usize, canvas: &Canvas| {
        let path = frame_path(&options.out, index, options.frames);
        write_bmp(&path, canvas)
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    };
    if options.frames == 1 {
        save(0, &draw(&flight, None, verdict, &options));
    } else {
        let path = attitudes();
        let workers = thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
        thread::scope(|scope| {
            for worker in 0..workers {
                let (flight, path, save, options) = (&flight, &path, &save, &options);
                scope.spawn(move || {
                    for index in (worker..options.frames).step_by(workers) {
                        let now = (index + 1) * (flight.len() - 1) / options.frames;
                        save(index, &draw_moment(flight, now, path, verdict, options));
                    }
                });
            }
        });
    }
    println!("\n{}: the tank at those six moments", options.out);
}
