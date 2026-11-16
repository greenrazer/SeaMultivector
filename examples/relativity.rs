//! What you see at 90% of the speed of light: one rotor of the spacetime algebra, applied to every
//! pixel's ray of light as a batch, bends the view of a checkered tunnel and shifts its colours.
//!
//! Nothing here needs relativity beforehand. Three facts carry the whole picture:
//!
//! * Space and time form one four-dimensional space, and the spacetime algebra (signature
//!   (1, 3, 0)) is its geometric algebra: e1 is time and squares to +1, e2, e3 and e4 are space
//!   and square to -1. With the speed of light as the unit of speed, light that flies in the unit
//!   direction n is the vector `k = e1 + n`: one unit of space per unit of time. Its square is
//!   1 - 1 = 0, which is why such vectors are called null.
//! * Changing to the point of view of someone who moves is a rotation of spacetime that mixes
//!   time with the direction of travel. Like any rotation in geometric algebra it is a rotor,
//!   `L = exp(-rapidity/2 e14)` for travel along e4 at speed `tanh(rapidity)`, applied as the
//!   sandwich `L k reverse(L)`. A rotation keeps squares, so light stays light.
//! * A camera records, per pixel, the light that arrives from one direction. The rotor turns the
//!   light as the moving camera describes it into the same light as the scene describes it, and
//!   two things drop out of the result. Its direction has changed: that is aberration, the reason
//!   the view ahead crowds toward the centre until the camera sees walls that are behind it. Its
//!   time component has changed too: that ratio is the Doppler factor, by which the light's
//!   frequency is raised ahead (bluer, brighter) and lowered behind (redder, dimmer).
//!
//! The scene is at rest, so the camera's position at the instant of the picture is all that
//! matters: the example boosts every pixel's light into the scene's frame with one call to
//! `sandwich_by_value_kept` on any [`Backend`], then follows each ray back to the tunnel wall in
//! plain host code. The image has one column per speed (0, 0.5, 0.9 and 0.99 of light speed).
//! The top row keeps the scene's own colours and shows aberration alone; the bottom row adds the
//! Doppler shift. The tunnel is grey ahead of the camera and green behind it, with an orange ring
//! exactly beside the camera, which a camera at rest cannot see.
//!
//! Conventions. θ is the angle between a pixel's line of sight and the direction of travel as the
//! camera measures it, θs the same angle in the scene's frame, v the speed and γ = 1/√(1 - v²).
//! The example asserts on every ray, in the reception form of the formulas (the observer moves,
//! the source rests), that
//!
//! * the boosted light is still null,
//! * cos θs = (cos θ - v) / (1 - v cos θ), and
//! * received frequency / emitted frequency = 1 / (γ (1 - v cos θ)) = γ (1 + v cos θs).
//!
//! What this example does and does not show:
//!
//! * The (1, 3) signature is not special to this library; other crates have it. What it shows is
//!   that the same generic batch code that moves points in 3D or rotates vectors in 18D applies
//!   one boost to millions of null vectors on one thread, with SIMD, or on a GPU, and that
//!   composing boosts needs no special case: two boosts at right angles multiply into a boost
//!   and a rotation (the Thomas-Wigner rotation), whose angle the example extracts and checks
//!   against `tan(angle) = sinh(a) sinh(b) / (cosh(a) + cosh(b))` and against a computation with
//!   4 × 4 matrices that uses neither the library nor that formula.
//! * It makes no speed claim. One rotor applied to a batch of vectors, keeping grade 1, is
//!   exactly a 4 × 4 Lorentz matrix applied to each vector, and the example times a hand-written
//!   matrix loop next to the batched rotor and prints both. Expect the plain loop to be as fast
//!   or faster on the CPU.
//! * The colours of the bottom row are schematic: a tint toward blue or red with the logarithm of
//!   the Doppler factor, and a brightness that follows it far more gently than the fourth power
//!   of physics, which no display could show.
//!
//! Run with `cargo run --release --example relativity`, which writes `target/relativity.bmp`.
//! Options: `--width N --height N --samples N` (the size of one panel, and N × N rays per pixel),
//! `--speed LIST` (comma-separated fractions of light speed, one column each), `--out PATH`, and
//! `--backend cpu|simd|gpu` (the last two need `--features simd` and `--features gpu`;
//! `--features rayon` runs `cpu` and `simd` on every core).

use std::array;
use std::env;
use std::f32::consts::TAU;
use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{Backend, Batch, BladeIndex, CpuBackend, Grades, Multivector, Sta};

/// Rays boosted per batch.
const CHUNK: usize = 1 << 20;
/// The camera's field of view across a panel, in degrees.
const FIELD_OF_VIEW: f32 = 120.0;
/// The radius of the tunnel, whose axis is the direction of travel through the camera.
const RADIUS: f32 = 1.0;
/// The checker squares around the tunnel.
const SEGMENTS: f32 = 16.0;
/// The largest speed the `f32` checks have digits for.
const FASTEST: f64 = 0.999;
/// The basis vectors: time, then right, up and forward (the direction of travel).
const AXES: [BladeIndex; 4] = [
    BladeIndex::E1,
    BladeIndex::E2,
    BladeIndex::E3,
    BladeIndex::E4,
];

type Value<T> = Multivector<T, Sta>;
type Vec3 = [f32; 3];
/// The components of a batch of vectors on time, right, up and forward.
type Components = [Vec<f32>; 4];
/// A linear map of spacetime, on the same four components.
type Matrix = [[f64; 4]; 4];

// ---------------------------------------------------------------------------------------------
// Boosts as rotors
// ---------------------------------------------------------------------------------------------

/// The basis vector e(k+1).
fn axis<T: seagrass_math::Coefficient>(k: usize) -> Value<T> {
    Value::basis(Sta::default(), AXES[k])
}

/// The rotor that takes components measured by someone moving at `tanh(rapidity)` along the
/// space direction of `plane` (e12, e13 or e14) to components measured by someone at rest.
///
/// A timelike bivector squares to +1, so this is `cosh(rapidity/2) - sinh(rapidity/2) plane`.
fn boost(plane: BladeIndex, rapidity: f64) -> Value<f64> {
    (Value::basis(Sta::default(), plane) * (-rapidity / 2.0)).exp()
}

/// The same value in `f32`, the type every backend computes in.
fn single(value: &Value<f64>) -> Value<f32> {
    Value::from_blades(
        Sta::default(),
        value.iter().map(|(blade, c)| (blade, *c as f32)),
    )
    .expect("the blades of a value are distinct and in its algebra")
}

/// A batch of vectors from its four components.
fn batch(components: &Components) -> Batch<f32, Sta> {
    // The blade set of a batch is that of any value storing the same blades.
    let template = Value::<f32>::from_blades(Sta::default(), AXES.map(|axis| (axis, 1.0)))
        .expect("e1 to e4 are in the algebra");
    Batch::from_planes(
        Sta::default(),
        *template.blades(),
        components[0].len(),
        components.concat(),
    )
    .expect("one plane per basis vector")
}

/// The four components of a batch of vectors; a component that is zero by structure is not stored.
fn components(batch: &Batch<f32, Sta>) -> Components {
    AXES.map(|axis| {
        batch
            .plane(axis)
            .map_or_else(|| vec![0.0; batch.len()], <[f32]>::to_vec)
    })
}

/// `rotor x reverse(rotor)` for every vector of `vectors`, on the backend.
fn sandwich<B: Backend<f32>>(
    backend: &B,
    rotor: &Value<f32>,
    vectors: &B::Buffer<Sta>,
) -> Components {
    components(&backend.download(&backend.sandwich_by_value_kept(rotor, vectors, Grades::only(1))))
}

// ---------------------------------------------------------------------------------------------
// The same boosts as matrices, for the checks and the timing
// ---------------------------------------------------------------------------------------------

/// The textbook Lorentz matrix of a boost: it takes components measured by someone moving with
/// velocity `v` to components measured by someone at rest.
fn boost_matrix(v: [f64; 3]) -> Matrix {
    let square: f64 = v.iter().map(|c| c * c).sum();
    let gamma = 1.0 / (1.0 - square).sqrt();
    array::from_fn(|row| {
        array::from_fn(|column| match (row, column) {
            (0, 0) => gamma,
            (0, k) | (k, 0) => gamma * v[k - 1],
            (i, j) => {
                let stretch = if square > 0.0 {
                    (gamma - 1.0) * v[i - 1] * v[j - 1] / square
                } else {
                    0.0
                };
                f64::from(u8::from(i == j)) + stretch
            }
        })
    })
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    array::from_fn(|row| array::from_fn(|column| (0..4).map(|k| a[row][k] * b[k][column]).sum()))
}

/// `matrix` times every vector: the loop a program without geometric algebra would write.
fn apply_matrix(matrix: &[[f32; 4]; 4], vectors: &Components) -> Components {
    let [t, x, y, z] = vectors;
    matrix.map(|[a, b, c, d]| {
        (0..t.len())
            .map(|i| a * t[i] + b * x[i] + c * y[i] + d * z[i])
            .collect()
    })
}

// ---------------------------------------------------------------------------------------------
// Light
// ---------------------------------------------------------------------------------------------

struct Options {
    width: usize,
    height: usize,
    samples: usize,
    speeds: Vec<f64>,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            width: 320,
            height: 320,
            samples: 2,
            speeds: vec![0.0, 0.5, 0.9, 0.99],
            backend: "cpu".to_owned(),
            out: "target/relativity.bmp".to_owned(),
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
            let speed = |part: &str| {
                part.parse::<f64>()
                    .ok()
                    .filter(|v| (0.0..=FASTEST).contains(v))
                    .unwrap_or_else(|| {
                        panic!("{flag} needs speeds from 0 to {FASTEST}, not {part}")
                    })
            };
            match flag.as_str() {
                "--width" => options.width = number(),
                "--height" => options.height = number(),
                "--samples" => options.samples = number(),
                "--speed" => options.speeds = text.split(',').map(speed).collect(),
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }

    /// The rays of one panel.
    fn rays(&self) -> usize {
        self.width * self.height * self.samples * self.samples
    }

    /// The light that arrives at the rays `range` of a panel, as the camera describes it: for
    /// the line of sight n, the null vector `e1 - n`, which flies toward the camera.
    fn arriving(&self, range: Range<usize>) -> Components {
        let (columns, rows) = (self.width * self.samples, self.height * self.samples);
        let extent = (0.5 * FIELD_OF_VIEW.to_radians()).tan();
        let mut light: Components = array::from_fn(|_| Vec::with_capacity(range.len()));
        for index in range {
            let (column, line) = (index % columns, index / columns);
            let x = (2.0 * (column as f32 + 0.5) / columns as f32 - 1.0) * extent;
            let y = (1.0 - 2.0 * (line as f32 + 0.5) / rows as f32) * extent * self.height as f32
                / self.width as f32;
            let length = (x * x + y * y + 1.0).sqrt();
            light[0].push(1.0);
            light[1].push(-x / length);
            light[2].push(-y / length);
            light[3].push(-1.0 / length);
        }
        light
    }
}

/// The largest errors of the boosted light of one panel.
#[derive(Default)]
struct Errors {
    /// |k²| / (time component)², which is zero for light.
    null: f64,
    /// The cosine of the angle to the direction of travel, against the aberration formula.
    aberration: f64,
    /// The Doppler factor, against its formula, as a fraction of it.
    doppler: f64,
}

impl Errors {
    /// Checks light boosted from the camera's frame (`camera`) to the scene's (`scene`) at
    /// `speed` against the closed formulas, evaluated in `f64`.
    fn check(&mut self, speed: f64, camera: &Components, scene: &Components) {
        let gamma = 1.0 / (1.0 - speed * speed).sqrt();
        for i in 0..camera[0].len() {
            let [t, x, y, z] = [0, 1, 2, 3].map(|k| f64::from(scene[k][i]));
            self.null = self
                .null
                .max((t * t - x * x - y * y - z * z).abs() / (t * t));
            // The line of sight is against the light's flight, so its cosines are -z / t.
            let cos_camera = -f64::from(camera[3][i]) / f64::from(camera[0][i]);
            let expected = (cos_camera - speed) / (1.0 - speed * cos_camera);
            self.aberration = self.aberration.max((-z / t - expected).abs());
            // Frequency is the time component, here received over emitted.
            let doppler = f64::from(camera[0][i]) / t;
            let expected = 1.0 / (gamma * (1.0 - speed * cos_camera));
            self.doppler = self.doppler.max((doppler / expected - 1.0).abs());
        }
        // `f32` keeps 7 digits, and a boost subtracts numbers of size γ to leave 1 / γ.
        let tolerance = 1e-5 + 2e-6 * gamma * gamma;
        assert!(
            self.null < tolerance,
            "boosted light is no longer null at {speed}c: {}",
            self.null
        );
        assert!(
            self.aberration < tolerance,
            "aberration at {speed}c is off the formula by {}",
            self.aberration
        );
        assert!(
            self.doppler < tolerance,
            "the Doppler factor at {speed}c is off the formula by {}",
            self.doppler
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------

fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    array::from_fn(|k| a[k] * (1.0 - t) + b[k] * t)
}

/// The colour of the tunnel along the line of sight `n` from a camera on its axis: checkered
/// grey ahead of the camera, checkered green behind it, with an orange ring beside it.
fn tunnel(n: Vec3) -> Vec3 {
    let haze = if n[2] >= 0.0 {
        [0.95, 0.95, 0.9]
    } else {
        [0.01, 0.03, 0.01]
    };
    let sideways = n[0].hypot(n[1]);
    if sideways < 1e-6 {
        return haze;
    }
    let distance = RADIUS / sideways;
    let along = distance * n[2];
    let square = TAU * RADIUS / SEGMENTS;
    let around = n[1].atan2(n[0]) / TAU * SEGMENTS;
    let dark = (around.floor() + (along / square).floor()).rem_euclid(2.0) < 1.0;
    let wall = match (along.abs() < 0.2 * square, along >= 0.0, dark) {
        (true, ..) => [1.0, 0.45, 0.02],
        (false, true, false) => [0.8, 0.8, 0.76],
        (false, true, true) => [0.3, 0.3, 0.28],
        (false, false, false) => [0.15, 0.7, 0.25],
        (false, false, true) => [0.03, 0.22, 0.07],
    };
    mix(wall, haze, 1.0 - (-distance / 14.0).exp())
}

/// A schematic Doppler shift of a colour: toward blue as the frequency rises and red as it
/// falls, saturating at two octaves; dimmer by the square root of a factor below 1, and only
/// slightly brighter above 1, where a display has little room left.
fn shifted(color: Vec3, doppler: f32) -> Vec3 {
    let octaves = (0.5 * doppler.log2()).clamp(-1.0, 1.0);
    let tint = if octaves > 0.0 {
        mix([1.0; 3], [0.25, 0.5, 1.0], octaves)
    } else {
        mix([1.0; 3], [1.0, 0.3, 0.08], -octaves)
    };
    let gain = doppler.powf(if doppler < 1.0 { 0.5 } else { 0.15 });
    let lit: Vec3 = array::from_fn(|k| color[k] * tint[k] * gain);
    // Scale an overexposed colour down as a whole, so that it keeps its hue.
    let brightest = lit.iter().fold(1.0_f32, |m, c| m.max(*c));
    scale(lit, 1.0 / brightest)
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

/// The view at one speed.
struct Panel {
    /// The scene's own colours: aberration alone.
    plain: Vec<Vec3>,
    /// With the Doppler shift.
    shifted: Vec<Vec3>,
    errors: Errors,
    /// The time spent uploading, boosting and downloading the light.
    boosting: Duration,
}

fn panel<B: Backend<f32>>(backend: &B, speed: f64, options: &Options) -> Panel {
    // The camera moves forward, along e4, so its frame and the scene's differ by a boost in the
    // plane of time and e4.
    let rotor = boost(BladeIndex::E14, speed.atanh());
    // The rotor carries the camera's own time axis to its path through the scene.
    let gamma = 1.0 / (1.0 - speed * speed).sqrt();
    let path = rotor.sandwich(&axis(0)) - axis(0) * gamma - axis(3) * (gamma * speed);
    assert!(
        path.coefficients().iter().all(|c| c.abs() < 1e-12),
        "the boost does not move along e4 at {speed}c"
    );
    let rotor = single(&rotor);

    let Options {
        width,
        height,
        samples,
        ..
    } = *options;
    let columns = width * samples;
    let weight = 1.0 / (samples * samples) as f32;
    let mut out = Panel {
        plain: vec![[0.0; 3]; width * height],
        shifted: vec![[0.0; 3]; width * height],
        errors: Errors::default(),
        boosting: Duration::ZERO,
    };
    let mut start = 0;
    while start < options.rays() {
        let end = (start + CHUNK).min(options.rays());
        let camera = options.arriving(start..end);
        let clock = Instant::now();
        let scene = sandwich(backend, &rotor, &backend.upload(&batch(&camera)));
        out.boosting += clock.elapsed();
        out.errors.check(speed, &camera, &scene);

        let [t, x, y, z] = &scene;
        for (i, index) in (start..end).enumerate() {
            // Look back along the light: its direction is its space part over its time part.
            let sight = [-x[i] / t[i], -y[i] / t[i], -z[i] / t[i]];
            let color = tunnel(sight);
            let pixel = (index / columns / samples) * width + index % columns / samples;
            for k in 0..3 {
                out.plain[pixel][k] += weight * color[k];
                out.shifted[pixel][k] += weight * shifted(color, camera[0][i] / t[i])[k];
            }
        }
        start = end;
    }
    out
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

/// Renders one column per speed, the plain view above the Doppler-shifted one, and writes them.
fn render<B: Backend<f32>>(backend: &B, options: &Options) {
    const GAP: usize = 6;
    let (width, height) = (options.width, options.height);
    let full_width = options.speeds.len() * (width + GAP) - GAP;
    let full_height = 2 * height + GAP;
    let mut image = vec![[1.0; 3]; full_width * full_height];
    println!(
        "{} rays of light per speed, boosted from the camera's frame to the scene's:\n",
        options.rays()
    );
    println!(
        "  speed       γ   boosted in   null within   aberration within   Doppler within   Doppler ahead   ring seen at"
    );
    for (column, speed) in options.speeds.iter().enumerate() {
        let Panel {
            plain,
            shifted,
            errors,
            boosting,
        } = panel(backend, *speed, options);
        for (row, colors) in [plain, shifted].iter().enumerate() {
            for line in 0..height {
                let from = line * width;
                let to = (row * (height + GAP) + line) * full_width + column * (width + GAP);
                image[to..to + width].copy_from_slice(&colors[from..from + width]);
            }
        }
        // The ring is at 90° in the scene, where cos θs = 0, so the camera sees it at cos θ = v.
        println!(
            "  {:>6} {:>6.3}   {boosting:>10.2?}   {:>11.1e}   {:>17.1e}   {:>14.1e}   {:>12.2}×   {:>10.1}°",
            format!("{speed}c"),
            1.0 / (1.0 - speed * speed).sqrt(),
            errors.null,
            errors.aberration,
            errors.doppler,
            ((1.0 + speed) / (1.0 - speed)).sqrt(),
            speed.acos().to_degrees(),
        );
    }
    write_bmp(Path::new(&options.out), full_width, full_height, &image)
        .unwrap_or_else(|error| panic!("cannot write {}: {error}", options.out));
    println!(
        "\n{}: one column per speed; top row the scene's colours, bottom row Doppler-shifted. The \
         camera sees {FIELD_OF_VIEW}° across.",
        options.out
    );
}

// ---------------------------------------------------------------------------------------------
// Two boosts make a rotation
// ---------------------------------------------------------------------------------------------

/// Composes a boost along e2 with one along e3 and checks the rotation hidden in the product.
///
/// The product of the two rotors is a rotor like any other. Dividing out the single boost that
/// reaches the same velocity leaves a rotor that keeps the time axis, a rotation of space: the
/// Thomas-Wigner rotation. Its angle is measured three ways, which must agree: from how the
/// rotor turns e2 (on the backend), from the textbook formula, and from 4 × 4 matrices alone.
fn wigner<B: Backend<f32>>(backend: &B, speed_a: f64, speed_b: f64) -> f64 {
    let (a, b) = (speed_a.atanh(), speed_b.atanh());
    let composed = boost(BladeIndex::E13, b) * boost(BladeIndex::E12, a);

    // The velocity the two boosts reach together, and the one boost that reaches it:
    // (1 + u e1) / √(2 (1 + u · e1)) takes e1 to u.
    let velocity = composed.sandwich(&axis(0));
    let direct = (&velocity * axis(0) + 1.0) / (2.0 * (1.0 + velocity.get(AXES[0]))).sqrt();
    let rotation = direct.reversed() * &composed;
    for timelike in [BladeIndex::E12, BladeIndex::E13, BladeIndex::E14] {
        assert!(
            rotation.get(timelike).abs() < 1e-12,
            "what is left of two boosts after one boost should not mix time and space"
        );
    }

    // On the backend: the rotation leaves time and e4 alone and turns e2 toward e3.
    let basis: Components =
        array::from_fn(|k| array::from_fn::<f32, 4, _>(|i| f32::from(u8::from(i == k))).to_vec());
    let turned = sandwich(backend, &single(&rotation), &backend.upload(&batch(&basis)));
    for fixed in [0, 3] {
        for (k, plane) in turned.iter().enumerate() {
            let expected = f32::from(u8::from(k == fixed));
            assert!(
                (plane[fixed] - expected).abs() < 1e-6,
                "the Wigner rotation moved a vector outside its plane"
            );
        }
    }
    let angle = f64::from(turned[2][1]).atan2(f64::from(turned[1][1]));

    let formula = (a.sinh() * b.sinh() / (a.cosh() + b.cosh())).atan();
    assert!(
        (angle.abs() - formula).abs() < 1e-6,
        "the Wigner angle {angle} differs from the formula's {formula}"
    );
    let half_angle = rotation.get(BladeIndex::E23).atan2(rotation.scalar());
    assert!(
        ((2.0 * half_angle).abs() - formula).abs() < 1e-12,
        "the rotor's angle {} differs from the formula's {formula}",
        2.0 * half_angle
    );

    // Without the library: multiply the two Lorentz matrices, undo the boost to their combined
    // velocity (the first column over its time entry), and read the angle off what is left.
    let both = multiply(
        &boost_matrix([0.0, speed_b, 0.0]),
        &boost_matrix([speed_a, 0.0, 0.0]),
    );
    let back = boost_matrix([1, 2, 3].map(|k| -both[k][0] / both[0][0]));
    let left = multiply(&back, &both);
    let by_matrices = left[2][1].atan2(left[1][1]);
    assert!(
        (by_matrices - angle).abs() < 1e-6 && by_matrices.abs() < FRAC_PI_2,
        "the Wigner angle {angle} differs from the matrices' {by_matrices}"
    );
    angle
}

// ---------------------------------------------------------------------------------------------
// The rotor against a matrix
// ---------------------------------------------------------------------------------------------

/// The shortest of several runs of `work`, after 250 ms of warming up.
fn shortest(mut work: impl FnMut() -> Components) -> (Duration, Components) {
    let mut result = work();
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(250) {
        result = work();
    }
    let mut best = Duration::MAX;
    for _ in 0..20 {
        let clock = Instant::now();
        result = work();
        best = best.min(clock.elapsed());
    }
    (best, result)
}

/// Times the batched rotor against the same boost as a hand-written matrix loop, and checks
/// that the two agree.
fn race<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    let speed = options.speeds.iter().copied().fold(0.0, f64::max);
    let gamma = 1.0 / (1.0 - speed * speed).sqrt();
    let camera = options.arriving(0..options.rays().min(CHUNK));
    let count = camera[0].len();

    let rotor = single(&boost(BladeIndex::E14, speed.atanh()));
    let uploaded = backend.upload(&batch(&camera));
    let (by_rotor, boosted) = shortest(|| sandwich(backend, &rotor, &uploaded));

    let matrix = boost_matrix([0.0, 0.0, speed]).map(|row| row.map(|c| c as f32));
    let (by_matrix, expected) = shortest(|| apply_matrix(&matrix, &camera));

    for (plane, expected) in boosted.iter().zip(&expected) {
        for (c, e) in plane.iter().zip(expected) {
            assert!(
                f64::from((c - e).abs()) < 1e-5 * gamma,
                "the rotor and the Lorentz matrix disagree: {c} against {e}"
            );
        }
    }
    let each = |time: Duration| time.as_secs_f64() * 1e9 / count as f64;
    println!(
        "\nNo speed claim: one rotor applied to a batch of vectors is a 4 × 4 matrix applied to \
         each.\n{count} vectors at {speed}c, the shortest of 20 runs, results equal within \
         rounding:"
    );
    println!(
        "  {by_rotor:>9.2?} ({:>5.2} ns each)  batched rotor on {name}, with the copy out of the backend",
        each(by_rotor)
    );
    println!(
        "  {by_matrix:>9.2?} ({:>5.2} ns each)  hand-written 4 × 4 matrix loop on one thread",
        each(by_matrix)
    );
}

fn run<B: Backend<f32>>(backend: &B, name: &str, options: &Options) {
    println!("{name}");
    render(backend, options);

    let angle = wigner(backend, 0.9, 0.9);
    // The identity holds at any pair of speeds, not just one.
    for (a, b) in [(0.1, 0.2), (0.5, 0.99), (0.99, 0.3), (0.999, 0.999)] {
        let _ = wigner(backend, a, b);
    }
    println!(
        "\nA boost of 0.9c along e2 followed by one of 0.9c along e3 is one boost and a rotation of \
         {:.4}° in the e2 e3 plane.\nThe formula tan(angle) = sinh(a) sinh(b) / (cosh(a) + cosh(b)) \
         and plain 4 × 4 matrices give the same angle, as they do at 4 more pairs of speeds.",
        angle.abs().to_degrees()
    );

    race(backend, name, options);
}

fn main() {
    let options = Options::parse();
    print!("Spacetime algebra, signature (1, 3, 0): e1 is time, e2 to e4 are space. ");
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
