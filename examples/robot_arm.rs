//! A six-joint robot arm that draws a flower: kinematics from six lines, with the pen solved for
//! a thousand times per second of motion and timed against the usual matrix code.
//!
//! The usual description of an arm gives every joint a coordinate frame and four parameters. In
//! projective geometric algebra (PGA3D) a joint is its axis, and an axis is a line, the join of
//! two points on it. The arm is six lines `S1 ... S6` and the pen's pose `H` when every angle is
//! zero, and the rest follows:
//!
//! * forward kinematics: `M = exp(a1 S1 / 2) ... exp(a6 S6 / 2) H`, a product of motors;
//! * the Jacobian: turning joint i moves the pen about the line `Si` where it is now, which is
//!   the sandwich of `Si` with the motors before it. The column of the Jacobian is that line;
//! * the error between where the pen is and where it should be, position and orientation in one:
//!   `2 log(T reverse(M))`, the screw that takes one pose to the other, which is a line too.
//!
//! Lines in, a line out: six columns and a right side with six coefficients each, one linear
//! solve per Newton step. [`Arm::solve`] is those three facts.
//!
//! The same solver is written out the usual way with nalgebra's `Isometry3`: a chain of frames,
//! cross products for the Jacobian, and separate position and rotation errors. Both must find
//! the same six angles at every sample, and both are timed. The usual way is several times
//! faster; a control loop at 1 kHz has 1000 µs for each sample, and both use a small part of it.
//!
//! The pen draws a flower on the table and leans as it goes, so all six joints work. The curve
//! in the picture is drawn from where forward kinematics puts the pen, not from the target.
//!
//! Run with `cargo run --release --example robot_arm`, which writes `target/robot_arm.bmp`.
//! Options: `--samples N` (solves along the curve), `--frames N` (the drawing as N images),
//! `--width N --height N` and `--out PATH`.

use std::f64::consts::{FRAC_PI_2, TAU};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{array, env, fs, io};

use nalgebra::{Isometry3, Matrix6, Point3, Translation3, UnitQuaternion, Vector3, Vector6};
use seagrass_math::{BladeIndex, Flector, Motor, Multivector, Pga3};

type Rigid = Motor<f64, Pga3>;
type Point = Flector<f64, Pga3>;
type Angles = [f64; 6];
type Rgb = [f32; 3];

/// Each joint's axis when every angle is zero: a point on it, and its direction. Upper arm up,
/// forearm and pen forward along x.
const JOINTS: [([f64; 3], [f64; 3]); 6] = [
    ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 0.4], [0.0, 1.0, 0.0]),
    ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.3, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ([0.55, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.62, 0.0, 1.0], [1.0, 0.0, 0.0]),
];
/// The tip of the pen when every angle is zero.
const PEN: [f64; 3] = [0.72, 0.0, 1.0];
/// Angles near the start of the curve, for the first solve; later ones start from the last.
const GUESS: Angles = [0.0, 0.2, 0.4, 0.0, 0.9, 0.0];
/// The size of the remaining error, in metres and radians, at which a solve is done.
const DONE: f64 = 1e-10;
const MOST_STEPS: usize = 20;
/// The height of the table and the middle of the flower on it.
const TABLE: [f64; 3] = [0.62, 0.0, 0.2];
const PETALS: f64 = 5.0;
/// How far the pen leans from upright, in radians.
const LEAN: f64 = 0.25;
/// The bivector blades: a line's six coefficients.
const LINE: [BladeIndex; 6] = [
    BladeIndex::E12,
    BladeIndex::E13,
    BladeIndex::E23,
    BladeIndex::E14,
    BladeIndex::E24,
    BladeIndex::E34,
];

fn point([x, y, z]: [f64; 3]) -> Point {
    Multivector::<f64, Pga3>::new_point(x, y, z)
}

fn position(point: &Point) -> Vector3<f64> {
    point.point_to_euclidean()
}

fn line_coefficients(line: &Rigid) -> Vector6<f64> {
    Vector6::from_fn(|k, _| line.get(LINE[k]))
}

/// The arm in the algebra: six lines and a pose.
struct Arm {
    axes: [Rigid; 6],
    home: Rigid,
}

impl Arm {
    fn new() -> Self {
        let axis = |(from, direction): ([f64; 3], [f64; 3])| {
            let to = array::from_fn(|k| from[k] + direction[k]);
            let mut line = &point(from) & &point(to);
            line.remove_zeros();
            line
        };
        let [x, y, z] = PEN;
        Self {
            axes: JOINTS.map(axis),
            home: Rigid::new_translation_motor(x, y, z),
        }
    }

    /// The motion of everything past each joint: `exp(a1 S1 / 2) ... exp(ai Si / 2)`.
    fn motions(&self, angles: &Angles) -> [Rigid; 6] {
        let mut motion = Rigid::identity();
        array::from_fn(|i| {
            motion = &motion * &Multivector::new_motor(&self.axes[i], angles[i]);
            motion.clone()
        })
    }

    /// The pen's pose.
    fn pen(&self, angles: &Angles) -> Rigid {
        &self.motions(angles)[5] * &self.home
    }

    /// The Jacobian: column i is joint i's line where the motions have taken it.
    fn jacobian(&self, motions: &[Rigid; 6]) -> Matrix6<f64> {
        let lines = array::from_fn::<_, 6, _>(|i| motions[i].apply(&self.axes[i]));
        Matrix6::from_columns(&lines.each_ref().map(line_coefficients))
    }

    /// Newton's method from `angles` until the pen is at `target`; returns the steps it took.
    fn solve(&self, target: &Rigid, angles: &mut Angles) -> usize {
        for step in 0..MOST_STEPS {
            let motions = self.motions(angles);
            let pen = &motions[5] * &self.home;
            let screw = (target * &pen.reversed()).quaternion_angle_positivized();
            let error = line_coefficients(&screw.log()) * 2.0;
            if error.norm() < DONE {
                return step;
            }
            advance(angles, &self.jacobian(&motions), &error);
        }
        panic!("the arm cannot reach {target} from {angles:?}");
    }
}

/// One Newton step: the change of angles that the Jacobian says removes the error.
fn advance(angles: &mut Angles, jacobian: &Matrix6<f64>, error: &Vector6<f64>) {
    let change = jacobian
        .lu()
        .solve(error)
        .expect("the curve stays clear of poses where two axes line up");
    for (angle, change) in angles.iter_mut().zip(change.iter()) {
        *angle += change;
    }
}

/// The same arm the usual way: a frame per joint, each a fixed offset from the one before and
/// then a turn about its own axis.
struct Frames {
    offsets: [Translation3<f64>; 6],
    axes: [Vector3<f64>; 6],
    pen: Translation3<f64>,
}

impl Frames {
    fn new() -> Self {
        let from = |k: usize| k.checked_sub(1).map_or([0.0; 3], |k| JOINTS[k].0);
        let offset =
            |a: [f64; 3], b: [f64; 3]| Translation3::from(Vector3::from(b) - Vector3::from(a));
        Self {
            offsets: array::from_fn(|k| offset(from(k), JOINTS[k].0)),
            axes: JOINTS.map(|(_, direction)| Vector3::from(direction)),
            pen: offset(JOINTS[5].0, PEN),
        }
    }

    /// Each joint's frame, and the pen's.
    fn chain(&self, angles: &Angles) -> ([Isometry3<f64>; 6], Isometry3<f64>) {
        let mut frame = Isometry3::identity();
        let frames = array::from_fn(|k| {
            let turn = UnitQuaternion::from_scaled_axis(self.axes[k] * angles[k]);
            frame *= Isometry3::from_parts(self.offsets[k], turn);
            frame
        });
        (frames, frame * self.pen)
    }

    /// [`Arm::solve`] with frames: a column is an axis `w` and the pen's velocity `w × (p - o)`,
    /// and the error is a difference of positions and a rotation vector.
    fn solve(&self, target: &Isometry3<f64>, angles: &mut Angles) -> usize {
        for step in 0..MOST_STEPS {
            let (frames, pen) = self.chain(angles);
            let shift = target.translation.vector - pen.translation.vector;
            let turn = (target.rotation * pen.rotation.inverse()).scaled_axis();
            let error = Vector6::new(turn.x, turn.y, turn.z, shift.x, shift.y, shift.z);
            if error.norm() < DONE {
                return step;
            }
            let columns: [Vector6<f64>; 6] = array::from_fn(|k| {
                let w = frames[k].rotation * self.axes[k];
                let v = w.cross(&(pen.translation.vector - frames[k].translation.vector));
                Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z)
            });
            advance(angles, &Matrix6::from_columns(&columns), &error);
        }
        panic!("the arm cannot reach {target} from {angles:?}");
    }
}

/// Where the pen's tip should be a fraction `t` of the way along the flower.
fn flower(t: f64) -> [f64; 3] {
    let around = TAU * t;
    let radius = 0.15 + 0.075 * (PETALS * around).cos();
    let [x, y, z] = TABLE;
    [x + radius * around.cos(), y + radius * around.sin(), z]
}

/// The pen's pose there: pointing down, and leaning toward a direction that goes round.
fn target(t: f64) -> Rigid {
    let [x, y, z] = flower(t);
    let around = TAU * t;
    Rigid::new_translation_motor(x, y, z)
        * Rigid::new_rotation_motor(LEAN * around.cos(), LEAN * around.sin(), 0.0)
        * Rigid::new_rotation_motor(0.0, FRAC_PI_2, 0.0)
}

/// The same pose as an isometry.
fn target_frame(t: f64) -> Isometry3<f64> {
    let [x, y, z] = flower(t);
    let around = TAU * t;
    let lean = Vector3::new(LEAN * around.cos(), LEAN * around.sin(), 0.0);
    let turn = UnitQuaternion::from_scaled_axis(lean)
        * UnitQuaternion::from_scaled_axis(Vector3::new(0.0, FRAC_PI_2, 0.0));
    Isometry3::from_parts(Translation3::new(x, y, z), turn)
}

/// Checks both forward kinematics against each other, and the Jacobian against finite
/// differences, at a few poses.
fn check(arm: &Arm, frames: &Frames) {
    for seed in 0..20 {
        let angles: Angles = array::from_fn(|k| 1.3 * f64::from(seed * 6 + k as i32).sin());
        let pen = arm.pen(&angles);
        let (_, theirs) = frames.chain(&angles);
        for probe in [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            let ours = position(&pen.apply(&point(probe)));
            let gap = (ours - (theirs * place(probe)).coords).norm();
            assert!(gap < 1e-12, "the two arms are {gap} apart at {angles:?}");
        }
        let jacobian = arm.jacobian(&arm.motions(&angles));
        for joint in 0..6 {
            let h = 1e-5;
            let nudged = |by: f64| {
                let mut angles = angles;
                angles[joint] += by;
                arm.pen(&angles)
            };
            let step = (nudged(h) * nudged(-h).reversed()).log();
            let measured = line_coefficients(&step) / h;
            let gap = (measured - jacobian.column(joint)).norm();
            assert!(gap < 1e-8, "column {joint} of the Jacobian is off by {gap}");
        }
    }
}

fn place([x, y, z]: [f64; 3]) -> Point3<f64> {
    Point3::new(x, y, z)
}

/// The angles at every sample of the curve and the Newton steps they took, each solve starting
/// from the last.
fn follow<T>(targets: &[T], solve: impl Fn(&T, &mut Angles) -> usize) -> (Vec<Angles>, usize) {
    let mut angles = GUESS;
    let mut steps = 0;
    let path = targets.iter().map(|target| {
        steps += solve(target, &mut angles);
        angles
    });
    (path.collect(), steps)
}

/// The fastest of a few runs, in microseconds per sample.
fn micros(samples: usize, mut run: impl FnMut()) -> f64 {
    let times = (0..5).map(|_| {
        let start = Instant::now();
        run();
        1e6 * start.elapsed().as_secs_f64() / samples as f64
    });
    times.fold(f64::INFINITY, f64::min)
}

const BACKGROUND: Rgb = [0.012, 0.014, 0.022];
const WOOD: Rgb = [0.07, 0.085, 0.12];
const GRID: Rgb = [0.13, 0.155, 0.21];
const INK: Rgb = [1.0, 0.42, 0.08];
const LINK: Rgb = [0.75, 0.80, 0.86];
const JOINT: Rgb = [0.08, 0.45, 0.65];

/// A pinhole camera that looks from one place at another, with z up.
struct Camera {
    eye: Vector3<f64>,
    /// Right, up and forward.
    axes: [Vector3<f64>; 3],
    scale: f64,
    middle: [f64; 2],
}

impl Camera {
    fn new(eye: [f64; 3], at: [f64; 3], width: usize, height: usize) -> Self {
        let eye = Vector3::from(eye);
        let forward = (Vector3::from(at) - eye).normalize();
        let right = forward.cross(&Vector3::z()).normalize();
        Self {
            eye,
            axes: [right, right.cross(&forward), forward],
            scale: 2.35 * height as f64,
            middle: [0.5 * width as f64, 0.5 * height as f64],
        }
    }

    /// The pixel a point falls on, and the pixels per metre there.
    fn see(&self, x: &Vector3<f64>) -> ([f64; 2], f64) {
        let [right, up, forward] = self.axes.map(|axis| axis.dot(&(x - self.eye)));
        let zoom = self.scale / forward;
        let [cx, cy] = self.middle;
        ([cx + zoom * right, cy - zoom * up], zoom)
    }
}

#[derive(Clone)]
struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<Rgb>,
}

impl Canvas {
    /// A round-ended line `radius` pixels thick on either side, blended in with `alpha`.
    fn line(&mut self, [a, b]: [[f64; 2]; 2], radius: f64, colour: Rgb, alpha: f32) {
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
                let cover = (radius + 0.5 - away).clamp(0.0, 1.0) as f32 * alpha;
                let pixel = &mut self.pixels[y * self.width + x];
                for (old, new) in pixel.iter_mut().zip(colour) {
                    *old += cover * (new - *old);
                }
            }
        }
    }

    /// A rod from `a` to `b`, `radius` metres thick, lit along its middle.
    fn rod(
        &mut self,
        camera: &Camera,
        [a, b]: [&Vector3<f64>; 2],
        radius: f64,
        (colour, alpha): (Rgb, f32),
    ) {
        let ((from, near), (to, far)) = (camera.see(a), camera.see(b));
        let radius = 0.5 * (near + far) * radius;
        for (share, light) in [(1.0, 0.18), (0.82, 0.45), (0.5, 0.75), (0.2, 1.0)] {
            self.line([from, to], share * radius, colour.map(|c| c * light), alpha);
        }
    }
}

/// The places along the arm that are drawn: the base, shoulder, elbow, wrist and pen tip, each
/// moved by the joints before it.
fn skeleton(arm: &Arm, angles: &Angles) -> [Vector3<f64>; 5] {
    let motions = arm.motions(angles);
    let moved = |by: usize, place: [f64; 3]| position(&motions[by].apply(&point(place)));
    [
        Vector3::zeros(),
        moved(0, JOINTS[1].0),
        moved(1, JOINTS[2].0),
        moved(3, JOINTS[4].0),
        moved(5, PEN),
    ]
}

/// The view of the arm.
fn camera(width: usize, height: usize) -> Camera {
    Camera::new([2.5, -1.75, 1.75], [0.33, 0.0, 0.44], width, height)
}

/// The empty table.
fn draw_table(width: usize, height: usize) -> Canvas {
    let mut canvas = Canvas {
        width,
        height,
        pixels: vec![BACKGROUND; width * height],
    };
    let camera = camera(width, height);
    let [x, y, z] = TABLE;
    let reach = 0.32;
    let lines = 16;
    for k in 0..=200 {
        let across = reach * (f64::from(k) / 100.0 - 1.0);
        let ends = [-reach, reach].map(|r| camera.see(&Vector3::new(x + r, y + across, z)).0);
        canvas.line(ends, 1.6, WOOD, 1.0);
    }
    for k in 0..=lines {
        let across = reach * (2.0 * f64::from(k) / f64::from(lines) - 1.0);
        let along = [-reach, reach].map(|r| camera.see(&Vector3::new(x + r, y + across, z)).0);
        let over = [-reach, reach].map(|r| camera.see(&Vector3::new(x + across, y + r, z)).0);
        canvas.line(along, 0.5, GRID, 0.8);
        canvas.line(over, 0.5, GRID, 0.8);
    }
    canvas
}

/// Draws the curve along `path`, and the arm at each of the `poses`, with how solid it is.
fn draw(arm: &Arm, path: &[Angles], poses: &[(Angles, f32)], canvas: &mut Canvas) {
    let camera = camera(canvas.width, canvas.height);
    let tips: Vec<[f64; 2]> = path
        .iter()
        .map(|angles| {
            camera
                .see(&position(&arm.pen(angles).apply(&point([0.0; 3]))))
                .0
        })
        .collect();
    for pair in tips.windows(2) {
        canvas.line([pair[0], pair[1]], 2.2, INK, 1.0);
    }

    for (angles, alpha) in poses {
        let alpha = *alpha;
        let [base, shoulder, elbow, wrist, tip] = skeleton(arm, angles);
        let foot = Vector3::new(0.0, 0.0, 0.05);
        canvas.rod(&camera, [&base, &foot], 0.13, (JOINT, alpha));
        for (ends, radius) in [
            ([&base, &shoulder], 0.06),
            ([&shoulder, &elbow], 0.045),
            ([&elbow, &wrist], 0.036),
            ([&wrist, &tip], 0.012),
        ] {
            canvas.rod(&camera, ends, radius, (LINK, alpha));
        }
        for (place, radius) in [(&shoulder, 0.075), (&elbow, 0.06), (&wrist, 0.042)] {
            canvas.rod(&camera, [place, place], radius, (JOINT, alpha));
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
    samples: usize,
    width: usize,
    height: usize,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            frames: 1,
            samples: 6000,
            width: 1200,
            height: 800,
            out: "target/robot_arm.bmp".to_owned(),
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
                "--samples" => options.samples = positive(),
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
    let samples = options.samples;
    let (arm, frames) = (Arm::new(), Frames::new());
    check(&arm, &frames);
    println!("A robot arm from six lines, each the join of two points on a joint's axis:");
    for (k, axis) in arm.axes.iter().enumerate() {
        println!("    joint {}  {axis}", k + 1);
    }

    let at = |k: usize| k as f64 / samples as f64;
    let targets: Vec<Rigid> = (0..=samples).map(|k| target(at(k))).collect();
    let target_frames: Vec<Isometry3<f64>> = (0..=samples).map(|k| target_frame(at(k))).collect();
    let (path, steps) = follow(&targets, |target, angles| arm.solve(target, angles));
    let (their_path, their_steps) = follow(&target_frames, |target, angles| {
        frames.solve(target, angles)
    });

    let apart = path
        .iter()
        .flatten()
        .zip(their_path.iter().flatten())
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
    assert!(
        apart < 1e-8,
        "the two solvers found angles {apart} radians apart"
    );
    let miss = path
        .iter()
        .enumerate()
        .map(|(k, angles)| {
            position(&arm.pen(angles).apply(&point([0.0; 3]))) - Vector3::from(flower(at(k)))
        })
        .fold(0.0, |m: f64, gap| m.max(gap.norm()));
    assert!(miss < 1e-9, "the pen strays {miss} m from the flower");
    println!(
        "\n{} poses along a flower, solved for six angles each: the pen is within {miss:.0e} m",
        samples + 1
    );

    let solves = targets.len();
    let forward = micros(solves, || {
        for angles in &path {
            black_box(arm.pen(black_box(angles)));
        }
    });
    let their_forward = micros(solves, || {
        for angles in &path {
            black_box(frames.chain(black_box(angles)));
        }
    });
    let solve = micros(solves, || {
        black_box(follow(&targets, |target, angles| arm.solve(target, angles)));
    });
    let their_solve = micros(solves, || {
        black_box(follow(&target_frames, |target, angles| {
            frames.solve(target, angles)
        }));
    });
    let average = |steps: usize| steps as f64 / solves as f64;
    println!("                          lines and motors   frames (nalgebra)");
    println!("    forward kinematics    {forward:>13.2} µs   {their_forward:>14.2} µs");
    println!("    inverse kinematics    {solve:>13.2} µs   {their_solve:>14.2} µs");
    println!(
        "    Newton steps          {:>13.2}      {:>14.2}",
        average(steps),
        average(their_steps)
    );
    println!(
        "    of a 1 kHz loop       {:>13.1} %    {:>14.1} %",
        solve / 10.0,
        their_solve / 10.0
    );
    println!("    the same angles, to {apart:.0e} radians");

    let table = draw_table(options.width, options.height);
    let still = [(0.60, 0.10), (0.72, 0.18), (0.84, 0.30), (0.96, 1.0)]
        .map(|(t, alpha)| (path[(t * samples as f64) as usize], alpha));
    for index in 0..options.frames {
        let mut canvas = table.clone();
        if options.frames == 1 {
            draw(&arm, &path, &still, &mut canvas);
        } else {
            let now = (index + 1) * samples / options.frames;
            draw(&arm, &path[..=now], &[(path[now], 1.0)], &mut canvas);
        }
        let image = frame_path(&options.out, index, options.frames);
        write_bmp(&image, &canvas)
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", image.display()));
    }
    println!("\n{}: the arm and what it drew", options.out);
}
