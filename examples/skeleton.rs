//! A meadow of jointed arms, every joint a motor: forward kinematics as batched motor products,
//! poses blended with the closed-form logarithm, and both timed against 4×4 matrices.
//!
//! In projective geometric algebra (PGA3D, signature (3, 0, 1)) a rigid motion is a motor: eight
//! numbers, where a homogeneous matrix has sixteen. Three facts carry this example:
//!
//! * Motors compose with the geometric product. An arm is a chain of joints, each one "turn, then
//!   step along the bone", and the frame at the end of bone j is `W(j) = W(j - 1) * L(j)`. With
//!   one batch per joint level holding that joint of every arm, a pose of the whole crowd is one
//!   batched product per level, on any [`Backend`].
//! * A motor has a closed-form logarithm. `log(M)` is a line (the screw axis, weighted by angle
//!   and pitch), so `exp(t * log(M))` is the same screw motion done part of the way, and
//!   `A * exp(t * log(~A * B))` moves from pose A to pose B along one screw. No matrix logarithm
//!   or decomposition is involved. The library's `log` is closed form. Its `exp` is closed form
//!   only for a line through the origin or at infinity and sums a series for any other, so this
//!   file writes the closed form out from the library's products (`exp_line`) and times both.
//! * A joint's position is its frame applied to the origin, a sandwich product `W o ~W`.
//!
//! Each arm has two key poses, upright and curled, and a wave crossing the meadow chooses how far
//! between them every joint is. The picture is one frame of that wave.
//!
//! What this example shows, and what it does not:
//!
//! * Nothing here is unique to this library's algebra: any PGA3D library has motors, `exp` and
//!   `log`. What is specific is that the same batched code runs on one thread, on every core, with
//!   explicit SIMD, or on a GPU, by changing the backend.
//! * It times motor composition against `glam` matrices on one thread, and the motor logarithm
//!   against the usual matrix route (decompose to a quaternion and a translation, slerp one and
//!   lerp the other), and prints every number whichever way it falls. The two interpolations are
//!   different paths with the same ends: the screw keeps each bone's length, while lerping a
//!   translation that was rotated with the joint cuts the corner. The example measures that too.
//!
//! Every pose is checked against a matrix chain built with `glam` from the same joint angles.
//!
//! Run with `cargo run --release --example skeleton`, which writes `target/skeleton.bmp`.
//! Options: `--arms N` and `--joints N` (the crowd), `--width N --height N` (the image),
//! `--frames N` (one period of the wave as N images), `--out PATH`, and `--backend cpu|simd|gpu`
//! (the last two need `--features simd` and `--features gpu`; `--features rayon` runs `cpu` and
//! `simd` on every core). The GPU keeps batches below 20,000 elements on the CPU, so it needs at
//! least that many arms to do any work.

use std::env;
use std::f32::consts::TAU;
use std::fs;
use std::hint::black_box;
use std::io;
use std::mem::size_of;
use std::ops::Mul;
use std::path::Path;
use std::time::{Duration, Instant};

use glam::{Affine3A, Mat4, Quat, Vec3};
#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, CpuBackend, Grades, Motor, Multivector, Pga3, Product,
};

/// A rigid motion as a motor.
type Rigid = Motor<f32, Pga3>;

/// The distance between neighbouring arms.
const SPACING: f32 = 0.3;
/// The direction the wave travels in, as an angle in the ground plane.
const WIND: f32 = 0.5;
/// How long each backend runs before it is timed, so that clocks and caches settle.
const WARM_UP: Duration = Duration::from_millis(250);

// ---------------------------------------------------------------------------------------------
// The crowd
// ---------------------------------------------------------------------------------------------

/// A number in [0, 1) that depends only on `seed`.
fn noise(seed: u64) -> f32 {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 40) as f32 / (1_u64 << 24) as f32
}

/// A number in [-1, 1) that depends only on `seed`.
fn signed_noise(seed: u64) -> f32 {
    2.0 * noise(seed) - 1.0
}

/// Arms on a square grid. Per-joint data is stored arm by arm: joint j of arm i is at
/// `i * joints + j`.
struct Crowd {
    arms: usize,
    joints: usize,
    /// Where each arm stands: x, y, and the direction it faces.
    spots: Vec<[f32; 3]>,
    /// The length of each arm's bones.
    bones: Vec<f32>,
    /// Each joint's rotation in the upright pose, as an axis scaled by its angle.
    upright: Vec<Vec3>,
    /// Each joint's rotation in the curled pose.
    curled: Vec<Vec3>,
}

impl Crowd {
    fn new(arms: usize, joints: usize) -> Self {
        let side = (arms as f32).sqrt().ceil() as usize;
        let seed = |arm: usize, stream: usize| (arm * 64 + stream) as u64;
        let spots = (0..arms)
            .map(|arm| {
                let centred = |cell: usize, stream| {
                    let jitter = 0.35 * signed_noise(seed(arm, stream));
                    (cell as f32 + 0.5 - 0.5 * side as f32 + jitter) * SPACING
                };
                let heading = WIND + 0.5 * signed_noise(seed(arm, 2));
                [centred(arm % side, 0), centred(arm / side, 1), heading]
            })
            .collect();
        let bones = (0..arms)
            .map(|arm| (1.0 + 0.6 * noise(seed(arm, 3))) / joints as f32)
            .collect();
        // The same curl whatever the number of joints.
        let per_joint = 12.0 / joints as f32;
        let mut upright = Vec::with_capacity(arms * joints);
        let mut curled = Vec::with_capacity(arms * joints);
        for arm in 0..arms {
            let strength = 0.75 + 0.45 * noise(seed(arm, 4));
            for joint in 0..joints {
                let wobble = |stream: usize| signed_noise(seed(arm, 8 + 4 * joint + stream));
                let along = joint as f32 / joints as f32;
                upright.push(0.05 * per_joint * Vec3::new(wobble(0), wobble(1), wobble(2)));
                // Bend about the arm's own y axis, more toward the tip, and twist about the bone.
                let bend = strength * (0.09 + 0.33 * along) * per_joint;
                curled.push(Vec3::new(
                    0.03 * per_joint * wobble(3),
                    bend,
                    0.1 * per_joint,
                ));
            }
        }
        Self {
            arms,
            joints,
            spots,
            bones,
            upright,
            curled,
        }
    }

    /// How far from upright (0) to curled (1) every joint is when the wave is at `phase`.
    fn blend(&self, phase: f32) -> Vec<f32> {
        let (sin, cos) = WIND.sin_cos();
        let mut t = Vec::with_capacity(self.arms * self.joints);
        for [x, y, _] in &self.spots {
            let along = x * cos + y * sin;
            let across = y * cos - x * sin;
            let wave = 0.3 * along + 1.2 * (0.11 * across).sin() - phase;
            for joint in 0..self.joints {
                // The wave reaches the tip a little after the root.
                let s = 0.5 + 0.5 * (wave - 1.2 * joint as f32 / self.joints as f32).sin();
                t.push(s * s * (3.0 - 2.0 * s));
            }
        }
        t
    }

    /// The bone length of the arm that owns joint `index`.
    fn bone(&self, index: usize) -> f32 {
        self.bones[index / self.joints]
    }
}

// ---------------------------------------------------------------------------------------------
// One joint, as a motor and as a matrix
// ---------------------------------------------------------------------------------------------

/// "Turn by `rotation`, then step `bone` along the turned z axis", as a motor. `*` composes right
/// to left, like matrices.
fn joint_motor(rotation: Vec3, bone: f32) -> Rigid {
    Rigid::new_rotation_motor(rotation.x, rotation.y, rotation.z)
        * Rigid::new_translation_motor(0.0, 0.0, bone)
}

/// The same joint as a matrix.
fn joint_matrix(rotation: Quat, bone: f32) -> Mat4 {
    Mat4::from_quat(rotation) * Mat4::from_translation(Vec3::new(0.0, 0.0, bone))
}

/// Where a motor takes the origin.
fn tip(motor: &Rigid) -> Vec3 {
    let point = motor.apply(&Multivector::<f32, Pga3>::new_point(0.0, 0.0, 0.0));
    // A point stores w, -z, y and -x on e123, e124, e134 and e234.
    Vec3::new(
        -point.get(BladeIndex::E234),
        point.get(BladeIndex::E134),
        -point.get(BladeIndex::E124),
    ) / point.get(BladeIndex::E123)
}

/// The key poses of a crowd in both representations.
struct Keys {
    /// Each arm's placement on the ground.
    base_motors: Vec<Rigid>,
    base_matrices: Vec<Mat4>,
    /// Every joint in the upright and the curled pose.
    motors: [Vec<Rigid>; 2],
    matrices: [Vec<Mat4>; 2],
}

impl Keys {
    fn new(crowd: &Crowd) -> Self {
        let base_motors = crowd.spots.iter().map(|[x, y, heading]| {
            Rigid::new_translation_motor(*x, *y, 0.0)
                * Rigid::new_rotation_motor(0.0, 0.0, *heading)
        });
        let base_matrices = crowd.spots.iter().map(|[x, y, heading]| {
            Mat4::from_translation(Vec3::new(*x, *y, 0.0)) * Mat4::from_rotation_z(*heading)
        });
        let motors = |pose: &[Vec3]| -> Vec<Rigid> {
            let joints = pose.iter().enumerate();
            joints
                .map(|(index, rotation)| joint_motor(*rotation, crowd.bone(index)))
                .collect()
        };
        let matrices = |pose: &[Vec3]| -> Vec<Mat4> {
            let joints = pose.iter().enumerate();
            joints
                .map(|(index, r)| joint_matrix(Quat::from_scaled_axis(*r), crowd.bone(index)))
                .collect()
        };
        Self {
            base_motors: base_motors.collect(),
            base_matrices: base_matrices.collect(),
            motors: [motors(&crowd.upright), motors(&crowd.curled)],
            matrices: [matrices(&crowd.upright), matrices(&crowd.curled)],
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------------------------

/// The exponential of a line (a PGA3D bivector) in closed form.
///
/// A line `B` squares to `-a² + p I`, with `I` the pseudoscalar e1234 and `I² = 0`. Splitting it
/// as `B = (1 + u I) L` with `L² = -a²` and `u = -p / 2a²` gives two factors that commute, so
/// `exp(B) = exp(L) exp(u I L) = cos a + s B + u (cos a - s) B I + (s p / 2) I`, where
/// `s = sin a / a`. The library's own `exp` has the closed form only when `p I` is not stored (a
/// line through the origin or at infinity) and otherwise sums a series; [`interpolation`] checks
/// this against it.
fn exp_line(line: &Rigid) -> Rigid {
    let square = line * line;
    let angle_squared = -square.scalar();
    if angle_squared < 1e-12 {
        // A translation, or nearly one: the series is short and exact.
        return line.exp();
    }
    let angle = angle_squared.sqrt();
    let (sin, cos) = angle.sin_cos();
    let s = sin / angle;
    let pitch = square.pseudoscalar();
    let u = -pitch / (2.0 * angle_squared);
    let pseudoscalar = Rigid::from_dual_quaternion(0.0, 0.0, 0.0, 1.0);
    line * s + cos + (line * &pseudoscalar) * (u * (cos - s)) + pseudoscalar * (0.5 * s * pitch)
}

/// The motor a fraction `t` of the way from `a` to `b` along the screw that joins them:
/// `a * exp(t * log(~a * b))`.
fn screw(a: &Rigid, b: &Rigid, t: f32) -> Rigid {
    a * exp_line(&((a.reversed() * b).log() * t))
}

/// [`screw`] with the library's `exp`.
fn screw_by_series(a: &Rigid, b: &Rigid, t: f32) -> Rigid {
    a * ((a.reversed() * b).log() * t).exp()
}

/// The usual matrix route: decompose both into a rotation and a translation, slerp the first and
/// lerp the second. The same ends as [`screw`], by another path.
fn slerp_lerp(a: &Mat4, b: &Mat4, t: f32) -> Mat4 {
    let (_, rotation_a, translation_a) = a.to_scale_rotation_translation();
    let (_, rotation_b, translation_b) = b.to_scale_rotation_translation();
    Mat4::from_rotation_translation(
        rotation_a.slerp(rotation_b, t),
        translation_a.lerp(translation_b, t),
    )
}

/// Every joint's matrix with the rotation slerped and the bone applied after it. For a joint
/// that turns and then steps, the screw from one pose to the other is a turn about the joint, so
/// this is the same motion as [`screw`], computed without the algebra.
fn turned_joints(crowd: &Crowd, t: &[f32]) -> Vec<Mat4> {
    let poses = crowd.upright.iter().zip(&crowd.curled).zip(t).enumerate();
    poses
        .map(|(index, ((upright, curled), t))| {
            let rotation =
                Quat::from_scaled_axis(*upright).slerp(Quat::from_scaled_axis(*curled), *t);
            joint_matrix(rotation, crowd.bone(index))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Forward kinematics
// ---------------------------------------------------------------------------------------------

/// The frames of every arm with matrices: `world[i * joints + j]` is the frame at the end of
/// bone j of arm i.
fn chain_matrices<M: Copy + Mul<Output = M>>(
    base: &[M],
    local: &[M],
    joints: usize,
    world: &mut [M],
) {
    let arms = base.iter().zip(local.chunks_exact(joints));
    for ((base, local), world) in arms.zip(world.chunks_exact_mut(joints)) {
        let mut frame = *base;
        for (joint, out) in local.iter().zip(world) {
            frame = frame * *joint;
            *out = frame;
        }
    }
}

/// The same frames level by level, the order the batches work in: `world[j][i]` is the frame at
/// the end of bone j of arm i, and every arm's bone j is done before any arm's bone j + 1.
fn chain_matrix_levels<M: Copy + Mul<Output = M>>(
    base: &[M],
    local: &[Vec<M>],
    world: &mut [Vec<M>],
) {
    for (level, joints) in local.iter().enumerate() {
        let (done, rest) = world.split_at_mut(level);
        let previous = done.last().map_or(base, Vec::as_slice);
        for ((out, frame), joint) in rest[0].iter_mut().zip(previous).zip(joints) {
            *out = *frame * *joint;
        }
    }
}

/// The times to compose every chain with matrices of type `M` on one thread, arm by arm and level
/// by level.
fn time_matrices<M: Copy + Mul<Output = M>>(
    base: &[M],
    local: &[M],
    joints: usize,
) -> [Duration; 2] {
    let mut world = local.to_vec();
    let by_arm = settled(20, || {
        chain_matrices(base, local, joints, &mut world);
        black_box(&world);
    });
    let local: Vec<Vec<M>> = (0..joints)
        .map(|joint| local.iter().skip(joint).step_by(joints).copied().collect())
        .collect();
    let mut world = local.clone();
    let by_level = settled(20, || {
        chain_matrix_levels(base, &local, &mut world);
        black_box(&world);
    });
    [by_arm, by_level]
}

/// One batch per level of the chain: the arms' placements, then joint 0 of every arm, joint 1,
/// and so on.
fn levels(base: &[Rigid], local: &[Rigid], joints: usize) -> Vec<Batch<f32, Pga3>> {
    let mut levels = vec![Batch::from_values(Pga3::default(), base)];
    for joint in 0..joints {
        let level: Vec<&Rigid> = local.iter().skip(joint).step_by(joints).collect();
        levels.push(Batch::from_values(Pga3::default(), &level));
    }
    levels
}

/// The frames of every arm with motors, held by a backend.
struct Chain<B: Backend<f32>> {
    local: Vec<B::Buffer<Pga3>>,
    /// `world[k]` is the product of levels 0 to k: the frame at the end of bone k - 1.
    world: Vec<B::Buffer<Pga3>>,
}

impl<B: Backend<f32>> Chain<B> {
    fn new(backend: &B, levels: &[Batch<f32, Pga3>]) -> Self {
        let local: Vec<_> = levels.iter().map(|level| backend.upload(level)).collect();
        let mut world = vec![backend.upload(&levels[0])];
        for level in &local[1..] {
            let previous = world.last().expect("the chain has a first level");
            world.push(backend.product(Product::Geometric, previous, level));
        }
        backend.finish();
        Self { local, world }
    }

    /// Composes the chain again into the buffers it already has: one batched geometric product
    /// per joint level.
    fn compose(&mut self, backend: &B) {
        for k in 1..self.world.len() {
            let (done, rest) = self.world.split_at_mut(k);
            backend.product_into(
                Product::Geometric,
                &done[k - 1],
                &self.local[k],
                &mut rest[0],
            );
        }
        backend.finish();
    }

    /// Where every frame takes the origin: `positions[k][i]` is the end of bone k - 1 of arm i,
    /// and `positions[0][i]` is where the arm stands.
    fn positions(&self, backend: &B) -> Vec<Vec<Vec3>> {
        let arms = backend.download(&self.world[0]).len();
        let origin = Multivector::<f32, Pga3>::new_point(0.0, 0.0, 0.0);
        let origins = backend.upload(&Batch::from_values(Pga3::default(), &vec![origin; arms]));
        // Queue every sandwich first, so a GPU runs them in one submission.
        let moved: Vec<_> = self
            .world
            .iter()
            .map(|frames| backend.sandwich_kept(frames, &origins, Grades::only(3)))
            .collect();
        moved
            .iter()
            .map(|points| euclidean(&backend.download(points)))
            .collect()
    }
}

/// The coordinates of a batch of points; a plane the batch does not store is zero.
fn euclidean(points: &Batch<f32, Pga3>) -> Vec<Vec3> {
    let zeros = vec![0.0; points.len()];
    let plane = |index| points.plane(index).unwrap_or(&zeros);
    let (w, z, y, x) = (
        plane(BladeIndex::E123),
        plane(BladeIndex::E124),
        plane(BladeIndex::E134),
        plane(BladeIndex::E234),
    );
    (0..points.len())
        .map(|i| Vec3::new(-x[i], y[i], -z[i]) / w[i])
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------------------------

/// The shortest of `runs` runs of `work`.
fn best_of(runs: usize, mut work: impl FnMut()) -> Duration {
    let run = |work: &mut dyn FnMut()| {
        let start = Instant::now();
        work();
        start.elapsed()
    };
    (0..runs)
        .map(|_| run(&mut work))
        .min()
        .expect("at least one run")
}

/// Runs `work` until [`WARM_UP`] has passed, then returns the shortest of `runs` runs.
fn settled(runs: usize, mut work: impl FnMut()) -> Duration {
    let start = Instant::now();
    while start.elapsed() < WARM_UP {
        work();
    }
    best_of(runs, work)
}

/// The time to compose the chain on `backend`, with the data already in the backend.
fn time_chain<B: Backend<f32>>(backend: &B, levels: &[Batch<f32, Pga3>]) -> Duration {
    let mut chain = Chain::new(backend, levels);
    settled(20, || {
        chain.compose(backend);
        black_box(&chain.world);
    })
}

fn milliseconds(time: Duration) -> f64 {
    1e3 * time.as_secs_f64()
}

/// "1.4× faster" or "2.0× slower", describing `ours`.
fn against(ours: Duration, theirs: Duration) -> String {
    let ratio = theirs.as_secs_f64() / ours.as_secs_f64();
    if ratio >= 1.0 {
        format!("{ratio:.1}× faster")
    } else {
        format!("{:.1}× slower", 1.0 / ratio)
    }
}

// ---------------------------------------------------------------------------------------------
// The measurements and the checks
// ---------------------------------------------------------------------------------------------

/// Interpolates every joint both ways, times and compares them, and returns the motors.
fn interpolation(crowd: &Crowd, keys: &Keys, t: &[f32]) -> Vec<Rigid> {
    let count = t.len();
    let [upright, curled] = &keys.motors;
    let [upright_matrix, curled_matrix] = &keys.matrices;

    let mut motors = Vec::new();
    let motor_time = best_of(3, || {
        let pairs = upright.iter().zip(curled).zip(t);
        motors = pairs.map(|((a, b), t)| screw(a, b, *t)).collect();
    });
    let mut by_series = Vec::new();
    let series_time = best_of(3, || {
        let pairs = upright.iter().zip(curled).zip(t);
        by_series = pairs.map(|((a, b), t)| screw_by_series(a, b, *t)).collect();
    });
    let mut matrices = Vec::new();
    let matrix_time = best_of(3, || {
        let pairs = upright_matrix.iter().zip(curled_matrix).zip(t);
        matrices = pairs.map(|((a, b), t)| slerp_lerp(a, b, *t)).collect();
    });

    // The closed-form exponential written in this file agrees with the library's series.
    let mut closed_form_error = 0.0_f32;
    for (closed, series) in motors.iter().zip(&by_series) {
        let difference = closed - series;
        let largest = difference
            .coefficients()
            .iter()
            .fold(0.0_f32, |m, c| m.max(c.abs()));
        closed_form_error = closed_form_error.max(largest);
    }
    assert!(
        closed_form_error < 1e-5,
        "the closed-form exp differs from the library's by {closed_form_error}"
    );

    let per_joint = |time: Duration| 1e9 * time.as_secs_f64() / count as f64;
    let row = |name: &str, time: Duration| {
        println!(
            "    {name:<46}{:8.2} ms  {:5.0} ns per joint",
            milliseconds(time),
            per_joint(time)
        );
    };
    println!("Pose interpolation, {count} joints, one value at a time on one thread (best of 3):");
    row("motors, A exp(t log(~A B)), the library's exp", series_time);
    row("motors, the same with exp in closed form", motor_time);
    row("glam Mat4, decompose + slerp + lerp", matrix_time);
    println!(
        "    The motor route is {} than the matrix route with the library's exp, which sums",
        against(series_time, matrix_time)
    );
    println!(
        "    a series for a line off the origin, and {} with the closed form written in this",
        against(motor_time, matrix_time)
    );
    println!(
        "    file (the two agree within {closed_form_error:.0e}). Both run one value at a time:"
    );
    println!("    there is no batched log or exp.");

    // The two routes share their ends.
    for (index, (a, b)) in upright.iter().zip(curled).enumerate().take(1000) {
        for (t, (motor, matrix)) in [(a, &upright_matrix[index]), (b, &curled_matrix[index])]
            .into_iter()
            .enumerate()
        {
            let t = t as f32;
            let ends = [
                tip(&screw(a, b, t)),
                slerp_lerp(&upright_matrix[index], &curled_matrix[index], t)
                    .w_axis
                    .truncate(),
                tip(motor),
                matrix.w_axis.truncate(),
            ];
            let apart = ends
                .iter()
                .fold(0.0_f32, |m, end| m.max(end.distance(ends[0])));
            assert!(
                apart < 1e-5,
                "joint {index} at t = {t}: the routes end {apart} apart"
            );
        }
    }

    // Between the ends they differ. A joint's translation here has been turned with the joint,
    // so lerping it moves the bone's tip along a chord, and the bone gets shorter on the way.
    let mut shortest = 1.0_f32;
    let mut screw_error = 0.0_f32;
    let mut farthest = 0.0_f32;
    for (index, (motor, matrix)) in motors.iter().zip(&matrices).enumerate() {
        let bone = crowd.bone(index);
        let lerped = matrix.w_axis.truncate();
        shortest = shortest.min(lerped.length() / bone);
        let screwed = tip(motor);
        screw_error = screw_error.max((screwed.length() / bone - 1.0).abs());
        farthest = farthest.max(screwed.distance(lerped) / bone);
    }
    assert!(
        screw_error < 1e-4,
        "a screw between two poses of a joint changed its bone's length by {screw_error}"
    );
    println!("    They are different paths between the same poses. The screw keeps every bone's");
    println!(
        "    length (within {screw_error:.0e}); slerp + lerp shortens a bone to as little as {:.1}% and",
        100.0 * shortest
    );
    println!(
        "    puts its tip up to {:.1}% of a bone away from the screw's. A rig that stores each",
        100.0 * farthest
    );
    println!("    translation before its rotation would see no difference for a pure joint turn.");
    motors
}

/// Checks the motor chain against a matrix chain of the same motions.
fn check(crowd: &Crowd, keys: &Keys, t: &[f32], positions: &[Vec<Vec3>]) -> f32 {
    let joints = crowd.joints;
    let mut world = vec![Mat4::IDENTITY; t.len()];
    chain_matrices(
        &keys.base_matrices,
        &turned_joints(crowd, t),
        joints,
        &mut world,
    );
    let mut worst = 0.0_f32;
    for arm in 0..crowd.arms {
        for joint in 0..joints {
            let expected = world[arm * joints + joint].w_axis.truncate();
            let found = positions[joint + 1][arm];
            worst = worst.max(found.distance(expected));
            let bone = found.distance(positions[joint][arm]);
            assert!(
                (bone / crowd.bones[arm] - 1.0).abs() < 2e-2,
                "bone {joint} of arm {arm} has length {bone}, not {}",
                crowd.bones[arm]
            );
        }
    }
    assert!(
        worst < 2e-3,
        "the motor chain and the matrix chain place a joint {worst} apart"
    );
    worst
}

/// Times the composition of the whole crowd's chains with motors and with matrices.
fn composition<B: Backend<f32>>(
    backend: &B,
    name: &str,
    single_threaded: bool,
    crowd: &Crowd,
    keys: &Keys,
    local: &[Rigid],
    t: &[f32],
) {
    let count = t.len();
    let joints = crowd.joints;
    println!(
        "Forward kinematics, {count} compositions ({} arms × {joints} joints), data in place \
         (best of 20):",
        crowd.arms
    );
    let row = |name: &str, bytes: usize, time: Duration| {
        println!(
            "    {name:<44}{:7.2} ms  {:5.0} M/s  {bytes} bytes per motion",
            milliseconds(time),
            1e-6 * count as f64 / time.as_secs_f64()
        );
    };

    // Matrices in both orders, so that the baseline is the faster one on this machine.
    let orders = ["arm by arm", "level by level"];
    let matrices = turned_joints(crowd, t);
    let times = time_matrices(&keys.base_matrices, &matrices, joints);
    for (order, time) in orders.iter().zip(times) {
        let name = format!("glam Mat4, {order}, 1 thread");
        row(&name, size_of::<Mat4>(), time);
    }
    let mat4 = times[0].min(times[1]);

    let affine = |matrices: &[Mat4]| -> Vec<Affine3A> {
        matrices.iter().copied().map(Affine3A::from_mat4).collect()
    };
    let times = time_matrices(&affine(&keys.base_matrices), &affine(&matrices), joints);
    for (order, time) in orders.iter().zip(times) {
        let name = format!("glam Affine3A, {order}, 1 thread");
        row(&name, size_of::<Affine3A>(), time);
    }
    let affine = times[0].min(times[1]);

    let levels = levels(&keys.base_motors, local, joints);
    let motor_bytes = 8 * size_of::<f32>();
    let scalar = time_chain(&CpuBackend::single_threaded(), &levels);
    row("Seagrass CpuBackend, 1 thread", motor_bytes, scalar);
    #[cfg_attr(not(feature = "simd"), expect(unused_mut, reason = "set with SIMD"))]
    let mut best = ("CpuBackend", scalar);
    #[cfg(feature = "simd")]
    {
        let simd = SimdBackend::single_threaded();
        let time = time_chain(&simd, &levels);
        let set = simd.instruction_set();
        row(
            &format!("Seagrass SimdBackend ({set}), 1 thread"),
            motor_bytes,
            time,
        );
        if time < best.1 {
            best = ("SimdBackend", time);
        }
    }
    let selected = (!single_threaded).then(|| {
        let time = time_chain(backend, &levels);
        row(&format!("Seagrass {name}"), motor_bytes, time);
        time
    });

    let (best_name, best) = best;
    println!(
        "    On one thread, motors on {best_name} compose {} than the faster glam Mat4 row",
        against(best, mat4)
    );
    println!(
        "    and {} than the faster glam Affine3A row.",
        against(best, affine)
    );
    let claim = "BENCHMARKS.md has SimdBackend 1.2 to 1.4× faster than glam Mat4 on one thread";
    if cfg!(feature = "simd") {
        let verdict = if best < mat4 {
            "this run agrees"
        } else {
            "this run does not reproduce it"
        };
        println!("    {claim}: {verdict}.");
    } else {
        println!("    {claim};");
        println!("    this build has no SIMD backend (add --features simd -- --backend simd).");
    }
    if let Some(time) = selected {
        println!(
            "    {name} is {} than glam Mat4 on one thread,",
            against(time, mat4)
        );
        println!("    which compares hardware, not algorithms.");
    }
}

// ---------------------------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------------------------

/// A point of an arm on the screen.
#[derive(Clone, Copy)]
struct Vertex {
    x: f32,
    y: f32,
    depth: f32,
    /// The arm's radius here, in world units.
    radius: f32,
    color: Vec3,
}

/// A pinhole camera and the depth-tested image it draws into.
struct Canvas {
    width: usize,
    height: usize,
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    /// Pixels per unit at depth 1.
    focal: f32,
    color: Vec<Vec3>,
    depth: Vec<f32>,
}

const WATER: Vec3 = Vec3::new(0.01, 0.045, 0.09);

impl Canvas {
    fn new(width: usize, height: usize, extent: f32) -> Self {
        let eye = Vec3::new(0.35 * extent, -1.25 * extent, 0.42 * extent);
        let target = Vec3::new(-0.05 * extent, -0.25 * extent, 0.0);
        let forward = (target - eye).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let background = |index: usize| {
            let down = (index / width) as f32 / height as f32;
            WATER.lerp(Vec3::new(0.02, 0.1, 0.13), down)
        };
        Self {
            width,
            height,
            eye,
            forward,
            right,
            up: right.cross(forward),
            focal: 0.5 * width as f32 / (0.5 * 40.0_f32.to_radians()).tan(),
            color: (0..width * height).map(background).collect(),
            depth: vec![f32::INFINITY; width * height],
        }
    }

    /// The point on the screen, or `None` if it is behind the camera.
    fn project(&self, point: Vec3, radius: f32, color: Vec3) -> Option<Vertex> {
        let offset = point - self.eye;
        let depth = offset.dot(self.forward);
        (depth > 0.2).then(|| Vertex {
            x: 0.5 * self.width as f32 + offset.dot(self.right) / depth * self.focal,
            y: 0.5 * self.height as f32 - offset.dot(self.up) / depth * self.focal,
            depth,
            radius,
            color,
        })
    }

    /// Draws a sphere, shaded from its centre to its rim, where it is the nearest thing so far.
    fn sphere(&mut self, at: Vertex) {
        let radius = (at.radius * self.focal / at.depth).max(0.71);
        let pixels = |centre: f32, limit: usize| {
            let first = (centre - radius).floor().max(0.0) as usize;
            let last = ((centre + radius).ceil().max(0.0) as usize).min(limit);
            first..last
        };
        let fog = (-at.depth / 55.0).exp();
        for line in pixels(at.y, self.height) {
            for column in pixels(at.x, self.width) {
                let (dx, dy) = (column as f32 + 0.5 - at.x, line as f32 + 0.5 - at.y);
                let off_centre = (dx * dx + dy * dy) / (radius * radius);
                if off_centre > 1.0 {
                    continue;
                }
                let bulge = (1.0 - off_centre).sqrt();
                let depth = at.depth - bulge * at.radius;
                let pixel = line * self.width + column;
                if depth < self.depth[pixel] {
                    self.depth[pixel] = depth;
                    self.color[pixel] = WATER.lerp(at.color * (0.3 + 0.7 * bulge), fog);
                }
            }
        }
    }

    /// Draws a bone as spheres close enough together to read as a tube.
    fn bone(&mut self, from: Vertex, to: Vertex) {
        let (width, height) = (self.width as f32, self.height as f32);
        let outside = |low: f32, high: f32, limit: f32| high < -50.0 || low > limit + 50.0;
        if outside(from.x.min(to.x), from.x.max(to.x), width)
            || outside(from.y.min(to.y), from.y.max(to.y), height)
        {
            return;
        }
        let length = (to.x - from.x).hypot(to.y - from.y);
        let radius = from.radius.min(to.radius) * self.focal / from.depth.max(to.depth);
        let steps = ((length / (0.4 * radius).max(0.5)).ceil() as usize).clamp(1, 2000);
        for step in 0..=steps {
            let t = step as f32 / steps as f32;
            let mix = |a: f32, b: f32| a + (b - a) * t;
            self.sphere(Vertex {
                x: mix(from.x, to.x),
                y: mix(from.y, to.y),
                depth: mix(from.depth, to.depth),
                radius: mix(from.radius, to.radius),
                color: from.color.lerp(to.color, t),
            });
        }
    }

    /// The image at half the size, each pixel the mean of four.
    fn halved(&self) -> Vec<Vec3> {
        let (width, height) = (self.width / 2, self.height / 2);
        let pixel = |index: usize| {
            let (column, line) = (2 * (index % width), 2 * (index / width));
            let at = |dx: usize, dy: usize| self.color[(line + dy) * self.width + column + dx];
            0.25 * (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1))
        };
        (0..width * height).map(pixel).collect()
    }
}

/// Draws every arm: dark at the root, green where upright and gold where curled.
fn draw(crowd: &Crowd, t: &[f32], positions: &[Vec<Vec3>], options: &Options) -> Vec<Vec3> {
    let extent = 0.5 * (crowd.arms as f32).sqrt().ceil() * SPACING;
    let mut canvas = Canvas::new(2 * options.width, 2 * options.height, extent);
    let joints = crowd.joints;
    for arm in 0..crowd.arms {
        let shade = 0.75 + 0.5 * noise((arm * 64 + 5) as u64);
        let vertex = |level: usize| {
            let along = level as f32 / joints as f32;
            let curl = t[arm * joints + level.min(joints - 1)];
            let lit = Vec3::new(0.12, 0.75, 0.45).lerp(Vec3::new(1.0, 0.72, 0.15), curl);
            let color = Vec3::new(0.01, 0.07, 0.07).lerp(lit, along.powf(0.8)) * shade;
            let radius = crowd.bones[arm] * joints as f32 * (0.03 - 0.018 * along);
            canvas.project(positions[level][arm], radius, color)
        };
        let vertices: Vec<Option<Vertex>> = (0..=joints).map(vertex).collect();
        for pair in vertices.windows(2) {
            if let [Some(from), Some(to)] = pair {
                canvas.bone(*from, *to);
            }
        }
    }
    canvas.halved()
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
        for color in &image[line * width..(line + 1) * width] {
            let byte = |c: f32| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
            bytes.extend_from_slice(&[byte(color.z), byte(color.y), byte(color.x)]);
        }
        bytes.resize(bytes.len() + stride - 3 * width, 0);
    }
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    fs::write(path, bytes)
}

// ---------------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------------

struct Options {
    arms: usize,
    joints: usize,
    width: usize,
    height: usize,
    frames: usize,
    backend: String,
    out: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            arms: 40_000,
            joints: 12,
            width: 960,
            height: 540,
            frames: 1,
            backend: "cpu".to_owned(),
            out: "target/skeleton.bmp".to_owned(),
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
                "--arms" => options.arms = number(),
                "--joints" => options.joints = number(),
                "--width" => options.width = number(),
                "--height" => options.height = number(),
                "--frames" => options.frames = number(),
                "--backend" => options.backend = text,
                "--out" => options.out = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// Poses the crowd, measures and checks the first frame, and draws every frame.
///
/// `single_threaded` says that `backend` is one the composition table times anyway.
fn run<B: Backend<f32>>(backend: &B, name: &str, single_threaded: bool, options: &Options) {
    let crowd = Crowd::new(options.arms, options.joints);
    let keys = Keys::new(&crowd);
    let [upright, curled] = &keys.motors;
    println!(
        "{} arms of {} joints: {} joint motors per pose\n",
        crowd.arms,
        crowd.joints,
        upright.len()
    );

    for index in 0..options.frames {
        let t = crowd.blend(TAU * index as f32 / options.frames as f32);
        let start = Instant::now();
        let local: Vec<Rigid> = if index == 0 {
            let local = interpolation(&crowd, &keys, &t);
            println!();
            composition(backend, name, single_threaded, &crowd, &keys, &local, &t);
            println!();
            local
        } else {
            let pairs = upright.iter().zip(curled).zip(&t);
            pairs.map(|((a, b), t)| screw(a, b, *t)).collect()
        };

        let posing = Instant::now();
        let chain = Chain::new(backend, &levels(&keys.base_motors, &local, crowd.joints));
        let positions = chain.positions(backend);
        let posed = posing.elapsed();
        let worst = check(&crowd, &keys, &t, &positions);
        if index == 0 {
            println!("Check: on {name}, every joint of the motor chain is within {worst:.1e}");
            println!(
                "of the glam matrix chain (arms are 1 to 1.6 long, up to {:.0} from the origin).",
                {
                    let far = crowd.spots.iter().map(|[x, y, _]| x.hypot(*y));
                    far.fold(0.0_f32, f32::max)
                }
            );
            println!(
                "A matrix holds its position in its last column; a motor needs one more sandwich \
                 with the origin."
            );
            println!(
                "Uploading, composing, that sandwich and the download took {:.2} ms, run once",
                milliseconds(posed)
            );
            println!("(on a GPU that includes compiling shaders).\n");
        }

        let image = draw(&crowd, &t, &positions, options);
        let path = if options.frames == 1 {
            options.out.clone()
        } else {
            let stem = Path::new(&options.out).with_extension("");
            format!("{}_{index:03}.bmp", stem.display())
        };
        write_bmp(Path::new(&path), options.width, options.height, &image)
            .unwrap_or_else(|error| panic!("cannot write {path}: {error}"));
        println!(
            "{path}: {} bones in {:.2?}{}",
            local.len(),
            start.elapsed(),
            if index == 0 {
                ", measurements included"
            } else {
                ""
            }
        );
    }
}

fn main() {
    let options = Options::parse();
    println!("PGA3D, signature (3, 0, 1): a rigid motion is a motor of 8 numbers");
    let single_threaded = !cfg!(feature = "rayon");
    match options.backend.as_str() {
        "cpu" => {
            let name = if single_threaded {
                "CpuBackend"
            } else {
                "CpuBackend on every core"
            };
            run(&CpuBackend::parallel(), name, single_threaded, &options);
        }
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let cores = if single_threaded {
                ""
            } else {
                " on every core"
            };
            let name = format!("SimdBackend ({}){cores}", backend.instruction_set());
            run(&backend, &name, single_threaded, &options);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            run(&backend, &name, false, &options);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
