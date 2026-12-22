//! Reconstruct a room from one simulated clap. The solver gets six known microphone
//! positions and seven arrival times per microphone, in a different order at each one.
//! It knows when the clap happened and how fast sound travels. It has no room plan.
//!
//! Unfold a reflected path across its wall. It becomes a straight path from a mirror
//! image of the source. Each arrival puts that image on a sphere centred at a microphone.
//! In conformal 3D the sphere is a vector, so four spheres give the source by
//! `(a ^ b ^ c ^ d).dual()`. Subtract the real source from its image to get the wall.
//! Three walls meet in a corner.
//!
//! The direct sound arrives first. For the echoes, try all 6⁴ ways of picking one
//! reflection at each of four microphones. The predicted distances to all six microphones
//! let us discard impossible combinations. Find the cheapest partition that uses each
//! echo once, then fit each image again using all six microphones.
//!
//! The simulation supplies an isolated direct arrival and one specular reflection per
//! face. It omits absorption, later bounces, missing peaks and waveform processing.
//! The timing errors are bounded and repeatable. The search is for this small array.
//!
//! The run checks and times the six-range fit against the 3D normal equations.
//!
//! Run `cargo run --release --example echoes` to write `target/echoes.mp4`.
//! Use `-- --out PATH.mp4` to change the output file. Encoding needs FFmpeg with
//! libass, libx264 and AAC on PATH. The film starts with only the microphones.
//! It shows the direct sound, two failed echo matches and the group that locates
//! the left wall. Each remaining group reveals another surface. The synthetic clap plays
//! in real time and the diagram slows the recorded arrivals by a factor of 130.

use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use std::{array, env, fs, io, path, process};

use glam::{DMat3, DVec2, DVec3};
use seagrass_math::{BladeIndex, Cga3, Multivector};

type Value = Multivector<f64, Cga3>;
type Recording = [[f64; WALLS + 1]; MICS.len()];
type Ranges = [f64; MICS.len()];

const WALLS: usize = 6;
const SPEED: f64 = 343.0;
const MICS: [DVec3; 6] = [
    DVec3::new(-1.65, -1.10, 0.65),
    DVec3::new(2.05, -0.52, 2.65),
    DVec3::new(-1.35, 1.45, 2.85),
    DVec3::new(1.45, 1.25, 0.55),
    DVec3::new(0.10, -1.65, 1.45),
    DVec3::new(0.40, 0.55, 2.35),
];

/// Ground truth in metres. One wall leans across the floor plan, y + 0.22 x = 2.7.
/// Only the simulator and the checks know these dimensions.
const CLAP: DVec3 = DVec3::new(-0.75, 0.35, 1.6);
const ROOM: [(DVec3, f64); WALLS] = [
    (DVec3::NEG_Z, 0.0),
    (DVec3::Z, 3.6),
    (DVec3::X, 4.0),
    (DVec3::NEG_X, 4.0),
    (DVec3::NEG_Y, 3.0),
    (DVec3::new(0.22, 1.0, 0.0), 2.7),
];

fn images(source: DVec3) -> [DVec3; WALLS] {
    ROOM.map(|(n, d)| source + 2.0 * (d - n.dot(source)) / n.length_squared() * n)
}

/// Arrival times in seconds. Sorting each channel separately discards the face labels.
fn record(source: DVec3, noise_us: f64) -> Recording {
    let mirrors = images(source);
    let mut seed = 12345_u32;
    MICS.map(|mic| {
        let mut arrivals = array::from_fn(|i| {
            let from = if i == 0 { source } else { mirrors[i - 1] };
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let jitter = 2.0 * f64::from(seed) / f64::from(u32::MAX) - 1.0;
            mic.distance(from) / SPEED + noise_us * 1e-6 * jitter
        });
        arrivals.sort_by(f64::total_cmp);
        arrivals
    })
}

/// A point is the sphere of radius zero. With n∞ = e4 + e5, a point P and a sphere S
/// obey 2 P·S = radius² - distance² from the centre.
fn sphere(centre: DVec3, radius: f64) -> Value {
    let q = 0.5 * (centre.length_squared() - radius * radius);
    let [x, y, z] = centre.to_array();
    let blades = [x, y, z, q - 0.5, q + 0.5]
        .into_iter()
        .enumerate()
        .map(|(i, c)| (BladeIndex::new(1 << i), c));
    Value::from_blades(Cga3::default(), blades).expect("five conformal coordinates")
}

fn xyz(v: &Value) -> DVec3 {
    DVec3::new(
        v.get(BladeIndex::E1),
        v.get(BladeIndex::E2),
        v.get(BladeIndex::E3),
    )
}

fn weight(v: &Value) -> f64 {
    v.get(BladeIndex::E5) - v.get(BladeIndex::E4)
}

fn position(v: &Value) -> Option<DVec3> {
    let w = weight(v);
    (w.abs() > 1e-10).then(|| xyz(v) / w)
}

/// With noisy radii the dual may be off the null cone. Its Euclidean coordinates still
/// solve the three linear equations obtained by subtracting sphere equations in pairs.
/// The weight is proportional to the signed volume of the microphone tetrahedron.
/// Weighting each position by volume squared gives the least squares fit to all six
/// squared ranges with a free common offset, even if some tetrahedra are flat.
fn locate(ranges: Ranges) -> Option<DVec3> {
    let spheres: [_; MICS.len()] = array::from_fn(|i| sphere(MICS[i], ranges[i]));
    let mut sum = Value::zero(Cga3::default());
    for (i, a) in spheres.iter().enumerate() {
        for (j, b) in spheres.iter().enumerate().skip(i + 1) {
            for (k, c) in spheres.iter().enumerate().skip(j + 1) {
                for d in &spheres[k + 1..] {
                    let p = (a ^ b ^ c ^ d).dual();
                    sum += &p * weight(&p);
                }
            }
        }
    }
    position(&sum)
}

/// A possible mirror source, using one echo per channel. Each bit identifies one
/// (microphone, echo) pair so two groups can be checked for overlap in one operation.
#[derive(Clone, Copy)]
struct Group {
    indices: [usize; MICS.len()],
    mask: u64,
    cost: f64,
}

fn propose([a, b, c, d]: [&Value; 4]) -> Option<DVec3> {
    position(&(a ^ b ^ c ^ d).dual())
}

/// Allow 25 cm of combined range error for the noisy cases, including error in the
/// location extrapolated from the first four measurements.
const MAX_GROUP_COST: f64 = 0.25 * 0.25;

/// The first four microphones span space. The last two test each proposed location.
fn candidates(echoes: &[[f64; WALLS]; MICS.len()]) -> [Vec<Group>; WALLS] {
    let spheres: [[Value; WALLS]; 4] = array::from_fn(|i| echoes[i].map(|r| sphere(MICS[i], r)));
    let mut groups = array::from_fn(|_| Vec::new());
    for code in 0..WALLS.pow(4) {
        let [i, j, k, l] = array::from_fn(|n| code / WALLS.pow(n as u32) % WALLS);
        let Some(source) = propose([
            &spheres[0][i],
            &spheres[1][j],
            &spheres[2][k],
            &spheres[3][l],
        ]) else {
            continue;
        };
        let predicted = MICS.map(|mic| mic.distance(source));
        let error = |mic: usize, index: usize| (predicted[mic] - echoes[mic][index]).powi(2);
        let first = error(0, i) + error(1, j) + error(2, k) + error(3, l);
        if first > MAX_GROUP_COST {
            continue;
        }
        for m in 0..WALLS {
            for n in 0..WALLS {
                let cost = first + error(4, m) + error(5, n);
                if cost <= MAX_GROUP_COST {
                    let indices = [i, j, k, l, m, n];
                    let mask = indices
                        .iter()
                        .enumerate()
                        .fold(0, |mask, (mic, index)| mask | (1 << (mic * WALLS + index)));
                    groups[i].push(Group {
                        indices,
                        mask,
                        cost,
                    });
                }
            }
        }
    }
    groups
}

/// One group for each echo of microphone zero. Reusing any arrival is forbidden.
fn partition(groups: &[Vec<Group>], used: u64, budget: f64) -> Option<(f64, Vec<Group>)> {
    let Some((choices, remaining)) = groups.split_first() else {
        return Some((0.0, Vec::new()));
    };
    let mut best = None;
    let mut limit = budget;
    for group in choices {
        if group.mask & used != 0 || group.cost >= limit {
            continue;
        }
        if let Some((cost, mut tail)) = partition(remaining, used | group.mask, limit - group.cost)
        {
            limit = cost + group.cost;
            tail.push(*group);
            best = Some((limit, tail));
        }
    }
    best
}

struct Room {
    source: DVec3,
    mirrors: [DVec3; WALLS],
    /// Arrival times by recovered source, with the direct sound first, in milliseconds.
    arrivals: [[f64; MICS.len()]; WALLS + 1],
    /// Each corner carries the indices of the three faces that meet there.
    corners: Vec<(DVec3, [usize; 3])>,
}

/// The bisector P(image) - P(source) points outwards. Three planes intersect in a
/// point pair containing infinity. Contract with the origin to read the finite end.
/// Keep the corner only when it lies inside every other half-space.
fn corners(source: DVec3, mirrors: &[DVec3; WALLS]) -> Vec<(DVec3, [usize; 3])> {
    let clap = sphere(source, 0.0);
    let walls = mirrors.map(|image| sphere(image, 0.0) - &clap);
    let origin = sphere(DVec3::ZERO, 0.0);
    let mut corners = Vec::new();
    for (i, a) in walls.iter().enumerate() {
        for (j, b) in walls.iter().enumerate().skip(i + 1) {
            for (k, c) in walls.iter().enumerate().skip(j + 1) {
                let pair = (a ^ b ^ c).dual();
                if let Some(p) = position(&(&origin << pair)) {
                    let point = sphere(p, 0.0);
                    if walls.iter().all(|wall| (&point | wall).scalar() < 1e-8) {
                        corners.push((p, [i, j, k]));
                    }
                }
            }
        }
    }
    corners
}

fn reconstruct(times: Recording) -> Option<Room> {
    let direct = times.map(|row| row[0] * SPEED);
    let source = locate(direct)?;
    let echoes = times.map(|row| array::from_fn(|i| row[i + 1] * SPEED));
    let (_, groups) = partition(&candidates(&echoes), 0, f64::INFINITY)?;
    let mut arrivals = [[0.0; MICS.len()]; WALLS + 1];
    arrivals[0] = times.map(|row| row[0] * 1000.0);
    let mut mirrors = [DVec3::ZERO; WALLS];
    for (i, group) in groups.iter().rev().enumerate() {
        let ranges = array::from_fn(|m| echoes[m][group.indices[m]]);
        mirrors[i] = locate(ranges)?;
        arrivals[i + 1] = ranges.map(|r| r * 1000.0 / SPEED);
    }
    Some(Room {
        source,
        mirrors,
        arrivals,
        corners: corners(source, &mirrors),
    })
}

fn reference() -> [DVec3; 8] {
    array::from_fn(|i| {
        let x = if matches!(i % 4, 0 | 3) { -4.0 } else { 4.0 };
        let y = if i % 4 < 2 { -3.0 } else { 2.7 - 0.22 * x };
        DVec3::new(x, y, if i < 4 { 0.0 } else { 3.6 })
    })
}

impl Room {
    fn height(&self) -> f64 {
        let heights = self.corners.iter().map(|(p, _)| p.z);
        heights.clone().fold(f64::NEG_INFINITY, f64::max) - heights.fold(f64::INFINITY, f64::min)
    }

    fn corner_error(&self) -> f64 {
        assert_eq!(
            self.corners.len(),
            8,
            "the simulated room has eight corners"
        );
        reference()
            .map(|p| {
                self.corners
                    .iter()
                    .map(|(q, _)| p.distance(*q))
                    .fold(f64::INFINITY, f64::min)
            })
            .into_iter()
            .fold(0.0, f64::max)
    }

    /// Walk around each recovered face to draw its outline.
    fn face(&self, i: usize) -> Vec<DVec3> {
        let normal = (self.mirrors[i] - self.source).normalize();
        let (u, v) = normal.any_orthonormal_pair();
        let mut points: Vec<_> = self
            .corners
            .iter()
            .filter(|(_, walls)| walls.contains(&i))
            .map(|(p, _)| *p)
            .collect();
        let centre = points.iter().sum::<DVec3>() / points.len() as f64;
        let angle = |p: DVec3| (p - centre).dot(v).atan2((p - centre).dot(u));
        points.sort_by(|a, b| angle(*a).total_cmp(&angle(*b)));
        points
    }
}

/// Subtract the mean of the six sphere equations to remove their common offset.
/// Solve the resulting least squares problem in 3D with the normal equations.
fn by_matrix(ranges: Ranges) -> DVec3 {
    let centre = MICS.iter().sum::<DVec3>() / MICS.len() as f64;
    let mut matrix = DMat3::ZERO;
    let mut rhs = DVec3::ZERO;
    for (mic, distance) in MICS.into_iter().zip(ranges) {
        let delta = mic - centre;
        matrix += DMat3::from_cols(delta * delta.x, delta * delta.y, delta * delta.z);
        rhs += delta * (mic.length_squared() - distance * distance) * 0.5;
    }
    matrix.inverse() * rhs
}

fn compare(arrivals: &[[f64; MICS.len()]]) {
    let time = |solver: fn(Ranges) -> DVec3| {
        let start = Instant::now();
        for &ranges in arrivals.iter().cycle().take(2_000) {
            black_box(solver(black_box(ranges)));
        }
        start.elapsed().as_secs_f64() * 1e9 / 2_000.0
    };
    let ga = time(|ranges| locate(ranges).expect("microphones span space"));
    let matrix = time(by_matrix);
    println!(
        "Per source after matching, {ga:.0} ns with spheres and {matrix:.0} ns by least squares."
    );
}

const FPS: usize = 25;
const MATCH: f64 = 21.0;
const WALL: f64 = 40.0;
const BOUNCE: f64 = WALL + 7.0;
const BUILD: f64 = BOUNCE + 7.0;
const OVERLAY: f64 = BUILD + 9.0;
const SECONDS: usize = OVERLAY as usize + 8;
const SAMPLE_RATE: usize = 48_000;
const RECEIVER: usize = 4;
const CLAP_TIME: f64 = 0.8;
const SLOWDOWN: f64 = 130.0;

const WHITE: u32 = 0xf3f6ff;
const MUTED: u32 = 0xb0c0d8;
const BLUE: u32 = 0x8ebeff;
const GOLD: u32 = 0xffbb65;
const MINT: u32 = 0x65ebc3;
const PINK: u32 = 0xf39dbd;
const RED: u32 = 0xff8076;

const HEADER: &str = r"[Script Info]
ScriptType: v4.00+
PlayResX: 1600
PlayResY: 900
ScaledBorderAndShadow: yes
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Segoe UI,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
";

/// ASS timestamps count hundredths of a second. At 25 fps each frame lasts exactly four.
struct Track {
    script: String,
    interval: String,
}

fn bgr(rgb: u32) -> u32 {
    rgb.swap_bytes() >> 8
}

impl Track {
    fn during(&mut self, first: usize, end: usize) {
        let time = |frame| {
            let s = frame / FPS;
            format!("0:{:02}:{:02}.{:02}", s / 60, s % 60, frame % FPS * 4)
        };
        self.interval = format!("{},{},Main,,0,0,0,,", time(first), time(end));
    }

    fn label(&mut self, x: i32, y: i32, size: i32, colour: u32, text: &str) {
        let bold = i32::from(size >= 34);
        writeln!(
            self.script,
            r"Dialogue: 2,{}{{\pos({x},{y})\fs{size}\b{bold}\1c&H{:06X}&}}{text}",
            self.interval,
            bgr(colour)
        )
        .expect("a String is writable");
    }

    /// A zero width fills the polygon. Drawing at four units per pixel keeps slow
    /// rotations smooth without rounding projected vertices to whole pixels.
    fn shape(&mut self, points: &[DVec2], colour: u32, width: f64, opacity: f64) {
        if opacity <= 0.0 {
            return;
        }
        let alpha = ((1.0 - opacity.clamp(0.0, 1.0)) * 255.0) as u8;
        let colour = bgr(colour);
        write!(self.script, r"Dialogue: 0,{}{{\pos(0,0)\p3", self.interval)
            .expect("a String is writable");
        if width == 0.0 {
            write!(self.script, r"\1c&H{colour:06X}&\1a&H{alpha:02X}&}}")
                .expect("a String is writable");
        } else {
            write!(
                self.script,
                r"\1a&HFF&\3c&H{colour:06X}&\3a&H{alpha:02X}&\bord{:.2}}}",
                width / 2.0
            )
            .expect("a String is writable");
        }
        for (i, p) in points.iter().enumerate() {
            let command = match i {
                0 => "m ",
                1 => "l ",
                _ => "",
            };
            write!(
                self.script,
                "{command}{} {} ",
                (p.x * 4.0).round() as i32,
                (p.y * 4.0).round() as i32
            )
            .expect("a String is writable");
        }
        self.script.push('\n');
    }

    fn line(&mut self, a: DVec2, b: DVec2, colour: u32, width: f64, opacity: f64) {
        self.shape(&[a, b], colour, width, opacity);
    }

    fn dot(&mut self, p: DVec2, colour: u32, radius: f64, opacity: f64) {
        if opacity <= 0.0 {
            return;
        }
        let points: [_; 20] =
            array::from_fn(|i| p + radius * DVec2::from_angle(TAU * i as f64 / 20.0));
        self.shape(&points, colour, 0.0, opacity);
    }

    fn glow(&mut self, p: DVec2, colour: u32, radius: f64, opacity: f64) {
        for (scale, strength) in [(3.2, 0.09), (1.9, 0.21), (1.0, 1.0)] {
            self.dot(p, colour, radius * scale, opacity * strength);
        }
    }
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn titles(track: &mut Track) {
    let shots = [
        (0.0, "Mapping a room with one clap"),
        (7.0, "The first peak gives the distance"),
        (14.0, "Six distances locate the clap"),
        (MATCH, "Match echoes from the same wall"),
        (MATCH + 10.0, "Check the predicted times at M5 and M6"),
        (MATCH + 15.5, "Six echoes locate one mirror image"),
        (WALL, "The wall lies halfway to the mirror image"),
        (BOUNCE, "Both paths have the same length"),
        (BUILD, "Each group of echoes reveals one surface"),
        (OVERLAY, "Reconstructed room"),
    ];
    track.during(0, SECONDS * FPS);
    track.line(
        DVec2::new(54.0, 120.0),
        DVec2::new(1546.0, 120.0),
        BLUE,
        1.5,
        0.3,
    );
    for (i, &(start, title)) in shots.iter().enumerate() {
        let end = shots.get(i + 1).map_or(SECONDS as f64, |s| s.0);
        track.during((start * FPS as f64) as usize, (end * FPS as f64) as usize);
        track.label(52, 28, 60, WHITE, title);
    }
}

impl Track {
    /// A caption directly on the diagram, with a dark outline over bright geometry.
    fn tag(&mut self, p: DVec2, colour: u32, text: &str) {
        writeln!(
            self.script,
            r"Dialogue: 2,{}{{\pos({:.1},{:.1})\an5\fs32\b1\bord4\3c&H22140C&\1c&H{:06X}&}}{text}",
            self.interval,
            p.x,
            p.y,
            bgr(colour)
        )
        .expect("a String is writable");
    }

    fn reading(&mut self, row: i32, name: &str, value: &str, colour: u32) {
        let y = 266 + 175 * row;
        self.label(1085, y, 31, MUTED, name);
        self.label(1083, y + 36, 49, colour, value);
    }

    fn dashed(&mut self, a: DVec2, b: DVec2, colour: u32, opacity: f64) {
        let count = (a.distance(b) / 19.0).ceil().max(1.0);
        for i in 0..count as usize {
            let t = i as f64;
            self.line(
                a.lerp(b, t / count),
                a.lerp(b, (t + 0.56) / count),
                colour,
                3.0,
                opacity,
            );
        }
    }
}

/// The camera is fixed while a distance is being read. It slides to a plan view
/// for the mirror construction and tilts down to reveal the recovered surfaces.
struct View {
    focus: DVec3,
    scale: f64,
    yaw: f64,
    pitch: f64,
    middle: DVec2,
}

impl View {
    fn at(t: f64) -> Self {
        let zoom = ease((t - 7.0) / 1.1) - ease((t - 13.7) / 1.4);
        let plan = ease((t - MATCH) / 1.35);
        let mirror = ease((t - MATCH - 5.6) / 1.4);
        let build = ease((t - BUILD) / 2.2);
        let check = mirror - ease((t - WALL + 1.5) / 1.5);
        let widen = ease((t - BUILD + 2.0) / 2.0);
        let reveal = widen - ease(t - OVERLAY);
        let table = plan - mirror + check + reveal;
        let origin = DVec3::new(0.0, 0.0, 1.6);
        let focus = origin
            .lerp(MICS[RECEIVER], zoom)
            .lerp(DVec3::new(-2.55, 0.35, 1.6), mirror)
            .lerp(DVec3::new(0.0, 0.0, 1.8), build);
        let spheres = ease((t - 13.7) / 1.4) - ease((t - 18.45) / 1.3);
        let scale = 125.0 - 10.0 * zoom - 59.0 * spheres + 12.0 * plan
            - 47.0 * mirror
            - 17.0 * check
            - 30.0 * widen
            - 10.0 * reveal
            + 4.0 * ease((t - BUILD - 5.0) / 4.0);
        Self {
            focus,
            scale,
            yaw: 0.36 * (1.0 - plan)
                + 0.41 * check
                + 0.46 * build
                + 0.53 * ease((t - BUILD - 2.0) / 13.0),
            pitch: 0.9 + (FRAC_PI_2 - 0.9) * plan - (FRAC_PI_2 - 0.63) * (build + check),
            middle: DVec2::new(
                535.0 - 113.0 * table,
                488.0 - 45.0 * (mirror - check - widen),
            ),
        }
    }

    fn project(&self, p: DVec3) -> DVec2 {
        let d = p - self.focus;
        let v = DVec2::from_angle(self.yaw).rotate(d.truncate());
        self.middle + self.scale * DVec2::new(v.x, -v.y * self.pitch.sin() - d.z * self.pitch.cos())
    }
}

/// The measured range is the radius of a sphere around the microphone. Draw
/// its silhouette and a great circle through the exact source. The circular
/// outlines alone would not intersect at the projected source in a 3D view.
fn range_sphere(
    track: &mut Track,
    view: &View,
    mic: DVec3,
    source: DVec3,
    radius: f64,
    opacity: f64,
) {
    let centre = view.project(mic);
    let direction = (source - mic).normalize();
    let across = direction.cross(DVec3::Z).normalize();
    let angles: [_; 72] = array::from_fn(|i| DVec2::from_angle(TAU * i as f64 / 72.0));
    let rim = angles.map(|v| centre + v * radius * view.scale);
    let through = angles.map(|v| view.project(mic + radius * (v.x * direction + v.y * across)));
    let equator = angles.map(|v| view.project(mic + radius * v.extend(0.0)));
    let meridian = angles.map(|v| view.project(mic + radius * DVec3::new(v.x, 0.0, v.y)));
    track.shape(&rim, GOLD, 0.0, opacity * 0.065);
    track.shape(&rim, GOLD, 2.8, opacity * 0.83);
    track.shape(&through, GOLD, 2.3, opacity * 0.85);
    track.shape(&equator, GOLD, 1.6, opacity * 0.38);
    track.shape(&meridian, GOLD, 1.8, opacity * 0.52);
}

fn microphones(track: &mut Track, view: &View, t: f64, room: &Room) {
    let focus = ease((t - 7.0) / 0.6) - ease((t - 14.6) / 0.8);
    let fade = ease((t - WALL + 1.7) / 1.1) - ease((t - BUILD) / 1.3);
    let testing_four = ease((t - MATCH) / 0.75) - ease((t - MATCH - 9.5) / 0.75);
    for (i, mic) in MICS.into_iter().enumerate() {
        let centre = view.project(mic);
        let hit = CLAP_TIME + room.arrivals[0][i] * SLOWDOWN / 1000.0;
        let flash = ease(1.0 - (t - hit).abs() / 0.35);
        let opacity = if i >= 4 && testing_four > 0.0 {
            1.0 - testing_four
        } else if i == RECEIVER {
            1.0
        } else {
            1.0 - focus - fade
        };
        if opacity <= 0.0 {
            continue;
        }
        track.glow(centre, BLUE, 10.0 + flash * 6.0, opacity);
        if opacity > 0.7 && t < WALL && !(i >= 4 && (MATCH + 10.0..MATCH + 15.5).contains(&t)) {
            let offset = if t >= MATCH + 5.6 {
                match i {
                    1 | 3 => DVec2::X * 44.0,
                    2 | 5 => -DVec2::Y * 34.0,
                    _ => DVec2::Y * 34.0,
                }
            } else {
                DVec2::Y * 34.0
            };
            track.tag(centre + offset, BLUE, &format!("M{}", i + 1));
        }
    }
}

fn chart(track: &mut Track, room: &Room, t: f64) {
    let x = |ms| 1128.0 + ms * 11.3;
    let ms = ((t - CLAP_TIME) * 1000.0 / SLOWDOWN).clamp(0.0, 35.0);
    track.label(1080, 216, 40, WHITE, "Six microphones");
    track.label(1082, 270, 29, MUTED, "Time after the clap (ms)");
    for tick in [0, 7, 14, 21, 28, 35] {
        let pos = x(f64::from(tick));
        track.line(
            DVec2::new(pos, 355.0),
            DVec2::new(pos, 664.0),
            BLUE,
            1.5,
            0.2,
        );
        track.label(pos as i32 - 10, 673, 26, MUTED, &tick.to_string());
    }
    for i in 0..MICS.len() {
        let y = 389.0 + 53.0 * i as f64;
        track.label(1068, y as i32 - 25, 27, BLUE, &format!("M{}", i + 1));
        track.line(
            DVec2::new(x(0.0), y),
            DVec2::new(x(35.0), y),
            BLUE,
            1.6,
            0.4,
        );
        for (k, arrivals) in room.arrivals.iter().enumerate() {
            if arrivals[i] > ms {
                continue;
            }
            let active = k == 0;
            let colour = if active { GOLD } else { MUTED };
            let start = DVec2::new(x(arrivals[i]), y);
            let top = start - DVec2::Y * if active { 35.0 } else { 17.0 };
            track.line(
                start,
                top,
                colour,
                if active { 5.0 } else { 2.5 },
                if active { 1.0 } else { 0.52 },
            );
            if active {
                track.dot(top, colour, 5.5, 1.0);
            }
        }
    }
    if ms < 35.0 {
        track.line(
            DVec2::new(x(ms), 347.0),
            DVec2::new(x(ms), 664.0),
            WHITE,
            2.0,
            0.85,
        );
    }
    track.label(1080, 728, 31, GOLD, "First peak  ·  direct sound");
    track.label(1080, 772, 31, MUTED, "Later peaks  ·  echoes");
}

fn first_distance(track: &mut Track, room: &Room, view: &View, t: f64) {
    let time = room.arrivals[0][RECEIVER];
    let distance = time * SPEED / 1000.0;
    let mic = MICS[RECEIVER];
    let centre = view.project(mic);
    let radius = distance * ease((t - 8.2) / 2.0);
    if radius > 0.0 {
        range_sphere(track, view, mic, room.source, radius, 1.0);
        let end = centre + DVec2::X * radius * view.scale;
        track.line(centre, end, GOLD, 4.5, 1.0);
        track.dot(end, GOLD, 6.0, 1.0);
        if t >= 10.2 {
            track.tag(
                centre.midpoint(end) - DVec2::Y * 30.0,
                GOLD,
                &format!("{distance:.2} m"),
            );
        }
    }
    track.reading(0, "M5 heard the clap after", &format!("{time:.2} ms"), BLUE);
    if t >= 8.0 {
        track.reading(1, "Speed of sound", &format!("{SPEED:.0} m/s"), WHITE);
    }
    if t >= 10.2 {
        track.reading(2, "Distance to the clap", &format!("{distance:.2} m"), GOLD);
    }
}

fn locate_clap(track: &mut Track, room: &Room, view: &View, t: f64) {
    let source = view.project(room.source);
    track.label(1080, 243, 39, WHITE, "Distance to the clap");
    for (step, i) in [RECEIVER, 0, 1, 2, 3, 5].into_iter().enumerate() {
        let start = if step == 0 {
            13.6
        } else {
            14.45 + step as f64 * 0.65
        };
        if t < start {
            continue;
        }
        let radius = room.arrivals[0][i] * SPEED / 1000.0;
        let age = t - start;
        let opacity = 1.0 - ease((age - 0.60) / 0.85);
        if opacity > 0.0 {
            range_sphere(track, view, MICS[i], room.source, radius, opacity);
        }
        let mic = view.project(MICS[i]);
        track.line(mic, mic.lerp(source, ease(age / 0.6)), GOLD, 3.1, 0.8);
        let y = 325 + 60 * i as i32;
        track.label(1080, y, 33, BLUE, &format!("M{}", i + 1));
        track.label(1245, y, 36, GOLD, &format!("{radius:.2} m"));
    }
    if t >= 18.45 {
        track.glow(source, GOLD, 15.0, ease((t - 18.45) / 0.3));
        track.tag(source - DVec2::new(82.0, 35.0), GOLD, "Clap");
    }
}

/// Where the line from the microphone to the virtual source crosses the wall.
/// Unfolding across the bisector turns the two legs into one straight segment.
fn reflection(source: DVec3, image: DVec3, mic: DVec3) -> DVec3 {
    let n = image - source;
    let midpoint = (source + image) * 0.5;
    mic.lerp(image, (midpoint - mic).dot(n) / (image - mic).dot(n))
}

fn surface(track: &mut Track, face: &[DVec2], colour: u32, opacity: f64) {
    if opacity <= 0.0 {
        return;
    }
    track.shape(face, colour, 0.0, opacity * 0.14);
    track.shape(face, colour, 3.2, opacity);
    let [a, b, c, d] = face else { return };
    for k in 1..8 {
        let u = f64::from(k) / 8.0;
        track.line(a.lerp(*b, u), d.lerp(*c, u), colour, 1.4, 0.28 * opacity);
        track.line(a.lerp(*d, u), b.lerp(*c, u), colour, 1.4, 0.28 * opacity);
    }
}

/// Replay two rejected choices and the winning group from the same recording.
/// Each entry is an index into the recovered mirrors, never the room plan.
struct Trial {
    faces: [usize; MICS.len()],
    ranges: Ranges,
    point: DVec3,
}

impl Trial {
    fn new(room: &Room, faces: [usize; MICS.len()]) -> Self {
        let ranges = array::from_fn(|i| room.arrivals[faces[i] + 1][i] * SPEED / 1000.0);
        let spheres = [0, 1, 2, 3].map(|i| sphere(MICS[i], ranges[i]));
        let point = propose(spheres.each_ref()).expect("four independent microphones");
        Self {
            faces,
            ranges,
            point,
        }
    }

    fn cost(&self, count: usize) -> f64 {
        MICS.iter()
            .zip(self.ranges)
            .take(count)
            .map(|(mic, range)| (mic.distance(self.point) - range).powi(2))
            .sum()
    }
}

struct Matching {
    order: [[usize; WALLS]; MICS.len()],
    first: Trial,
    check: Trial,
    accepted: Trial,
}

impl Matching {
    fn new(room: &Room, left: usize) -> Self {
        let order = array::from_fn(|i| {
            let mut row = array::from_fn(|j| j);
            row.sort_by(|&a, &b| room.arrivals[a + 1][i].total_cmp(&room.arrivals[b + 1][i]));
            row
        });
        let first = order.map(|row| row[0]);
        let mut check = first;
        check[..4].fill(left);
        Self {
            order,
            first: Trial::new(room, first),
            check: Trial::new(room, check),
            accepted: Trial::new(room, [left; MICS.len()]),
        }
    }

    /// Rows keep their original time order while the solver groups the echoes.
    fn table(
        &self,
        track: &mut Track,
        room: &Room,
        highlight: impl Fn(usize, usize) -> Option<u32>,
    ) {
        let x = |j| 964.0 + 105.0 * j as f64;
        track.label(855, 200, 41, WHITE, "Echo times (ms)");
        for (j, label) in ["1st", "2nd", "3rd", "4th", "5th", "6th"]
            .iter()
            .enumerate()
        {
            track.tag(DVec2::new(x(j), 302.0), MUTED, label);
        }
        for (i, row) in self.order.iter().enumerate() {
            let y = 371.0 + 63.0 * i as f64;
            let top = y - 32.0;
            track.line(
                DVec2::new(851.0, top),
                DVec2::new(1540.0, top),
                BLUE,
                1.5,
                0.2,
            );
            track.tag(DVec2::new(878.0, y), BLUE, &format!("M{}", i + 1));
            for (j, &face) in row.iter().enumerate() {
                let p = DVec2::new(x(j), y);
                let time = room.arrivals[face + 1][i];
                if let Some(colour) = highlight(i, face) {
                    let cell = [(-47.0, -24.0), (47.0, -24.0), (47.0, 24.0), (-47.0, 24.0)]
                        .map(|(dx, dy)| p + DVec2::new(dx, dy));
                    track.shape(&cell, colour, 0.0, 0.19);
                    track.shape(&cell, colour, 2.2, 0.85);
                    track.tag(p, colour, &format!("{time:.2}"));
                } else {
                    track.tag(p, 0x98abc5, &format!("{time:.2}"));
                }
            }
        }
    }
}

/// Show only the part of each range sphere nearest the proposed point.
/// A bad choice ends at the measured distance, leaving the disagreement visible.
fn echo_arc(
    track: &mut Track,
    view: &View,
    trial: &Trial,
    i: usize,
    age: f64,
    colour: u32,
    guide: f64,
) {
    let mic = MICS[i];
    let direction = (trial.point - mic).normalize();
    let (sin, cos) = view.pitch.sin_cos();
    let normal = DVec3::new(-view.yaw.sin() * cos, -view.yaw.cos() * cos, sin);
    let across = direction.cross(normal).normalize();
    let range = trial.ranges[i] * ease(age / 0.75);
    let end = view.project(mic + direction * range);
    track.line(view.project(mic), end, colour, 3.0, 0.72 * guide);
    let angle = (112.0 / (view.scale * trial.ranges[i])).min(0.55);
    let arc: [_; 41] = array::from_fn(|j| {
        let theta = angle * (1.0 - j.abs_diff(20) as f64 / 10.0);
        view.project(mic + range * (direction * theta.cos() + across * theta.sin()))
    });
    track.shape(&arc, colour, 3.5, 0.87);
    track.glow(end, colour, 7.5, 1.0);
}

fn echo_group(track: &mut Track, room: &Room, view: &View, matching: &Matching, elapsed: f64) {
    let first = elapsed < 5.6;
    let checking = (10.0..13.5).contains(&elapsed);
    let trial = if first {
        &matching.first
    } else if checking {
        &matching.check
    } else {
        &matching.accepted
    };
    let real = view.project(room.source);
    let candidate = view.project(trial.point);
    let rejected = (first && elapsed >= 3.3 && trial.cost(4) > MAX_GROUP_COST)
        || (checking && elapsed >= 11.4 && trial.cost(6) > MAX_GROUP_COST);
    let mut highlights = [None; MICS.len()];
    for (i, mic) in MICS.into_iter().enumerate() {
        if elapsed < 0.8 {
            track.line(
                view.project(mic),
                real,
                GOLD,
                2.6,
                0.7 * (1.0 - ease(elapsed / 0.8)),
            );
        }
        let start = if i < 4 {
            (if first { 1.0 } else { 6.7 }) + i as f64 * 0.48
        } else if elapsed < 10.0 {
            continue;
        } else {
            (if checking { 10.0 } else { 13.5 }) + (i - 4) as f64 * 0.53
        };
        let age = elapsed - start;
        if age < 0.0 {
            continue;
        }
        let failed = rejected && (first || i >= 4);
        let colour = if failed { RED } else { PINK };
        highlights[i] = Some(colour);
        if elapsed < 16.0 {
            let guide = if first {
                1.0 - ease((age - 0.6) / 0.4)
            } else {
                1.0
            };
            echo_arc(track, view, trial, i, age, colour, guide);
        } else {
            let opacity = if i == RECEIVER {
                1.0
            } else {
                1.0 - ease(elapsed - 17.3)
            };
            track.dashed(view.project(mic), candidate, PINK, opacity);
        }
    }
    matching.table(track, room, |i, face| {
        highlights[i].filter(|_| trial.faces[i] == face)
    });
    if (10.0..15.5).contains(&elapsed) {
        for (i, dy) in [(4, 54.0), (5, -53.0)] {
            let expected = trial.point.distance(MICS[i]) * 1000.0 / SPEED;
            track.tag(
                view.project(MICS[i]) + DVec2::Y * dy,
                BLUE,
                &format!("M{}  ·  {expected:.2} ms", i + 1),
            );
        }
    }
    let (label, colour) = if elapsed < 3.3 {
        ("Try the first echo at M1–M4", WHITE)
    } else if first {
        ("No common point", RED)
    } else if elapsed < 9.0 {
        ("Try a different combination", WHITE)
    } else if elapsed < 11.4 {
        ("Four distances agree", PINK)
    } else if checking {
        ("Both echoes arrive too early", RED)
    } else if elapsed < 15.0 {
        ("Try later echoes at M5 and M6", WHITE)
    } else {
        ("All six distances agree", MINT)
    };
    track.label(855, 764, 38, colour, label);
    if elapsed >= 9.0 {
        track.glow(candidate, PINK, 13.0, 1.0);
        let (name, dx) = if elapsed < 15.0 {
            ("Candidate", 12.0)
        } else {
            ("Mirror image", 42.0)
        };
        track.tag(candidate + DVec2::new(dx, -155.0), PINK, name);
        track.line(
            candidate - DVec2::Y * 128.0,
            candidate - DVec2::Y * 21.0,
            PINK,
            2.0,
            0.6,
        );
    }
    if !(0.8..15.5).contains(&elapsed) {
        let opacity = ease(1.0 - elapsed / 0.8) + ease((elapsed - 15.5) / 0.6);
        track.glow(real, GOLD, 13.0, opacity);
        if elapsed >= 16.0 {
            track.tag(real + DVec2::Y * 44.0, GOLD, "Real clap");
        }
    }
}

/// A plan view keeps the perpendicular bisector and the two equal distances
/// visible. The pulses in this projection advance by their true 3D path lengths.
fn one_wall(track: &mut Track, room: &Room, view: &View, left: usize, t: f64) {
    let source = room.source;
    let image = room.mirrors[left];
    let mic = MICS[RECEIVER];
    let bounce = reflection(source, image, mic);
    let [real, copy, receiver, hit] = [source, image, mic, bounce].map(|p| view.project(p));
    let middle = real.midpoint(copy);
    let separation = source.distance(image);
    let grow = ease((t - WALL - 2.0) / 1.5);
    let wall = |y| DVec2::new(middle.x, y);
    let mut top = middle.lerp(wall(223.0), grow);
    let mut bottom = middle.lerp(wall(737.0), grow);
    if t > BUILD - 2.0 {
        let edge = room.face(left);
        let ys = edge.iter().map(|p| view.project(*p).y);
        let tilt = ease((t - BUILD + 2.0) / 2.0);
        top = top.lerp(wall(ys.clone().fold(f64::INFINITY, f64::min)), tilt);
        bottom = bottom.lerp(wall(ys.fold(f64::NEG_INFINITY, f64::max)), tilt);
    }
    track.line(top, bottom, MINT, 15.0, 0.12);
    track.line(top, bottom, MINT, 4.0, grow);
    if grow > 0.95 {
        track.tag(wall(194.0), MINT, "Left wall");
    }
    track.tag(real - DVec2::Y * 85.0, GOLD, "Real clap");
    track.tag(copy - DVec2::Y * 85.0, PINK, "Mirror image");
    track.tag(receiver + DVec2::Y * 43.0, BLUE, "M5");
    track.dashed(copy, hit, PINK, 0.95);
    if t < BOUNCE {
        track.dashed(hit, receiver, PINK, 0.8);
        track.line(real, real.lerp(copy, ease(t - WALL)), WHITE, 3.5, 1.0);
        if t >= WALL + 1.0 {
            track.dot(middle, WHITE, 7.0, 1.0);
        }
        if t >= WALL + 3.0 {
            for end in [real, copy] {
                let label = middle.midpoint(end);
                track.tag(
                    label - DVec2::Y * 34.0,
                    WHITE,
                    &format!("{:.2} m", separation / 2.0),
                );
                track.line(
                    label - DVec2::Y * 9.0,
                    label + DVec2::Y * 9.0,
                    WHITE,
                    3.0,
                    1.0,
                );
            }
            let corner = middle + DVec2::new(22.0, -22.0);
            track.line(middle + DVec2::X * 22.0, corner, WHITE, 2.0, 1.0);
            track.line(middle - DVec2::Y * 22.0, corner, WHITE, 2.0, 1.0);
        }
        track.reading(
            0,
            "Clap to mirror image",
            &format!("{separation:.2} m"),
            WHITE,
        );
        if t >= WALL + 2.0 {
            track.reading(
                1,
                "Clap to wall",
                &format!("{:.2} m", separation / 2.0),
                MINT,
            );
        }
    } else {
        let distance = mic.distance(image);
        let elapsed = (t - BOUNCE - 0.8) * SPEED / SLOWDOWN;
        let first = source.distance(bounce);
        track.line(real, hit, GOLD, 4.5, 0.95);
        track.line(hit, receiver, MINT, 4.5, 1.0);
        track.glow(hit, WHITE, 6.0, 1.0);
        if elapsed >= 0.0 && elapsed < first {
            for (from, colour) in [(real, GOLD), (copy, PINK)] {
                track.glow(from.lerp(hit, elapsed / first), colour, 10.0, 1.0);
            }
        } else if elapsed >= first && elapsed < distance {
            track.glow(
                hit.lerp(receiver, (elapsed - first) / (distance - first)),
                WHITE,
                10.0,
                1.0,
            );
        }
        track.reading(
            0,
            "Straight from the image",
            &format!("{distance:.2} m"),
            PINK,
        );
        track.reading(
            1,
            "Bouncing off the wall",
            &format!("{:.2} m", first + bounce.distance(mic)),
            GOLD,
        );
        if elapsed >= distance {
            track.reading(
                2,
                "Same arrival at M5",
                &format!("{:.2} ms", room.arrivals[left + 1][RECEIVER]),
                MINT,
            );
        }
    }
    track.glow(copy, PINK, 13.0, 1.0);
    track.glow(real, GOLD, 13.0, 1.0);
}

fn reveal_room(
    track: &mut Track,
    room: &Room,
    view: &View,
    left: usize,
    t: f64,
    noisy: &Room,
    matching: &Matching,
) {
    let source = view.project(room.source);
    let tilt = ease((t - BUILD) / 2.2);
    let mut shown = [0.0; WALLS];
    for (i, opacity) in shown.iter_mut().enumerate() {
        let order = (i + WALLS - left) % WALLS;
        let age = t - BUILD - 2.1 - (order as f64 - 1.0) * 1.08;
        *opacity = if i == left {
            1.0
        } else {
            ease((age - 0.25) / 0.55)
        };
        let intensity = if i == left {
            1.0 - tilt
        } else {
            ease(age / 0.22) * (1.0 - ease((age - 0.7) / 0.4))
        };
        if intensity > 0.0 {
            let image = view.project(room.mirrors[i]);
            track.line(source, image, PINK, 3.0, intensity);
            track.glow(image, PINK, 11.0, intensity);
        }
        if *opacity > 0.0 {
            let points: Vec<_> = room.face(i).into_iter().map(|p| view.project(p)).collect();
            surface(track, &points, MINT, *opacity);
        }
    }
    for (point, walls) in &room.corners {
        let opacity = walls.map(|i| shown[i]).into_iter().fold(1.0, f64::min);
        track.glow(view.project(*point), WHITE, 7.0, opacity);
    }
    track.glow(source, GOLD, 11.0, 1.0);
    if t < OVERLAY {
        let current = ((t - BUILD - 1.02) / 1.08) as usize;
        let latest = (left + current.min(WALLS - 1)) % WALLS;
        matching.table(track, room, |_, face| {
            if face == latest {
                Some(PINK)
            } else {
                (shown[face] > 0.0).then_some(MINT)
            }
        });
        track.label(855, 764, 34, PINK, "Current group");
        track.label(1172, 764, 34, MINT, "Already used");
        return;
    }
    let original = reference().map(|p| view.project(p));
    for i in 0..4 {
        let j = (i + 1) % 4;
        for (a, b) in [(i, j), (i + 4, j + 4), (i, i + 4)] {
            track.dashed(original[a], original[b], WHITE, ease(t - OVERLAY));
        }
    }
    track.reading(0, "Room height", &format!("{:.2} m", room.height()), MINT);
    track.reading(
        1,
        "Max corner error, exact timing",
        &format!("{:.1} mm", room.corner_error() * 1000.0),
        WHITE,
    );
    if t >= OVERLAY + 3.0 {
        track.reading(
            2,
            "Max corner error, ±80 µs",
            &format!("{:.1} cm", noisy.corner_error() * 100.0),
            GOLD,
        );
    }
    track.dashed(
        DVec2::new(1085.0, 194.0),
        DVec2::new(1170.0, 194.0),
        WHITE,
        1.0,
    );
    track.label(1190, 176, 31, WHITE, "Original room");
}

fn scene(track: &mut Track, room: &Room, noisy: &Room, left: usize, matching: &Matching, t: f64) {
    let view = View::at(t);
    if t < 7.0 {
        chart(track, room, t);
    } else if t < 14.0 {
        first_distance(track, room, &view, t);
    } else if t < MATCH {
        locate_clap(track, room, &view, t);
    } else if t < WALL {
        echo_group(track, room, &view, matching, t - MATCH);
    } else if t < BUILD {
        one_wall(track, room, &view, left, t);
    } else {
        reveal_room(track, room, &view, left, t, noisy, matching);
    }
    microphones(track, &view, t, room);
}

/// Synthesize one short burst and its six delayed copies at microphone 5 in real
/// time. Soft pitched cues then mark the slowed arrivals and the reconstruction.
fn soundtrack(room: &Room, left: usize) -> Vec<u8> {
    let rate = SAMPLE_RATE as f64;
    let mut samples = vec![0.0; SAMPLE_RATE * SECONDS];
    let mut seed = 173_u32;
    let mut previous = 0.0;
    let clap: Vec<_> = (0..SAMPLE_RATE / 12)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = 2.0 * f64::from(seed) / f64::from(u32::MAX) - 1.0;
            let t = i as f64 / rate;
            let filtered = 0.58 * previous + 0.42 * noise;
            previous = filtered;
            filtered * ((-t * 88.0).exp() + 0.4 * (-(t - 0.006).abs() * 480.0).exp())
        })
        .collect();
    for (i, times) in room.arrivals.iter().enumerate() {
        let offset = ((CLAP_TIME + times[RECEIVER] * 0.001) * rate) as usize;
        let gain = if i == 0 {
            0.85
        } else {
            0.55 * room.arrivals[0][RECEIVER] / times[RECEIVER]
        };
        for (sample, burst) in samples[offset..].iter_mut().zip(&clap) {
            *sample += gain * burst;
        }
    }
    let mut cue = |time: f64, frequency: f64| {
        for (i, sample) in samples[(time * rate) as usize..]
            .iter_mut()
            .take(SAMPLE_RATE * 2)
            .enumerate()
        {
            let t = i as f64 / rate;
            let phase = TAU * frequency * t;
            *sample += 0.085
                * (phase.sin() + 0.18 * (2.0 * phase).sin())
                * ease(t * 80.0)
                * (-4.2 * t).exp();
        }
    };
    let notes = [261.63, 329.63, 392.0, 440.0, 523.25, 659.25];
    for (i, frequency) in notes.into_iter().enumerate() {
        cue(
            CLAP_TIME + room.arrivals[0][i] * 0.001 * SLOWDOWN,
            frequency,
        );
        cue(14.45 + i as f64 * 0.65, frequency);
        if i < 4 {
            cue(MATCH + 1.0 + i as f64 * 0.48, frequency);
            cue(MATCH + 6.7 + i as f64 * 0.48, frequency);
        } else {
            cue(MATCH + 10.0 + (i - 4) as f64 * 0.53, frequency);
            cue(MATCH + 13.5 + (i - 4) as f64 * 0.53, frequency);
        }
        cue(BUILD + 1.02 + 1.08 * i as f64, frequency);
    }
    let bounce = reflection(room.source, room.mirrors[left], MICS[RECEIVER]);
    cue(
        BOUNCE + 0.8 + bounce.distance(room.source) / SPEED * SLOWDOWN,
        440.0,
    );
    cue(
        BOUNCE + 0.8 + room.arrivals[left + 1][RECEIVER] * 0.001 * SLOWDOWN,
        659.25,
    );
    for (time, note) in [
        (8.2, 329.63),
        (10.2, 440.0),
        (18.45, 523.25),
        (MATCH + 3.3, 164.81),
        (MATCH + 9.0, 392.0),
        (MATCH + 11.4, 164.81),
        (MATCH + 15.0, 783.99),
        (WALL + 1.0, 329.63),
        (WALL + 3.5, 523.25),
        (BOUNCE + 0.8, 261.63),
        (OVERLAY, 329.63),
        (OVERLAY + 0.3, 392.0),
        (OVERLAY + 0.6, 523.25),
        (OVERLAY + 3.0, 261.63),
    ] {
        cue(time, note);
    }
    samples
        .into_iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect()
}

fn encode(path: &Path, track: &str, sound: &[u8]) -> io::Result<()> {
    let mut child = Command::new("ffmpeg")
        .current_dir(env::temp_dir())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("color=c=0x0c1422:s=1920x1080:r={FPS}:d={SECONDS}"))
        .args([
            "-f",
            "s16le",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-vf",
        ])
        .arg(format!("ass={track}"))
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
        ])
        .arg(path::absolute(path)?)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Cannot start FFmpeg ({error}). Install FFmpeg to write the MP4."),
            )
        })?;
    let sent = child
        .stdin
        .take()
        .expect("piped audio input")
        .write_all(sound);
    if !child.wait()?.success() {
        return Err(io::Error::other(
            "FFmpeg failed to encode the movie. Check libass, libx264 and AAC support.",
        ));
    }
    sent
}

fn write_movie(path: &Path, runs: &[(i32, Room)]) -> io::Result<()> {
    let room = &runs[0].1;
    let left = room
        .mirrors
        .iter()
        .position(|p| (p - room.source).normalize().x < -0.99)
        .expect("the reconstructed room has a left wall");
    let noisy = &runs.last().expect("a run at maximum jitter").1;
    let mut track = Track {
        script: HEADER.to_owned(),
        interval: String::new(),
    };
    let matching = Matching::new(room, left);
    titles(&mut track);
    for frame in 0..FPS * SECONDS {
        let t = frame as f64 / FPS as f64;
        track.during(frame, frame + 1);
        scene(&mut track, room, noisy, left, &matching, t);
    }
    let name = format!("seagrass-echoes-{}.ass", process::id());
    let temp = env::temp_dir().join(&name);
    let mut file = File::create_new(&temp)?;
    println!("Encoding {SECONDS} seconds of video and audio with FFmpeg...");
    let written = file.write_all(track.script.as_bytes());
    drop(file);
    let result = written.and_then(|()| encode(path, &name, &soundtrack(room, left)));
    fs::remove_file(temp)?;
    result?;
    println!("Movie saved to {}", path.display());
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let output = match (args.next(), args.next(), args.next()) {
        (None, None, None) => PathBuf::from("target/echoes.mp4"),
        (Some(flag), Some(path), None) if flag == "--out" => PathBuf::from(path),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --out PATH.mp4",
            ));
        }
    };
    if !output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the output file must end in .mp4",
        ));
    }
    if let Some(folder) = output.parent() {
        fs::create_dir_all(folder)?;
    }
    let mut runs = Vec::new();
    let mut samples = Vec::new();
    println!("Timing jitter     Clap error     Largest corner error");
    for noise in [0, 10, 25, 50, 80] {
        let room = reconstruct(record(CLAP, f64::from(noise))).expect("one complete set of echoes");
        let error = room.corner_error();
        let miss = room.source.distance(CLAP);
        let limit = if noise == 0 { 1e-10 } else { 0.20 };
        assert!(
            miss < limit && error < limit,
            "unexpected error at {noise} µs"
        );
        println!(
            "  ±{noise:2} µs          {:6.2} mm          {:6.2} mm",
            miss * 1000.0,
            error * 1000.0
        );
        let arrivals = room.arrivals;
        for (times, source) in arrivals
            .iter()
            .zip([room.source].into_iter().chain(room.mirrors))
        {
            let ranges = times.map(|t| t * SPEED / 1000.0);
            assert!(
                by_matrix(ranges).distance(source) < 1e-10,
                "least squares disagrees at {noise} µs for {source}"
            );
            samples.push(ranges);
        }
        runs.push((noise, room));
    }
    compare(&samples);
    write_movie(&output, &runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_microphone_array_cannot_fix_height() {
        let sphere_at = |x, y| sphere(DVec3::new(x, y, 0.0), 2.0);
        let meeting =
            (sphere_at(0.0, 0.0) ^ sphere_at(1.0, 0.0) ^ sphere_at(1.0, 1.0) ^ sphere_at(0.0, 1.0))
                .dual();
        assert!(position(&meeting).is_none(), "the array has zero volume");
    }

    #[test]
    fn unlabelled_peaks_recover_every_mirror_and_corner() {
        for source in [CLAP, DVec3::new(0.5, -0.7, 1.25)] {
            let mut times = record(source, 0.0);
            for (i, row) in times.iter_mut().enumerate() {
                row[1..].rotate_left(i);
            }
            let room = reconstruct(times).expect("all reflected paths are present");
            assert!(
                room.source.distance(source) < 1e-12,
                "direct sound from {source}"
            );
            assert!(room.corner_error() < 1e-12, "reconstruction from {source}");
            for image in images(source) {
                assert!(
                    room.mirrors.iter().any(|p| p.distance(image) < 1e-12),
                    "missing reflection from {image}"
                );
            }
        }
    }

    #[test]
    fn noisy_reconstruction_uses_every_peak_once() {
        for noise in [10.0, 25.0, 50.0, 80.0] {
            let times = record(CLAP, noise);
            let room = reconstruct(times).expect("the six groups can be separated");
            assert!(
                room.corner_error() < 0.20,
                "corners within 20 cm at {noise} µs"
            );
            for (i, input) in times.iter().enumerate() {
                let mut recovered = room.arrivals.map(|row| row[i] / 1000.0);
                recovered.sort_by(f64::total_cmp);
                assert!(
                    recovered
                        .iter()
                        .zip(input)
                        .all(|(a, b)| (a - b).abs() < 1e-12),
                    "missing or reused echo on channel {i}"
                );
            }
        }
    }

    #[test]
    fn every_bounce_hits_a_real_surface_and_matches_the_recording() {
        let room = reconstruct(record(CLAP, 0.0)).expect("one reflection per face");
        for (i, &image) in room.mirrors.iter().enumerate() {
            for (mic, time) in MICS.into_iter().zip(room.arrivals[i + 1]) {
                let bounce = reflection(room.source, image, mic);
                let path = room.source.distance(bounce) + bounce.distance(mic);
                assert!(
                    (path - time * SPEED / 1000.0).abs() < 1e-12,
                    "reflected distance disagrees with the arrival time at {mic}"
                );
                let margins = ROOM.map(|(n, d)| d - n.dot(bounce));
                assert!(
                    margins.into_iter().fold(f64::INFINITY, f64::min).abs() < 1e-12,
                    "bounce {bounce} should be on the boundary of the simulated room"
                );
            }
        }
    }

    #[test]
    fn the_film_tests_real_mismatches_before_the_left_wall() {
        let times = record(CLAP, 0.0);
        let room = reconstruct(times).expect("six groups");
        let left = room.mirrors.iter().position(|p| p.x < -7.0).unwrap();
        let matching = Matching::new(&room, left);
        for (i, row) in matching.order.iter().enumerate() {
            for (j, &face) in row.iter().enumerate() {
                let displayed = room.arrivals[face + 1][i] / 1000.0;
                assert!((displayed - times[i][j + 1]).abs() < 1e-12);
            }
        }
        assert!(matching.first.cost(4) > MAX_GROUP_COST);
        assert!(matching.check.cost(4) < 1e-12);
        assert!(matching.check.cost(6) > MAX_GROUP_COST);
        for (i, mic) in MICS.iter().enumerate().skip(4) {
            let expected = mic.distance(matching.check.point);
            assert!(matching.check.ranges[i] < expected);
            assert!((matching.accepted.ranges[i] - expected).abs() < 1e-12);
        }
        assert!(matching.accepted.cost(6) < 1e-12);
        assert!(matching.accepted.point.distance(room.mirrors[left]) < 1e-10);
    }

    #[test]
    fn the_reveal_keeps_the_reconstructed_room_inside_the_diagram() {
        let room = reconstruct(record(CLAP, 0.0)).expect("exact arrivals");
        assert!(
            (room.height() - 3.6).abs() < 1e-12,
            "height measured from the recovered corners"
        );
        for frame in BUILD as usize * FPS..SECONDS * FPS {
            let view = View::at(frame as f64 / FPS as f64);
            for (corner, _) in &room.corners {
                let p = view.project(*corner);
                let right = if frame < OVERLAY as usize * FPS {
                    825.0
                } else {
                    1015.0
                };
                assert!(
                    (24.0..right).contains(&p.x) && (160.0..810.0).contains(&p.y),
                    "corner {p} crosses the labels at frame {frame}"
                );
            }
        }
    }

    #[test]
    fn impossible_arrivals_give_no_partition() {
        let mut times = record(CLAP, 0.0);
        times[5][WALLS] = 1.0;
        assert!(
            reconstruct(times).is_none(),
            "one second is inconsistent with other channels"
        );
    }
}
