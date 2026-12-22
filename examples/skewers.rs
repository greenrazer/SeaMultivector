//! Which straight lines pass through all four wires?
//!
//! Write a line through p with direction d as the pair (d, m), with moment m = p × d.
//! Sliding p along the line leaves m alone. In signature (3, 3), the vector (d + m, d - m)
//! squares to 4 d·m = 0. Two such vectors are orthogonal exactly when their lines lie in a
//! common plane. That includes parallel lines, which meet only at infinity.
//!
//! The four wires leave a plane of candidates in six dimensions, the dual of their wedge.
//! Its null directions are the answers. They can come in a pair, merge into one, or vanish.
//! The last step keeps only crossings at finite distances in ordinary space.
//!
//! The picture uses three straight rulings of the saddle z = xy. Any line crossing all three
//! has the form (x, b, bx). The moving wire (t, t, h) crosses it when b² = h. This gives
//! an independent check on every frame, including the instant the two solutions merge.
//!
//! The run checks and times the same sweep with a conventional 3D plane construction.
//!
//! Run `cargo run --release --example skewers` to write `target/skewers.bmp`.
//! The three panels lower the gold wire through the saddle. White dots mark
//! where a green skewer crosses each wire. Below each view, the blue parabola
//! shows the height of the saddle along the moving wire.
//! Options include `--frames N` for a sequence, `--width N --height N` and `--out PATH`.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{env, fs, io};

use glam::{DVec2, DVec3};
use seagrass_math::{BladeIndex, Multivector, Signature};

type Space = Signature<3, 3, 0>;
type Value = Multivector<f64, Space>;

const FIXED: [f64; 3] = [-1.15, 0.24, 1.15];
const EPSILON: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
struct Line {
    point: DVec3,
    direction: DVec3,
}

impl Line {
    fn at(self, t: f64) -> DVec3 {
        self.point + self.direction * t
    }

    fn vector(self) -> Value {
        let d = self.direction;
        let m = self.point.cross(d);
        let [x, y, z] = (d + m).to_array();
        let [u, v, w] = (d - m).to_array();
        let components = [x, y, z, u, v, w];
        let scale = (2.0 * (d.length_squared() + m.length_squared())).sqrt();
        let blades = components
            .into_iter()
            .enumerate()
            .map(|(i, c)| (BladeIndex::new(1 << i), c / scale));
        Value::from_blades(Space::default(), blades).expect("six coordinates in six dimensions")
    }

    /// d × m / |d|² is the point closest to the origin. A zero d gives a line at infinity.
    fn from_null(v: &Value) -> Option<Self> {
        let component = |i: u32| v.get(BladeIndex::new(1 << i));
        let plus = DVec3::from_array([0, 1, 2].map(component));
        let minus = DVec3::from_array([3, 4, 5].map(component));
        let d = plus + minus;
        let m = plus - minus;
        (d.length() > EPSILON * m.length()).then(|| Self {
            point: d.cross(m) / d.length_squared(),
            direction: d.normalize(),
        })
    }

    fn crossing(self, other: Self) -> Option<DVec3> {
        let normal = self.direction.cross(other.direction);
        if normal.length() <= EPSILON * self.direction.length() * other.direction.length() {
            return None;
        }
        let offset = other.point - self.point;
        let t = offset.cross(other.direction).dot(normal) / normal.length_squared();
        let point = self.at(t);
        let miss = (point - other.point).cross(other.direction).length() / other.direction.length();
        (miss < 1e-9 * (1.0 + point.length())).then_some(point)
    }
}

/// For a simple bivector B, u = a << B lies in its plane. The vector v = u << B is
/// perpendicular to u and v² = -u² B², so v ± √(B²) u are null. At tangency v alone
/// survives. Start from the largest coordinate minor to get two independent vectors.
/// A plane made entirely of null vectors has no isolated solutions.
fn null_directions(plane: &Value) -> Option<Vec<Value>> {
    let (blade, scale) = plane
        .iter()
        .map(|(index, coefficient)| (index.bits(), coefficient.abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if scale < EPSILON {
        return None;
    }
    let plane = plane / scale;
    let square = (&plane * &plane).scalar();
    if square < -EPSILON {
        return Some(Vec::new());
    }
    let within = |i: u32| Value::basis(Space::default(), BladeIndex::new(1 << i)) << &plane;
    let a = within(blade.trailing_zeros());
    let b = within(blade.ilog2());
    let magnitude = |v: &Value| (v * v).scalar().abs();
    let u = [&a + &b, &a - &b, a, b]
        .into_iter()
        .max_by(|a, b| magnitude(a).total_cmp(&magnitude(b)))?;
    if magnitude(&u) < EPSILON {
        return None;
    }
    let v = &u << &plane;
    if square <= EPSILON {
        return Some(vec![v]);
    }
    let step = u * square.sqrt();
    Some(vec![&v - &step, v + step])
}

/// Each answer lists its crossings in wire order. None signals dependent constraints or
/// a whole family of solutions. An empty list means the wires have no finite skewer.
fn solve(wires: [Line; 4]) -> Option<Vec<[DVec3; 4]>> {
    let [a, b, c, d] = wires.map(Line::vector);
    let plane = (a ^ b ^ c ^ d).dual();
    let mut answers = Vec::new();
    for direction in null_directions(&plane)? {
        if let Some(line) = Line::from_null(&direction) {
            let [Some(a), Some(b), Some(c), Some(d)] = wires.map(|wire| line.crossing(wire)) else {
                continue;
            };
            answers.push([a, b, c, d]);
        }
    }
    Some(answers)
}

fn saddle(height: f64) -> [Line; 4] {
    let [a, b, c] = FIXED.map(|x| Line {
        point: DVec3::X * x,
        direction: DVec3::new(0.0, 1.0, x),
    });
    let moving = Line {
        point: DVec3::Z * height,
        direction: DVec3::new(1.0, 1.0, 0.0),
    };
    [a, b, c, moving]
}

/// The saddle formula is used only to check the solver and order its two answers.
fn checked(height: f64) -> Vec<[DVec3; 4]> {
    let mut answers = solve(saddle(height)).expect("four independent wires on this sweep");
    answers.sort_by(|a, b| a[0].y.total_cmp(&b[0].y));
    let count = usize::from(height >= 0.0) + usize::from(height > 0.0);
    assert_eq!(
        answers.len(),
        count,
        "wrong number of crossings at h = {height}"
    );
    for (i, points) in answers.iter().enumerate() {
        let b = if i == 0 {
            -height.sqrt()
        } else {
            height.sqrt()
        };
        let [a, c, d] = FIXED;
        for (point, x) in points.iter().zip([a, c, d, b]) {
            let expected = DVec3::new(x, b, x * b);
            assert!(
                point.distance(expected) < 1e-10,
                "missed {expected} at h = {height}"
            );
        }
    }
    let reference = by_planes(saddle(height));
    assert_eq!(reference.len(), count, "3D plane count at {height}");
    for points in &answers {
        assert!(
            reference
                .iter()
                .any(|other| points.iter().zip(other).all(|(a, b)| a.distance(*b) < 1e-9)),
            "plane intersection disagrees at {height}"
        );
    }
    answers
}

/// Independent 3D construction for this sweep. From a point on wire A, the planes
/// through B, C and D must share a direction. Their normals have zero determinant.
/// The cubic term vanishes since all three slopes are perpendicular to A. Sample the
/// quadratic at -1, 0 and 1 to read its coefficients. On this sweep it never becomes linear.
fn by_planes(wires: [Line; 4]) -> Vec<[DVec3; 4]> {
    let [a, b, c, d] = wires;
    let normals = |t| [b, c, d].map(|wire| (wire.point - a.at(t)).cross(wire.direction));
    let determinant = |t| {
        let [u, v, w] = normals(t);
        u.dot(v.cross(w))
    };
    let [left, constant, right] = [-1.0, 0.0, 1.0].map(determinant);
    let quadratic = (left + right) * 0.5 - constant;
    let linear = (right - left) * 0.5;
    let discriminant = linear * linear - 4.0 * quadratic * constant;
    let mut hits = Vec::new();
    if discriminant >= -EPSILON {
        let count = if discriminant > EPSILON { 2 } else { 1 };
        let spread = if count == 2 { discriminant.sqrt() } else { 0.0 };
        for sign in [-1.0, 1.0].into_iter().take(count) {
            let t = (-linear + sign * spread) / (2.0 * quadratic);
            let [u, v, _] = normals(t);
            let line = Line {
                point: a.at(t),
                direction: u.cross(v).normalize(),
            };
            hits.push(
                wires.map(|wire| line.crossing(wire).expect("finite crossings on this sweep")),
            );
        }
    }
    hits
}

fn compare() {
    let problems: Vec<_> = (-81..=81).map(|i| saddle(f64::from(i) / 100.0)).collect();
    let time = |solver: fn([Line; 4]) -> Vec<[DVec3; 4]>| {
        let start = Instant::now();
        for &wires in problems.iter().cycle().take(10_000) {
            black_box(solver(black_box(wires)));
        }
        start.elapsed().as_secs_f64() * 1e9 / 10_000.0
    };
    let ga = time(|wires| solve(wires).expect("independent wires"));
    let planes = time(by_planes);
    println!("Per four wires, {ga:.0} ns in 6D and {planes:.0} ns with 3D planes.");
}

type Rgb = [f32; 3];
const BACKGROUND: Rgb = [0.004, 0.008, 0.018];
const GRID: Rgb = [0.045, 0.10, 0.19];
const BLUE: Rgb = [0.27, 0.52, 1.0];
const GOLD: Rgb = [1.0, 0.49, 0.12];
const GREEN: Rgb = [0.13, 0.85, 0.58];
const WHITE: Rgb = [0.90, 0.95, 1.0];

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
}

/// The top view is an orthographic projection. The lower one is the vertical
/// section x = y, so genuine crossings with the moving wire are easy to count.
fn panel(canvas: &mut Canvas, middle: f64, width: f64, height: f64) {
    let unit = width.min(canvas.height as f64 * 0.74);
    let centre = DVec2::new(middle, canvas.height as f64 * 0.315);
    let project = |point: DVec3| {
        let p = DVec2::from_angle(-0.43).rotate(point.truncate());
        let y = -point.z * 1.12_f64.cos() - p.y * 1.12_f64.sin();
        (centre + DVec2::new(p.x, y) * (unit * 0.256)).to_array()
    };
    let stroke = unit / 600.0;
    for i in -16..=16 {
        let t = f64::from(i) / 16.0;
        let fixed_x = [-1.08, 1.08].map(|y| project(DVec3::new(t * 1.4, y, t * 1.4 * y)));
        let fixed_y = [-1.4, 1.4].map(|x| project(DVec3::new(x, t * 1.08, x * t * 1.08)));
        let thickness = if i % 8 == 0 { 0.85 } else { 0.45 };
        canvas.line(fixed_x, thickness * stroke, GRID);
        canvas.line(fixed_y, thickness * stroke, GRID);
    }
    for (i, wire) in saddle(height).into_iter().enumerate() {
        let (end, colour) = if i == 3 { (1.4, GOLD) } else { (1.08, BLUE) };
        let ends = [-end, end].map(|t| project(wire.at(t)));
        canvas.line(ends, 2.55 * stroke, colour);
        for p in ends {
            canvas.line([p, p], 4.2 * stroke, colour);
        }
    }
    let baseline = canvas.height as f64 * 0.855;
    let section = |t: f64, z: f64| [middle + t * unit * 0.375, baseline - z * unit * 0.13];
    for t in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        canvas.line([section(t, -1.0), section(t, 1.0)], 0.6 * stroke, GRID);
        canvas.line([section(-1.0, t), section(1.0, t)], 0.6 * stroke, GRID);
    }
    for i in -60..60 {
        let segment = [i, i + 1].map(|k| {
            let t = f64::from(k) / 60.0;
            section(t, t * t)
        });
        canvas.line(segment, 1.6 * stroke, BLUE);
    }
    canvas.line(
        [section(-1.0, height), section(1.0, height)],
        1.6 * stroke,
        GOLD,
    );
    for hits in checked(height) {
        let [a, _, b, p] = hits;
        canvas.line(
            [-0.1, 1.1].map(|t| project(a.lerp(b, t))),
            2.8 * stroke,
            GREEN,
        );
        for point in hits {
            let dot = project(point);
            canvas.line([dot, dot], 7.0 * stroke, BACKGROUND);
            canvas.line([dot, dot], 5.0 * stroke, WHITE);
        }
        let dot = section(p.x, p.z);
        canvas.line([dot, dot], 7.0 * stroke, BACKGROUND);
        canvas.line([dot, dot], 5.5 * stroke, GREEN);
    }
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
            width: 1800,
            height: 900,
            out: "target/skewers.bmp".to_owned(),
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

fn main() -> io::Result<()> {
    let options = Options::parse();
    for step in -81..=81 {
        let height = f64::from(step) / 100.0;
        let hits = checked(height);
        if [-36, 0, 36].contains(&step) {
            println!(
                "h = {height:+.2}    {} skewers    b = {:?}",
                hits.len(),
                hits.iter().map(|points| points[0].y).collect::<Vec<_>>()
            );
        }
    }
    println!("Verified all 163 heights against b² = h.");
    compare();
    let width = options.width as f64;
    for i in 0..options.frames {
        let mut canvas = Canvas {
            width: options.width,
            height: options.height,
            pixels: vec![BACKGROUND; options.width * options.height],
        };
        if options.frames == 1 {
            for (k, height) in [0.36, 0.0, -0.36].into_iter().enumerate() {
                panel(
                    &mut canvas,
                    (k as f64 + 0.5) * width / 3.0,
                    width / 3.0,
                    height,
                );
            }
        } else {
            let phase = i as f64 / (options.frames - 1) as f64;
            let height = 0.81 * ((0.45 - phase).max(0.0) - (phase - 0.55).max(0.0)) / 0.45;
            panel(&mut canvas, width / 2.0, width, height);
        }
        write_bmp(&frame_path(&options.out, i, options.frames), &canvas)?;
    }
    println!(
        "{}   blue wires, moving gold wire, green skewers",
        options.out
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use glam::DQuat;

    use super::*;

    #[test]
    fn two_lines_merge_and_disappear() {
        for height in [-0.4, -1e-6, 0.0, 1e-6, 0.4] {
            checked(height);
        }
    }

    #[test]
    fn crossings_follow_the_wires_under_rigid_motion_and_reversal() {
        let rotation = DQuat::from_rotation_arc(DVec3::Z, DVec3::ONE.normalize());
        let translate = DVec3::new(2.0, -0.5, 1.3);
        for height in [-0.25, 0.0, 0.25] {
            let wires = saddle(height).map(|wire| Line {
                point: rotation * wire.at(0.7) + translate,
                direction: rotation * wire.direction * -3.0,
            });
            let hits = solve(wires).expect("the transform preserves rank");
            let expected = checked(height);
            assert_eq!(hits.len(), expected.len(), "solution count at {height}");
            for answer in expected {
                let transformed = answer.map(|p| rotation * p + translate);
                assert!(
                    hits.iter().any(|hit| hit
                        .iter()
                        .zip(transformed)
                        .all(|(p, q)| p.distance(q) < 1e-10)),
                    "missing skewer at {height}"
                );
            }
        }
    }

    #[test]
    fn a_parallel_crossing_at_infinity_is_excluded() {
        let mut wires = saddle(0.0);
        wires[3] = Line {
            point: DVec3::Y,
            direction: DVec3::Z,
        };
        let answers = solve(wires).expect("four independent constraints");
        assert_eq!(
            answers.len(),
            1,
            "the vertical line pierces the saddle once"
        );
        assert!(answers[0][3].distance(DVec3::Y) < EPSILON, "piercing point");
    }

    #[test]
    fn a_repeated_wire_leaves_a_family() {
        let mut wires = saddle(0.5);
        wires[3] = wires[0];
        assert!(
            solve(wires).is_none(),
            "three constraints leave infinitely many lines"
        );
    }
}
