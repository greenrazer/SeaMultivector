//! A film that turns a chessboard into a Penrose tiling by tilting a sheet of glass.
//!
//! Stack cubes under a flat sheet of glass. From straight above, the stack looks like a
//! chessboard. Tilt the glass, fill the space under it with cubes, and look straight down at
//! the glass again. The steps of the stack look like flat tiles, one shape for each pair of
//! the cubes' three directions.
//!
//! Now give the cubes five directions. Nobody can picture that stack, but the view through
//! the glass is still flat. Tilt the glass until all five directions look alike, and the
//! tiles are a Penrose tiling.
//!
//! The glass has unit bivector B = R e12 R̃, where the rotor R tilts it. The tile on
//! directions a and b is the shadow of a unit square and has area |B_ab|. On average a unit
//! of glass shows |B_ab| of them, so that shape covers the share B_ab², and the ten shares
//! add up to -B² = 1. At the end five shapes are thick and five are thin, and the two areas
//! are in the golden ratio.
//!
//! The run checks the finished tiling against de Bruijn's pentagrid, which draws the same
//! tiles from five sets of parallel lines in the plane, and times both.
//!
//! Run `cargo run --release --example penrose` to write `target/penrose.mp4`.
//! Use `-- --out PATH.mp4` to change the output file. Encoding needs FFmpeg with libass and
//! libx264 on PATH.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::Write as _;
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::time::Instant;
use std::{array, env, fs, io, path, process};

use glam::{DMat2, DVec2};
use rayon::prelude::*;
use seagrass_math::{BladeIndex, Euclid5, Grades, Multivector};

type Value = Multivector<f64, Euclid5>;
/// A tile, by its place in `PAIRS` and the lowest of its four corners. The corners of the
/// cubes are the points with whole coordinates.
type Tile = (usize, [i32; 5]);

/// The pairs of directions: five that end up as thick tiles, then five thin.
const PAIRS: [[usize; 2]; 10] = [
    [0, 1],
    [0, 3],
    [1, 4],
    [2, 3],
    [2, 4],
    [0, 2],
    [1, 2],
    [0, 4],
    [1, 3],
    [3, 4],
];
/// Where the five directions point on the finished glass, in degrees. The third is upright,
/// like the edge of a cube.
const STAR: [f64; 5] = [234.0, 306.0, 90.0, 162.0, 18.0];
/// Every sheet passes through the point with all five coordinates equal to this. The
/// finished tiling then has five-fold symmetry about that point. It is a Penrose tiling
/// because the five coordinates add up to half an odd number.
const CENTRE: f64 = -0.1;

fn vector(coordinates: [f64; 5]) -> Value {
    let blades = coordinates
        .into_iter()
        .enumerate()
        .map(|(k, c)| (BladeIndex::new(1 << k), c));
    Value::from_blades(Euclid5::default(), blades).expect("five coordinates in five dimensions")
}

fn axis(k: usize) -> Value {
    Value::basis(Euclid5::default(), BladeIndex::new(1 << k))
}

fn coordinate(v: &Value, k: usize) -> f64 {
    v.get(BladeIndex::new(1 << k))
}

fn coefficient(bivector: &Value, [a, b]: [usize; 2]) -> f64 {
    bivector.get(BladeIndex::new(1 << a | 1 << b))
}

/// The rotor that turns one direction part of the way to another.
fn tilt(from: [f64; 5], to: [f64; 5], part: f64) -> Value {
    let [from, to] = [from, to].map(vector);
    let both = &from ^ &to;
    let angle = both.norm().atan2((&from | &to).scalar());
    (both.normalized() * (-0.5 * part * angle)).exp()
}

/// The rotor that turns the chessboard on the spot.
fn spin(degrees: f64) -> Value {
    let board = Value::basis(Euclid5::default(), BladeIndex::E12);
    (board * (-0.5 * degrees.to_radians())).exp()
}

/// The rotor that tilts the chessboard around a diagonal. At 1 the three directions of an
/// ordinary cube look alike from straight above the board.
fn raise(part: f64) -> Value {
    let flat = [-1.0, -1.0, 0.0, 0.0, 0.0];
    tilt(flat, [-1.0, -1.0, 2.0, 0.0, 0.0], part) * spin(135.0)
}

/// The rotor of the glass. It lies flat at `turn` 0. At 1 three directions look alike, and
/// at 2 all five do. The second half needs two tilts. They are in planes that share no
/// direction, so their rotors commute.
fn glass(turn: f64) -> Value {
    let part = (turn - 1.0).max(0.0);
    let star = |f: fn(f64) -> f64| STAR.map(|degrees| f(degrees.to_radians()));
    let across = tilt([-1.0, 1.0, 0.0, 0.0, 0.0], star(f64::cos), part);
    let up = tilt([-1.0, -1.0, 2.0, 0.0, 0.0], star(f64::sin), part);
    across * up * raise(turn.min(1.0))
}

/// A flat sheet, turned by a rotor from the plane of e1 and e2.
struct Sheet {
    bivector: Value,
    /// The five directions as seen from straight above the sheet.
    arrows: [DVec2; 5],
}

impl Sheet {
    fn new(rotor: &Value) -> Self {
        let board = Value::basis(Euclid5::default(), BladeIndex::E12);
        let back = rotor.reversed();
        Self {
            bivector: rotor.sandwich_kept(&board, Grades::only(2)),
            arrows: array::from_fn(|k| {
                let arrow = back.sandwich_kept(&axis(k), Grades::only(1));
                DVec2::new(coordinate(&arrow, 0), coordinate(&arrow, 1))
            }),
        }
    }

    fn area(&self, shape: usize) -> f64 {
        coefficient(&self.bivector, PAIRS[shape]).abs()
    }

    /// Where a point appears from straight above the sheet, measured from the centre.
    fn shadow(&self, point: [f64; 5]) -> DVec2 {
        let steps = self.arrows.iter().zip(point);
        steps.map(|(arrow, c)| *arrow * (c - CENTRE)).sum()
    }

    /// The corners of a tile from straight above the sheet.
    fn corners(&self, shape: usize, lowest: [f64; 5]) -> [DVec2; 4] {
        let [a, b] = PAIRS[shape].map(|k| self.arrows[k]);
        let start = self.shadow(lowest);
        [start, start + a, start + a + b, start + b]
    }

    /// The tiles around the centre, out to `reach` along each side of the screen.
    ///
    /// Put a unit cube around every whole point. Where four of them meet on the sheet, the
    /// four points are the corners of a tile. The coordinates along a and b are then both
    /// halfway between whole numbers. If the centre falls short of them by p and q, the way
    /// there is ((q e_a - p e_b) << B) / B_ab.
    fn tiles(&self, reach: DVec2) -> BTreeSet<Tile> {
        let walls = walls(&self.arrows, reach);
        let mut tiles = BTreeSet::new();
        for (shape, pair) in PAIRS.into_iter().enumerate() {
            let ([a, b], area) = (pair, coefficient(&self.bivector, pair));
            if area.abs() < 1e-9 {
                continue;
            }
            for [i, j] in crossings(&walls, pair) {
                let [p, q] = [i, j].map(|wall| f64::from(wall) + 0.5 - CENTRE);
                let way = ((axis(a) * q - axis(b) * p) << &self.bivector) / area;
                let point = array::from_fn(|k| CENTRE + coordinate(&way, k));
                if self.shadow(point).abs().cmple(reach).all() {
                    tiles.insert((shape, lowest(pair, [i, j], point)));
                }
            }
        }
        tiles
    }
}

/// The walls between unit cubes that come within reach, for each direction. Wall i is
/// halfway between the whole numbers i and i + 1.
fn walls(arrows: &[DVec2; 5], reach: DVec2) -> [RangeInclusive<i32>; 5] {
    arrows.map(|arrow| {
        let far = arrow.abs().dot(reach);
        (CENTRE - far - 0.5).ceil() as i32..=(CENTRE + far - 0.5).floor() as i32
    })
}

/// Each wall of the first direction with each wall of the second.
fn crossings(
    walls: &[RangeInclusive<i32>; 5],
    [a, b]: [usize; 2],
) -> impl Iterator<Item = [i32; 2]> {
    let second = &walls[b];
    walls[a]
        .clone()
        .flat_map(move |i| second.clone().map(move |j| [i, j]))
}

/// The lowest corner of the tile where walls i and j cross at a point.
fn lowest([a, b]: [usize; 2], [i, j]: [i32; 2], point: [f64; 5]) -> [i32; 5] {
    let mut corner = point.map(|c| c.round() as i32);
    (corner[a], corner[b]) = (i, j);
    corner
}

/// de Bruijn's pentagrid: the finished tiling from five sets of parallel lines in the plane.
/// The lines of each set are perpendicular to one arm of the star.
fn pentagrid(reach: DVec2) -> BTreeSet<Tile> {
    let arms = STAR.map(|degrees| DVec2::from_angle(degrees.to_radians()) * 0.4_f64.sqrt());
    let walls = walls(&arms, reach);
    let mut tiles = BTreeSet::new();
    for (shape, pair) in PAIRS.into_iter().enumerate() {
        let [a, b] = pair.map(|k| arms[k]);
        for [i, j] in crossings(&walls, pair) {
            let [p, q] = [i, j].map(|wall| f64::from(wall) + 0.5 - CENTRE);
            let place = (a.perp() * q - b.perp() * p) / a.perp_dot(b);
            if place.abs().cmple(reach).all() {
                let point = arms.map(|arm| CENTRE + arm.dot(place));
                tiles.insert((shape, lowest(pair, [i, j], point)));
            }
        }
    }
    tiles
}

fn compare() {
    let reach = DVec2::splat(12.0);
    let sheet = Sheet::new(&glass(2.0));
    let tiles = sheet.tiles(reach);
    let count = tiles.len();
    assert_eq!(tiles, pentagrid(reach), "the pentagrid has other tiles");
    println!("{count} tiles of the finished pattern match de Bruijn's pentagrid.");
    let (thick, thin) = (sheet.area(0), sheet.area(5));
    println!(
        "Thick ones cover {:.2}% and thin ones {:.2}%. Their areas are in the ratio {:.12}.",
        500.0 * thick * thick,
        500.0 * thin * thin,
        thick / thin
    );
    let time = |repeats: u32, draw: &dyn Fn() -> BTreeSet<Tile>| {
        let start = Instant::now();
        for _ in 0..repeats {
            black_box(draw());
        }
        start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats) / count as f64
    };
    let ga = time(100, &|| sheet.tiles(black_box(reach)));
    let lines = time(400, &|| pentagrid(black_box(reach)));
    println!("Per tile, {ga:.2} µs in 5D and {lines:.2} µs with lines in the plane.");
}

const WIDTH: usize = 1920;
const HEIGHT: usize = 1080;
/// The first row below the captions.
const TOP: usize = 158;
/// ASS timestamps count hundredths of a second. At 25 fps each frame lasts exactly four.
const FPS: usize = 25;
const SECONDS: usize = 60;
const FRAMES: usize = FPS * SECONDS;

const BOARD: f64 = 5.5;
const STACK: f64 = 8.5;
const TILT: f64 = 13.5;
const ABOVE: f64 = 21.0;
const FLAT: f64 = 25.0;
const FIVE: f64 = 32.0;
const ALIKE: f64 = 38.5;
const TWO: f64 = 49.0;
const END: f64 = 53.5;

/// When each caption starts, its title and a second line. The ASS tags write thick, thin
/// and the new directions in the colours that they have in the picture.
const CAPTIONS: [(f64, &str, &str); 10] = [
    (
        0.0,
        "This is a Penrose tiling",
        r"It has {\1c&HF2A36E&}thick{\1c&HD8C0B0&} tiles and {\1c&H4EABF5&}thin{\1c&HD8C0B0&} ones, and the pattern never repeats. Where does it come from?",
    ),
    (BOARD, "Start with a chessboard", ""),
    (
        STACK,
        "It is the top of a stack of cubes, under a sheet of glass",
        "",
    ),
    (
        TILT,
        "Tilt the glass, and fill the space under it with cubes",
        "",
    ),
    (ABOVE, "Now look straight down at the glass", ""),
    (
        FLAT,
        "The steps look like flat tiles",
        "Three directions make three shapes of tile, and this pattern repeats",
    ),
    (
        FIVE,
        r"Now give the cubes {\1c&HC3EB65&}two more directions",
        "Nobody can picture that stack, but the view through the glass is still flat",
    ),
    (
        ALIKE,
        "Tilt the glass until all five directions look alike",
        "Five directions make ten shapes of tile",
    ),
    (
        TWO,
        "The ten shapes have become two",
        r"One {\1c&HF2A36E&}thick{\1c&HD8C0B0&} and one {\1c&H4EABF5&}thin{\1c&HD8C0B0&}, each turned five ways. This is the Penrose tiling",
    ),
    (
        END,
        "The pattern never repeats",
        "The glass never meets the cubes in the same way twice",
    ),
];

/// The headings of the panel, with their height on the screen and their size.
const HEADINGS: [(i32, i32, &str); 4] = [
    (208, 36, "The cubes' directions, seen through the glass"),
    (560, 36, "Each pair makes one shape of tile"),
    (996, 30, "The numbers are the areas of the tiles."),
    (
        1034,
        30,
        "They are the coefficients of the glass's bivector.",
    ),
];

/// Where things are at one moment.
#[derive(Clone, Copy)]
struct Pose {
    /// The pixel at the centre of the glass.
    middle: DVec2,
    /// The pixels in the side of a cube.
    unit: f64,
    /// The radius of the round view, in pixels.
    iris: f64,
    /// The angle of the camera around the stack, in degrees.
    azimuth: f64,
    /// How far the camera leans over. At 1 it looks straight down at a glass at `turn` 1.
    lean: f64,
    /// How far the glass has turned.
    turn: f64,
}

/// A round view that covers the whole picture, and one the size of the glass.
const WIDE: f64 = 1400.0;
const ROUND: f64 = 430.0;
/// The radius of the glass, in cube sides.
const GLASS: f64 = 4.6;

/// The first pose, and then each move with its start and end.
const MOVES: [(f64, f64, Pose); 11] = {
    let middle = DVec2::new(960.0, 620.0);
    let opening = Pose {
        middle,
        unit: 72.0,
        iris: WIDE,
        azimuth: 0.0,
        lean: 1.0,
        turn: 2.0,
    };
    let drift = Pose {
        unit: 64.0,
        ..opening
    };
    let board = Pose {
        unit: 98.0,
        azimuth: 45.0,
        lean: 0.0,
        turn: 0.0,
        ..opening
    };
    let stack = Pose {
        middle: DVec2::new(960.0, 430.0),
        unit: 58.0,
        azimuth: 28.0,
        lean: 1.2,
        ..board
    };
    let tilted = Pose {
        middle,
        unit: 47.0,
        turn: 1.0,
        ..stack
    };
    let above = Pose {
        middle: DVec2::new(660.0, 620.0),
        unit: ROUND / GLASS,
        azimuth: 0.0,
        lean: 1.0,
        ..tilted
    };
    let round = Pose {
        iris: ROUND,
        ..above
    };
    let far = Pose {
        unit: 55.0,
        ..round
    };
    let opened = Pose { turn: 1.3, ..far };
    let finished = Pose { turn: 2.0, ..far };
    let end = Pose {
        middle,
        unit: 40.0,
        iris: WIDE,
        ..finished
    };
    [
        (0.0, 0.0, opening),
        (0.0, BOARD, drift),
        (BOARD, BOARD, board),
        (STACK, STACK + 3.0, stack),
        (TILT + 0.5, TILT + 6.5, tilted),
        (ABOVE, ABOVE + 3.0, above),
        (ABOVE + 2.2, FLAT - 0.2, round),
        (FLAT + 3.5, FIVE, far),
        (FIVE + 0.3, FIVE + 3.0, opened),
        (ALIKE, TWO, finished),
        (END, END + 5.0, end),
    ]
};

impl Pose {
    fn at(t: f64) -> Self {
        let mut pose = MOVES[0].2;
        for (start, end, next) in MOVES {
            let part = ramp(t, start, end);
            let mix = |a: f64, b: f64| a + part * (b - a);
            pose = Self {
                middle: pose.middle.lerp(next.middle, part),
                unit: mix(pose.unit, next.unit),
                iris: mix(pose.iris, next.iris),
                azimuth: mix(pose.azimuth, next.azimuth),
                lean: mix(pose.lean, next.lean),
                turn: mix(pose.turn, next.turn),
            };
        }
        pose
    }

    /// How far from the centre of the glass the picture can show, in cube sides. The last
    /// two sides leave room for tiles whose middle is outside the picture.
    fn reach(&self) -> DVec2 {
        DVec2::new(1260.0, 480.0).min(DVec2::splat(self.iris)) / self.unit + 2.0
    }
}

/// Rises smoothly from 0 at `start` to 1 at `end`.
fn ramp(t: f64, start: f64, end: f64) -> f64 {
    ease((t - start) / (end - start).max(1e-9))
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn seconds(frame: usize) -> f64 {
    frame as f64 / FPS as f64
}

/// Whether the film shows the stack of cubes, and not the flat view through the glass.
fn stacked(t: f64) -> bool {
    (BOARD..FLAT).contains(&t)
}

/// How much of the panel shows.
fn panel_shown(t: f64) -> f64 {
    ramp(t, FLAT + 0.3, FLAT + 1.3) * (1.0 - ramp(t, END - 0.4, END + 0.4))
}

type Rgb = [f64; 3];

const fn rgb(hex: u32) -> Rgb {
    [
        (hex >> 16 & 0xff) as f64,
        (hex >> 8 & 0xff) as f64,
        (hex & 0xff) as f64,
    ]
}

const BACKGROUND: Rgb = rgb(0x0c1422);
const WHITE: Rgb = rgb(0xf3f6ff);
const MINT: Rgb = rgb(0x65ebc3);
const THICK: Rgb = rgb(0x6ea3f2);
const THIN: Rgb = rgb(0xf5ab4e);
/// The squares of the chessboard, and the two sides of a cube that show.
const SQUARES: [Rgb; 2] = [rgb(0xa9caff), rgb(0x3f6cbc)];
const SIDES: [Rgb; 2] = [rgb(0xc67c2c), rgb(0xf7bd6e)];

fn blend(from: Rgb, to: Rgb, part: f64) -> Rgb {
    array::from_fn(|i| from[i] + part * (to[i] - from[i]))
}

/// The colour of a tile. The chessboard and the shading of the cubes fade away while the
/// glass turns from 1 to 2, which leaves one colour for thick tiles and one for thin.
fn colour(shape: usize, [x, y]: [i32; 2], turn: f64) -> Rgb {
    let plain = if shape < 5 { THICK } else { THIN };
    let shaded = match shape {
        0 => SQUARES[(x + y).rem_euclid(2) as usize],
        5 | 6 => SIDES[shape - 5],
        _ => plain,
    };
    blend(shaded, plain, ease(turn - 1.0))
}

struct Canvas {
    pixels: Vec<u8>,
}

impl Canvas {
    fn new() -> Self {
        let pixel = BACKGROUND.map(|c| c as u8);
        Self {
            pixels: pixel.repeat(WIDTH * HEIGHT),
        }
    }

    fn paint(&mut self, x: usize, y: usize, colour: Rgb, alpha: f64) {
        let i = 3 * (y * WIDTH + x);
        for (old, new) in self.pixels[i..i + 3].iter_mut().zip(colour) {
            let from = f64::from(*old);
            *old = (from + alpha * (new - from)).round() as u8;
        }
    }

    /// The columns and rows of the picture between two corners of a box.
    fn span(low: DVec2, high: DVec2) -> [Range<usize>; 2] {
        [(low.x, high.x, 0, WIDTH), (low.y, high.y, TOP, HEIGHT)].map(|(low, high, start, end)| {
            (low.max(0.0) as usize).max(start)..((high.max(0.0) as usize) + 1).min(end)
        })
    }

    /// Calls `draw` with every pixel near a convex shape and how far inside its edges it is.
    fn fill(&mut self, corners: [DVec2; 4], mut draw: impl FnMut(&mut Self, usize, usize, f64)) {
        let edges: [_; 4] = array::from_fn(|i| (corners[i], corners[(i + 1) % 4]));
        let turn: f64 = edges.iter().map(|(a, b)| a.perp_dot(*b)).sum();
        let inward = edges.map(|(a, b)| (a, (b - a).normalize_or_zero().perp() * turn.signum()));
        let low = corners.into_iter().fold(DVec2::INFINITY, DVec2::min) - 1.0;
        let high = corners.into_iter().fold(DVec2::NEG_INFINITY, DVec2::max) + 1.0;
        let [columns, rows] = Self::span(low, high);
        for y in rows {
            for x in columns.clone() {
                let p = DVec2::new(x as f64, y as f64) + 0.5;
                let depth = inward.iter().map(|(a, normal)| normal.dot(p - *a));
                draw(self, x, y, depth.fold(f64::INFINITY, f64::min));
            }
        }
    }

    /// Fills a tile, with a dark line along the inside of its edges.
    fn tile(&mut self, corners: [DVec2; 4], colour: Rgb, alpha: f64) {
        self.fill(corners, |canvas, x, y, depth| {
            if depth >= 0.0 {
                let colour = blend(BACKGROUND, colour, (depth - 0.4).clamp(0.0, 1.0));
                canvas.paint(x, y, colour, alpha);
            }
        });
    }

    fn arrow(&mut self, from: DVec2, along: DVec2, colour: Rgb, alpha: f64) {
        let ahead = along.normalize_or_zero();
        let head = (0.5 * along.length()).min(26.0);
        let (tip, neck) = (from + along, from + along - ahead * head);
        let (thin, wide) = (ahead.perp() * 3.0, ahead.perp() * 0.45 * head);
        let shaft = [from - thin, neck - thin, neck + thin, from + thin];
        for part in [shaft, [neck - wide, tip, neck + wide, neck]] {
            self.fill(part, |canvas, x, y, depth| {
                canvas.paint(x, y, colour, alpha * (depth + 0.5).clamp(0.0, 1.0));
            });
        }
    }

    /// Draws a round sheet of glass. The point (x, y) of a disc of radius 1 appears at
    /// `middle + x * across + y * up`. `sheen` is the strength of its two bright stripes.
    fn disc(&mut self, middle: DVec2, [across, up]: [DVec2; 2], sheen: f64, rim: f64) {
        let back = DMat2::from_cols(across, up).inverse();
        let reach = DVec2::new(across.x.hypot(up.x), across.y.hypot(up.y)) + 3.0;
        let [columns, rows] = Self::span(middle - reach, middle + reach);
        for y in rows {
            for x in columns.clone() {
                let place = back * (DVec2::new(x as f64, y as f64) + 0.5 - middle);
                let r = place.length().max(1e-9);
                let inside = (1.0 - r) * r / (back.transpose() * place).length().max(1e-12);
                let along = place.dot(DVec2::new(0.8, 0.6));
                let striped = (0.10..0.34).contains(&along) || (0.42..0.50).contains(&along);
                let bright = if striped { sheen } else { 0.45 * sheen };
                self.paint(x, y, WHITE, bright * inside.clamp(0.0, 1.0));
                self.paint(x, y, WHITE, rim * (2.2 - inside.abs()).clamp(0.0, 1.0));
            }
        }
    }

    /// Hides everything outside a circle.
    fn iris(&mut self, middle: DVec2, radius: f64) {
        for y in TOP..HEIGHT {
            for x in 0..WIDTH {
                let away = middle.distance(DVec2::new(x as f64, y as f64) + 0.5);
                if away > radius {
                    self.paint(x, y, BACKGROUND, (away - radius).min(1.0));
                }
            }
        }
    }

    /// Fades the picture towards the background, and its top edge always.
    fn veil(&mut self, hidden: f64) {
        for y in TOP..HEIGHT {
            let hidden = hidden.max(1.0 - (y - TOP) as f64 / 28.0);
            if hidden > 0.0 {
                for x in 0..WIDTH {
                    self.paint(x, y, BACKGROUND, hidden);
                }
            }
        }
    }
}

/// What the camera sees: the shadows of things on a sheet that faces it.
struct View {
    sheet: Sheet,
    middle: DVec2,
    unit: f64,
}

impl View {
    fn pixel(&self, place: DVec2) -> DVec2 {
        self.middle + place * DVec2::new(self.unit, -self.unit)
    }

    fn tile(&self, shape: usize, lowest: [f64; 5]) -> [DVec2; 4] {
        let corners = self.sheet.corners(shape, lowest);
        corners.map(|place| self.pixel(place))
    }
}

/// The height of the column of cubes at (x, y). A cube fits under the glass when its middle
/// is below the sheet through the centre, which has this normal. The cube slides in while
/// its middle is within 0.15 of the sheet, so every column is whole when the glass stands
/// still.
fn height(normal: [f64; 3], x: i32, y: i32) -> f64 {
    let [p, q] = [x, y].map(|c| f64::from(c) + 0.5 - CENTRE);
    let level = CENTRE - (normal[0] * p + normal[1] * q) / normal[2];
    let next = level - 0.5 + 0.15;
    next.floor() + ease(next.rem_euclid(1.0) / 0.3)
}

/// The normal of a sheet that has only the first three directions.
fn normal(sheet: &Sheet) -> [f64; 3] {
    let [xy, xz, yz] = [[0, 1], [0, 2], [1, 2]].map(|pair| coefficient(&sheet.bivector, pair));
    [yz, -xz, xy]
}

/// Draws the cubes from the farthest column to the nearest. Cubes deep under the glass fade
/// into the background.
fn cubes(canvas: &mut Canvas, normal: [f64; 3], lift: f64, view: &View) {
    const BLOCK: Range<i32> = -4..4;
    let mut face = |shape: usize, x: i32, y: i32, z: f64| {
        let corner = [f64::from(x), f64::from(y), z];
        let above = normal.iter().zip(corner).map(|(n, c)| n * (c - CENTRE));
        let deep = lift - above.sum::<f64>();
        let clear = ((9.0 - deep) / 6.0).clamp(0.0, 1.0);
        let shade = blend(BACKGROUND, colour(shape, [x, y], 0.0), clear);
        let [x, y, z] = corner;
        canvas.tile(view.tile(shape, [x, y, z, 0.0, 0.0]), shade, 1.0);
        clear > 0.0
    };
    for x in BLOCK {
        for y in BLOCK {
            let top = height(normal, x, y);
            for (shape, a, b) in [(5, x, y + 1), (6, x + 1, y)] {
                let inside = BLOCK.contains(&a) && BLOCK.contains(&b);
                let covered = if inside {
                    height(normal, a, b)
                } else {
                    f64::NEG_INFINITY
                };
                let mut z = top - 1.0;
                while z + 1.0 > covered && face(shape, a, b, z) {
                    z -= 1.0;
                }
            }
            face(0, x, y, top);
        }
    }
}

/// Draws the stack of cubes and the glass that rests on its highest corners.
fn stack(canvas: &mut Canvas, sheet: &Sheet, view: &View, sheen: f64, rim: f64) {
    let normal = normal(sheet);
    let lift = 0.5 * normal.iter().sum::<f64>();
    cubes(canvas, normal, lift, view);
    let seen = |weights: [f64; 5]| -> DVec2 {
        let arrows = view.sheet.arrows.iter().zip(weights);
        arrows.map(|(arrow, weight)| *arrow * weight).sum()
    };
    let [x, y, z] = normal.map(|n| n * lift);
    let middle = view.pixel(seen([x, y, z, 0.0, 0.0]));
    let sides = [sheet.arrows.map(|a| a.x), sheet.arrows.map(|a| a.y)];
    let axes = sides.map(|side| view.pixel(seen(side) * GLASS) - view.middle);
    canvas.disc(middle, axes, sheen, rim);
}

/// The middle of the picture of a shape in the panel.
fn icon(shape: usize) -> DVec2 {
    let (column, row) = (shape % 5, shape / 5);
    DVec2::new(1330.0 + 122.0 * column as f64, 660.0 + 178.0 * row as f64)
}

/// Draws the directions as arrows, and under them the shape that each pair makes.
fn panel(canvas: &mut Canvas, sheet: &Sheet, turn: f64, alpha: f64) {
    let flip = DVec2::new(1.0, -1.0);
    for (k, arrow) in sheet.arrows.iter().enumerate() {
        let colour = if k < 3 { WHITE } else { MINT };
        let along = *arrow * flip * 165.0;
        canvas.arrow(DVec2::new(1574.0, 380.0), along, colour, alpha);
    }
    for shape in 0..PAIRS.len() {
        let corners = sheet.corners(shape, [0.0; 5]);
        let middle = 0.5 * (corners[0] + corners[2]);
        let corners = corners.map(|place| icon(shape) + (place - middle) * flip * 74.0);
        canvas.tile(corners, colour(shape, [0, 1], turn), alpha);
    }
}

struct Film {
    /// The tiles of every frame that shows the flat view through the glass.
    tiles: Vec<BTreeSet<Tile>>,
}

impl Film {
    fn new() -> Self {
        let tiles = (0..FRAMES).into_par_iter().map(|frame| {
            let pose = Pose::at(seconds(frame));
            if stacked(seconds(frame)) {
                BTreeSet::new()
            } else {
                Sheet::new(&glass(pose.turn)).tiles(pose.reach())
            }
        });
        Self {
            tiles: tiles.collect(),
        }
    }

    fn frame(&self, frame: usize) -> Canvas {
        let t = seconds(frame);
        let pose = Pose::at(t);
        let sheet = Sheet::new(&glass(pose.turn));
        let mut canvas = Canvas::new();
        let view = |sheet| View {
            sheet,
            middle: pose.middle,
            unit: pose.unit,
        };
        if stacked(t) {
            let camera = Sheet::new(&(spin(pose.azimuth) * raise(pose.lean)));
            let shown = ramp(t, STACK + 0.6, STACK + 1.8);
            let sheen = 0.22 * shown * (1.0 - ramp(t, FLAT - 0.9, FLAT));
            stack(&mut canvas, &sheet, &view(camera), sheen, 0.95 * shown);
            canvas.iris(pose.middle, pose.iris);
        } else {
            let view = view(sheet);
            self.floor(&mut canvas, &view, frame, pose.turn);
            canvas.iris(pose.middle, pose.iris);
            let axes = [DVec2::X, DVec2::NEG_Y].map(|side| side * pose.iris);
            canvas.disc(pose.middle, axes, 0.0, 0.95);
            let shown = panel_shown(t);
            if shown > 0.0 {
                panel(&mut canvas, &view.sheet, pose.turn, shown);
            }
        }
        canvas.veil(ease(1.0 - (t - BOARD).abs() / 0.35));
        canvas
    }

    /// Draws the tiles of a frame. Tiles come and go while the glass turns, and new ones
    /// fade in over the old ones across seven frames.
    fn floor(&self, canvas: &mut Canvas, view: &View, frame: usize, turn: f64) {
        let nearby = frame.saturating_sub(3)..(frame + 4).min(FRAMES);
        let sets = self.tiles[nearby].iter().filter(|set| !set.is_empty());
        let mut drawn = BTreeSet::new();
        for (age, set) in sets.enumerate() {
            let alpha = 1.0 - age as f64 / 7.0;
            for &(shape, corner) in set {
                if drawn.insert((shape, corner)) {
                    let shade = colour(shape, [corner[0], corner[1]], turn);
                    canvas.tile(view.tile(shape, corner.map(f64::from)), shade, alpha);
                }
            }
        }
    }

    fn send(&self, mut pipe: ChildStdin) -> io::Result<()> {
        const BATCH: usize = 48;
        for start in (0..FRAMES).step_by(BATCH) {
            let batch = start..(start + BATCH).min(FRAMES);
            let images: Vec<_> = batch.into_par_iter().map(|i| self.frame(i)).collect();
            for image in images {
                pipe.write_all(&image.pixels)?;
            }
        }
        Ok(())
    }
}

const HEADER: &str = r"[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Segoe UI,36,&H00FFF6F3,&H00FFF6F3,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
";

/// The captions, the headings of the panel and the areas in it, as an ASS subtitle track.
fn script() -> String {
    let mut script = HEADER.to_owned();
    let mut write = |start: f64, end: f64, tags: &str, text: &str| {
        let time = |t: f64| {
            let hundredths = (t * 100.0).round() as u32;
            let (seconds, rest) = (hundredths / 100, hundredths % 100);
            format!("0:{:02}:{:02}.{rest:02}", seconds / 60, seconds % 60)
        };
        let (start, end) = (time(start), time(end));
        writeln!(
            script,
            "Dialogue: 0,{start},{end},Main,,0,0,0,,{{{tags}}}{text}"
        )
        .expect("a String is writable");
    };
    let last = SECONDS as f64;
    for (i, (start, title, more)) in CAPTIONS.into_iter().enumerate() {
        let end = CAPTIONS.get(i + 1).map_or(last, |next| next.0);
        let out = if end < last { 120 } else { 0 };
        let tags = format!(r"\pos(64,22)\fs66\b1\fad(200,{out})");
        write(start, end, &tags, title);
        let tags = format!(r"\pos(66,96)\fs38\1c&HD8C0B0&\fad(400,{out})");
        write(start, end, &tags, more);
    }
    for (y, size, text) in HEADINGS {
        let tags = format!(r"\an5\pos(1574,{y})\fs{size}\1c&HD8C0B0&\fad(900,500)");
        write(FLAT + 0.4, END, &tags, text);
    }
    for t in (0..FRAMES).map(seconds) {
        let shown = panel_shown(t);
        if shown <= 0.0 {
            continue;
        }
        let sheet = Sheet::new(&glass(Pose::at(t).turn));
        let hidden = ((1.0 - shown) * 255.0) as u8;
        for shape in 0..PAIRS.len() {
            let (place, area) = (icon(shape), sheet.area(shape));
            if area >= 0.005 {
                let (x, y) = (place.x, place.y + 80.0);
                let tags = format!(r"\an5\pos({x},{y})\fs34\alpha&H{hidden:02X}&");
                write(t, t + seconds(1), &tags, &format!("{area:.2}"));
            }
        }
    }
    script
}

fn encode(path: &Path, track: &str, film: &Film) -> io::Result<()> {
    let mut child = Command::new("ffmpeg")
        .current_dir(env::temp_dir())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pixel_format", "rgb24"])
        .args(["-video_size", &format!("{WIDTH}x{HEIGHT}")])
        .args(["-framerate", &FPS.to_string(), "-i", "pipe:0"])
        .arg("-vf")
        .arg(format!("ass={track},scale=out_color_matrix=bt709"))
        .args(["-colorspace", "bt709", "-color_primaries", "bt709"])
        .args(["-color_trc", "bt709", "-pix_fmt", "yuv420p"])
        .args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
        .args(["-movflags", "+faststart"])
        .arg(path::absolute(path)?)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Cannot start FFmpeg ({error}). Install FFmpeg to write the MP4."),
            )
        })?;
    let sent = film.send(child.stdin.take().expect("piped video input"));
    if !child.wait()?.success() {
        return Err(io::Error::other(
            "FFmpeg failed to encode the movie. Check libass and libx264 support.",
        ));
    }
    sent
}

fn write_movie(path: &Path) -> io::Result<()> {
    let name = format!("seagrass-penrose-{}.ass", process::id());
    let temp = env::temp_dir().join(&name);
    let mut file = File::create_new(&temp)?;
    println!("Encoding {SECONDS} seconds of video with FFmpeg...");
    let written = file.write_all(script().as_bytes());
    drop(file);
    let result = written.and_then(|()| encode(path, &name, &Film::new()));
    fs::remove_file(temp)?;
    result?;
    println!("Movie saved to {}", path.display());
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let output = match (args.next(), args.next(), args.next()) {
        (None, None, None) => PathBuf::from("target/penrose.mp4"),
        (Some(flag), Some(path), None) if flag == "--out" => PathBuf::from(path),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --out PATH.mp4",
            ));
        }
    };
    if let Some(folder) = output.parent() {
        fs::create_dir_all(folder)?;
    }
    compare();
    write_movie(&output)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::f64::consts::FRAC_1_SQRT_2;

    use super::*;

    #[test]
    fn flat_glass_shows_a_chessboard() {
        let sheet = Sheet::new(&(glass(0.0) * spin(45.0)));
        let tiles = sheet.tiles(DVec2::splat(4.0));
        assert_eq!(tiles.len(), 64, "one tile for each unit of glass");
        for (shape, corner) in tiles {
            assert_eq!(shape, 0, "a square along e1 and e2");
            assert_eq!(corner[2..], [0; 3], "no steps along the other directions");
        }
    }

    /// The film's claim: from straight above the glass, the faces of the cubes that show are
    /// the tiles.
    #[test]
    fn the_steps_of_the_stack_are_the_tiles() {
        let sheet = Sheet::new(&glass(1.0));
        let normal = normal(&sheet);
        let tiles = sheet.tiles(DVec2::splat(20.0));
        let whole = |x, y| {
            let top = height(normal, x, y);
            assert_eq!(top, top.round(), "the column at ({x}, {y}) stands still");
            top as i32
        };
        let mut faces = 0;
        for (x, y) in (-6..6).flat_map(|x| (-6..6).map(move |y| (x, y))) {
            let top = whole(x, y);
            let behind = (whole(x, y + 1)..top).map(|z| (5, [x, y + 1, z, 0, 0]));
            let beside = (whole(x + 1, y)..top).map(|z| (6, [x + 1, y, z, 0, 0]));
            for face in behind.chain(beside).chain([(0, [x, y, top, 0, 0])]) {
                assert!(tiles.contains(&face), "{face:?} is no tile");
                faces += 1;
            }
        }
        assert_eq!(faces, 3 * 144, "each cube on top shows three faces");
    }

    /// Finds gaps, however thin. Tiles reach less than two units from their middle, so sides
    /// further inside the window have both of their tiles.
    #[test]
    fn every_side_joins_two_tiles() {
        let reach = DVec2::splat(9.0);
        for turn in [0.0, 0.3, 1.0, 1.01, 1.2, 1.6, 1.95, 2.0] {
            let sheet = Sheet::new(&glass(turn));
            let mut sides = BTreeMap::new();
            for (shape, corner) in sheet.tiles(reach) {
                let steps: [[i32; 5]; 2] =
                    PAIRS[shape].map(|k| array::from_fn(|i| i32::from(i == k)));
                for [along, across] in [steps, [steps[1], steps[0]]] {
                    for start in [corner, array::from_fn(|i| corner[i] + across[i])] {
                        let place = sheet.shadow(start.map(f64::from));
                        if place.abs().cmple(reach - 3.0).all() {
                            *sides.entry((start, along)).or_insert(0) += 1;
                        }
                    }
                }
            }
            assert!(sides.len() > 250, "only {} sides at {turn}", sides.len());
            for (side, count) in sides {
                assert_eq!(count, 2, "tiles at {side:?} when the glass is at {turn}");
            }
        }
    }

    /// The window holds 6400 units of glass, which gives the numbers to about 1%.
    #[test]
    fn the_bivector_counts_the_tiles() {
        for turn in [0.7, 1.0, 1.5, 2.0] {
            let sheet = Sheet::new(&glass(turn));
            let mut counts = [0.0; 10];
            for (shape, _) in sheet.tiles(DVec2::splat(40.0)) {
                counts[shape] += 1.0 / 6400.0;
            }
            for (shape, count) in counts.into_iter().enumerate() {
                let miss = (count - sheet.area(shape)).abs();
                assert!(miss < 0.01, "shape {shape} is off by {miss} at {turn}");
            }
        }
    }

    #[test]
    fn the_finished_glass_shows_the_pentagrid() {
        let sheet = Sheet::new(&glass(2.0));
        let reach = DVec2::new(15.0, 9.0);
        assert_eq!(sheet.tiles(reach), pentagrid(reach), "other tiles");
        for (arrow, degrees) in sheet.arrows.into_iter().zip(STAR) {
            let arm = DVec2::from_angle(degrees.to_radians()) * 0.4_f64.sqrt();
            assert!(arrow.distance(arm) < 1e-12, "the arrow at {degrees}°");
        }
    }

    #[test]
    fn the_two_last_tilts_commute() {
        let first = tilt(
            [-1.0, 1.0, 0.0, 0.0, 0.0],
            STAR.map(|d| d.to_radians().cos()),
            0.7,
        );
        let second = tilt(
            [-1.0, -1.0, 2.0, 0.0, 0.0],
            STAR.map(|d| d.to_radians().sin()),
            0.7,
        );
        let miss = (&first * &second - &second * &first).norm();
        assert!(miss < 1e-15, "the products differ by {miss}");
        assert!(
            (glass(0.0) - spin(135.0)).norm() < FRAC_1_SQRT_2 * 1e-15,
            "no tilt at 0"
        );
    }
}
