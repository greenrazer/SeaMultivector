//! Is there a simple path on 18 vertices? Seventeen outer products in an algebra of 18 null
//! dimensions answer in under a second a question that exhaustive search and colour coding cannot.
//!
//! A simple path visits no vertex twice, and finding one on k vertices is NP-hard when k is part
//! of the input: a path on all n vertices is a Hamiltonian path. The Grassmann algebra, which is
//! the geometric algebra of a metric where every basis vector squares to zero (signature
//! (0, 0, 18) here), turns "no vertex twice" into arithmetic:
//!
//! * Give every vertex v a random vector `a(v)` on e1 to ek and every arc a random weight.
//! * A walk v1 → v2 → ... → vk becomes the product of its weights times
//!   `a(vk) ^ ... ^ a(v2) ^ a(v1)`. That outer product is the determinant of the k vectors, on the
//!   single blade e1...k. A walk that repeats a vertex repeats a vector, so its product is zero.
//! * The sum over all walks of k vertices therefore keeps only the simple paths, and outer
//!   products distribute over sums, so the sum never lists a walk: with `W(v)` the sum over the
//!   walks that end at v, one more step is `W'(v) = a(v) ^ (sum of weight(u → v) W(u))`.
//!
//! The answer is the coefficient of e1...k after k - 1 steps. Without a path it is zero. With one
//! it is a non-zero polynomial of degree 2k - 1 in the random numbers, which are integers modulo a
//! prime p held exactly in floating point, so it comes out zero with probability at most
//! (2k - 1) / p (Schwartz and Zippel), and a non-zero result is a proof that a path exists.
//!
//! The work is k 2ᵏ⁻¹ multiply-adds per vertex plus 2ᵏ per arc. Depth-first search follows every
//! simple path, of which there can be nᵏ, and colour coding (Alon, Yuster and Zwick, 1995), the
//! textbook remedy, needs about eᵏ random colourings of 2ᵏ work each. 2ᵏ ties the best bound known
//! for directed graphs (Williams, 2009, in a group algebra); Brand, Dell and Husfeldt (2018)
//! described the exterior algebra form used here.
//!
//! The algebra has 2¹⁸ = 262,144 basis blades. A walk of j vertices stores only the C(18, j) of
//! grade j, a vertex's vector stores 18, and each step is one batched outer product over all
//! vertices on any [`Backend`]. A dense library would store all 262,144 per value and visit 2³⁶
//! coefficient pairs per product.
//!
//! Run with `cargo run --release --example paths`. Options: `--leaves N` (the size of the graphs),
//! `--budget SECONDS` (how long the two other methods may take per graph), `--seed N`, and
//! `--backend cpu|simd|gpu` (the last two need `--features simd` and `--features gpu`, and the GPU
//! computes in `f32` with a smaller prime, though batches this small stay on the CPU). Everything
//! outside the products runs on one thread, so compare times without `--features rayon`.
//!
//! The graphs are chosen to be hard: the answer is "no", or one path hides among 10²⁰ shorter
//! ones. When paths are plentiful, any of the three methods finds one at once.

use std::env;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, Coefficient, CpuBackend, Multivector, Product, Signature,
};

/// The Grassmann algebra of 18 dimensions: every basis vector squares to zero.
type Grassmann = Signature<0, 0, 18>;
/// The longest path the algebra can look for: one dimension per vertex.
const DIM: usize = 18;
/// The chance a randomised method may miss a path that exists.
const MISS: f64 = 1e-6;

// ---------------------------------------------------------------------------------------------
// Exact arithmetic in floating point
// ---------------------------------------------------------------------------------------------

/// A coefficient type used as the integers modulo a prime.
///
/// A float counts without gaps up to 2 to the power of its mantissa bits. A product of a vertex's
/// vector with a walk sum adds at most 18 products of two residues per blade, so with
/// 18 p² below that power every product is exact, and reducing modulo p between products keeps it
/// so.
trait Exact: Coefficient {
    /// The largest prime p with 18 p² below 2²⁴ (`f32`) or 2⁵³ (`f64`).
    const PRIME: u64;

    /// This integer modulo [`PRIME`](Exact::PRIME).
    fn residue(self) -> u64;

    /// The residue as a coefficient.
    fn from_residue(residue: u64) -> Self;
}

impl Exact for f32 {
    const PRIME: u64 = 953;

    fn residue(self) -> u64 {
        (self as i64).rem_euclid(Self::PRIME as i64) as u64
    }

    fn from_residue(residue: u64) -> Self {
        residue as Self
    }
}

impl Exact for f64 {
    const PRIME: u64 = 16_777_213;

    fn residue(self) -> u64 {
        (self as i64).rem_euclid(Self::PRIME as i64) as u64
    }

    fn from_residue(residue: u64) -> Self {
        residue as Self
    }
}

/// A small deterministic random number generator (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number from 0 to `bound - 1`.
    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

// ---------------------------------------------------------------------------------------------
// Graphs
// ---------------------------------------------------------------------------------------------

/// A directed graph; an undirected edge is an arc each way.
struct Graph {
    /// The vertices with an arc to each vertex.
    incoming: Vec<Vec<usize>>,
    /// The vertices each vertex has an arc to.
    outgoing: Vec<Vec<usize>>,
}

impl Graph {
    fn new(vertices: usize) -> Self {
        Self {
            incoming: vec![Vec::new(); vertices],
            outgoing: vec![Vec::new(); vertices],
        }
    }

    fn len(&self) -> usize {
        self.incoming.len()
    }

    fn arcs(&self) -> usize {
        self.incoming.iter().map(Vec::len).sum()
    }

    fn add_arc(&mut self, from: usize, to: usize) {
        self.outgoing[from].push(to);
        self.incoming[to].push(from);
    }

    fn add_edge(&mut self, a: usize, b: usize) {
        self.add_arc(a, b);
        self.add_arc(b, a);
    }

    /// `hubs` vertices each joined to every one of `leaves` others.
    ///
    /// A simple path cannot pass from leaf to leaf without a hub between them, so its longest
    /// path has `2 hubs + 1` vertices, yet it has about `hubs! leaves^(hubs + 1)` paths that long.
    fn hubs(hubs: usize, leaves: usize) -> Self {
        let mut graph = Self::new(hubs + leaves);
        for hub in 0..hubs {
            for leaf in hubs..hubs + leaves {
                graph.add_edge(hub, leaf);
            }
        }
        graph
    }

    /// [`hubs`](Self::hubs) with 8 hubs, whose longest path has 17 vertices, next to a separate
    /// path on 18 vertices, with the vertices of both numbered in random order. Those 18 are the
    /// only simple path that long.
    fn needle(leaves: usize, random: &mut Random) -> Self {
        let haystack = Self::hubs(8, leaves);
        let vertices = haystack.len() + DIM;
        let mut number: Vec<usize> = (0..vertices).collect();
        for i in (1..vertices).rev() {
            number.swap(i, random.below(i as u64 + 1) as usize);
        }
        let mut graph = Self::new(vertices);
        for (to, sources) in haystack.incoming.iter().enumerate() {
            for from in sources {
                graph.add_arc(number[*from], number[to]);
            }
        }
        for i in haystack.len() + 1..vertices {
            graph.add_edge(number[i - 1], number[i]);
        }
        graph
    }

    /// A graph with each possible arc present with probability `percent` in 100.
    fn random(vertices: usize, percent: u64, random: &mut Random) -> Self {
        let mut graph = Self::new(vertices);
        for from in 0..vertices {
            for to in 0..vertices {
                if from != to && random.below(100) < percent {
                    graph.add_arc(from, to);
                }
            }
        }
        graph
    }
}

/// What a method concluded about a graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Answer {
    /// It found a path.
    Path,
    /// It found none, having done all its work.
    NoPath,
    /// It ran out of time.
    GaveUp,
}

// ---------------------------------------------------------------------------------------------
// The exterior algebra
// ---------------------------------------------------------------------------------------------

/// The number of independent runs after which a method that misses a path with probability
/// `miss` per run misses it with probability below [`MISS`].
fn runs_needed(miss: f64) -> f64 {
    (MISS.ln() / miss.ln()).ceil().max(1.0)
}

/// A random vector on e1 to e`length` for each of `vertices` vertices.
fn vertex_vectors<T: Exact>(
    vertices: usize,
    length: usize,
    random: &mut Random,
) -> Batch<T, Grassmann> {
    let basis = (0..length).map(|i| (BladeIndex::new(1 << i), T::one()));
    // The blade set of a batch is that of any value storing the same blades.
    let template = Multivector::<T, Grassmann>::from_blades(Grassmann::default(), basis)
        .expect("e1 to e18 are in the algebra");
    let planes = (0..length * vertices)
        .map(|_| T::from_residue(1 + random.below(T::PRIME - 1)))
        .collect();
    Batch::from_planes(
        Grassmann::default(),
        template.blades().clone(),
        vertices,
        planes,
    )
    .expect("one plane per basis vector")
}

/// For every vertex v, the sum over its incoming arcs u → v of `weights[v][..] walks[u]`, modulo
/// the prime. Element v of `walks` is the sum over the walks that end at v.
fn gather<T: Exact>(
    graph: &Graph,
    weights: &[Vec<u64>],
    walks: &Batch<T, Grassmann>,
) -> Batch<T, Grassmann> {
    let vertices = graph.len();
    let mut planes = Vec::with_capacity(walks.planes().len());
    let mut residues = vec![0; vertices];
    for plane in walks.planes().chunks_exact(vertices) {
        for (residue, coefficient) in residues.iter_mut().zip(plane) {
            *residue = coefficient.residue();
        }
        for (sources, weights) in graph.incoming.iter().zip(weights) {
            // Each term is below 2⁴⁸, so a vertex would need 65,536 arcs to overflow.
            let sum: u64 = sources
                .iter()
                .zip(weights)
                .map(|(u, w)| w * residues[*u])
                .sum();
            planes.push(T::from_residue(sum % T::PRIME));
        }
    }
    Batch::from_planes(
        Grassmann::default(),
        walks.blades().clone(),
        vertices,
        planes,
    )
    .expect("one plane per blade of the walks")
}

/// Whether the sum over all walks of `length` vertices is non-zero, for one choice of random
/// vectors and weights. `true` proves a simple path on `length` vertices exists.
fn walk_sum_is_nonzero<T: Exact, B: Backend<T>>(
    backend: &B,
    graph: &Graph,
    length: usize,
    random: &mut Random,
) -> bool {
    let vectors = vertex_vectors::<T>(graph.len(), length, random);
    let weights: Vec<Vec<u64>> = graph
        .incoming
        .iter()
        .map(|sources| {
            sources
                .iter()
                .map(|_| 1 + random.below(T::PRIME - 1))
                .collect()
        })
        .collect();
    let on_backend = backend.upload(&vectors);
    // A walk of one vertex is that vertex's vector.
    let mut walks = vectors;
    for _ in 1..length {
        let reached = backend.upload(&gather(graph, &weights, &walks));
        walks = backend.download(&backend.product(Product::Outer, &on_backend, &reached));
    }
    // Only e1...length is left, one coefficient per vertex.
    let total: u64 = walks.planes().iter().map(|c| c.residue()).sum();
    !total.is_multiple_of(T::PRIME)
}

/// Looks for a simple path on `length` vertices with the exterior algebra.
fn exterior_algebra<T: Exact, B: Backend<T>>(
    backend: &B,
    graph: &Graph,
    length: usize,
    random: &mut Random,
) -> Answer {
    assert!(
        (2..=DIM).contains(&length),
        "the algebra holds paths on 2 to {DIM} vertices, not {length}"
    );
    let miss = (2 * length - 1) as f64 / T::PRIME as f64;
    for _ in 0..runs_needed(miss) as usize {
        if walk_sum_is_nonzero(backend, graph, length, random) {
            return Answer::Path;
        }
    }
    Answer::NoPath
}

// ---------------------------------------------------------------------------------------------
// The two other methods
// ---------------------------------------------------------------------------------------------

/// Depth-first search over every simple path.
struct Search<'graph> {
    graph: &'graph Graph,
    length: usize,
    on_path: Vec<bool>,
    extended: u64,
    deadline: Instant,
}

impl Search<'_> {
    /// Extends a path of `so_far` vertices that ends at `end`.
    fn extend(&mut self, end: usize, so_far: usize) -> Answer {
        if so_far == self.length {
            return Answer::Path;
        }
        self.extended += 1;
        if self.extended.is_multiple_of(1 << 16) && Instant::now() > self.deadline {
            return Answer::GaveUp;
        }
        self.on_path[end] = true;
        let graph = self.graph;
        for next in &graph.outgoing[end] {
            if !self.on_path[*next] {
                let answer = self.extend(*next, so_far + 1);
                if answer != Answer::NoPath {
                    return answer;
                }
            }
        }
        self.on_path[end] = false;
        Answer::NoPath
    }
}

/// Looks for a simple path on `length` vertices by trying every one, until `deadline`.
fn depth_first_search(graph: &Graph, length: usize, deadline: Instant) -> Answer {
    let mut search = Search {
        graph,
        length,
        on_path: vec![false; graph.len()],
        extended: 0,
        deadline,
    };
    for start in 0..graph.len() {
        let answer = search.extend(start, 1);
        if answer != Answer::NoPath {
            return answer;
        }
    }
    Answer::NoPath
}

/// The chance that a random colouring gives the vertices of one path `length` different colours.
fn colourful_chance(length: usize) -> f64 {
    (1..=length).map(|i| i as f64 / length as f64).product()
}

/// One round of colour coding: colours the vertices at random with `length` colours and looks for
/// a path whose colours all differ, which is then simple.
///
/// `reached[set]` holds the vertices where a path ends that uses exactly the colours of `set`,
/// as one bit per vertex, so a step tests 64 arcs at a time.
fn colourful_path_exists(graph: &Graph, length: usize, random: &mut Random) -> bool {
    let words = graph.len().div_ceil(64);
    let mut classes = vec![Vec::new(); length];
    for vertex in 0..graph.len() {
        classes[random.below(length as u64) as usize].push(vertex);
    }
    let sources: Vec<Vec<u64>> = graph
        .incoming
        .iter()
        .map(|incoming| {
            let mut bits = vec![0; words];
            for u in incoming {
                bits[u / 64] |= 1 << (u % 64);
            }
            bits
        })
        .collect();
    let all = (1_usize << length) - 1;
    let mut reached = vec![0_u64; (all + 1) * words];
    for set in 1..=all {
        let (before, after) = reached.split_at_mut(set * words);
        let here = &mut after[..words];
        for (colour, class) in classes.iter().enumerate() {
            if set & (1 << colour) == 0 {
                continue;
            }
            let rest = set ^ (1 << colour);
            let previous = &before[rest * words..(rest + 1) * words];
            for v in class {
                let arrives =
                    rest == 0 || sources[*v].iter().zip(previous).any(|(a, b)| a & b != 0);
                if arrives {
                    here[v / 64] |= 1 << (v % 64);
                }
            }
        }
    }
    reached[all * words..].iter().any(|word| *word != 0)
}

/// Looks for a simple path on `length` vertices by colour coding, until `deadline`. Also returns
/// the time all the rounds it needs would take.
fn colour_coding(
    graph: &Graph,
    length: usize,
    random: &mut Random,
    deadline: Instant,
) -> (Answer, Duration) {
    let rounds = runs_needed(1.0 - colourful_chance(length));
    let start = Instant::now();
    let mut done = 0.0;
    while done < rounds {
        if colourful_path_exists(graph, length, random) {
            return (Answer::Path, start.elapsed());
        }
        done += 1.0;
        if Instant::now() > deadline {
            return (Answer::GaveUp, start.elapsed().mul_f64(rounds / done));
        }
    }
    (Answer::NoPath, start.elapsed())
}

// ---------------------------------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------------------------------

/// The three methods must agree on small random graphs, where all of them finish.
fn check<T: Exact, B: Backend<T>>(backend: &B, random: &mut Random) -> usize {
    let far = Instant::now() + Duration::from_secs(3600);
    let (mut graphs, mut with_path) = (0, 0);
    for vertices in 7..=11 {
        for length in 2..=7 {
            for percent in [8, 14, 22] {
                let graph = Graph::random(vertices, percent, random);
                let exact = depth_first_search(&graph, length, far);
                let algebra = exterior_algebra(backend, &graph, length, random);
                let (colours, _) = colour_coding(&graph, length, random, far);
                assert_eq!(
                    algebra, exact,
                    "the exterior algebra disagrees with exhaustive search on {length} vertices"
                );
                assert_eq!(
                    colours, exact,
                    "colour coding disagrees with exhaustive search on {length} vertices"
                );
                graphs += 1;
                with_path += usize::from(exact == Answer::Path);
            }
        }
    }
    assert!(
        with_path * 5 > graphs && with_path * 5 < graphs * 4,
        "the check graphs should mix both answers, not {with_path} of {graphs}"
    );
    graphs
}

/// A duration in the largest unit that keeps it above 1.
fn readable(time: Duration) -> String {
    let seconds = time.as_secs_f64();
    match seconds {
        s if s < 1e-3 => format!("{:.0} µs", 1e6 * s),
        s if s < 1.0 => format!("{:.0} ms", 1e3 * s),
        s if s < 120.0 => format!("{s:.1} s"),
        s if s < 7200.0 => format!("{:.0} min", s / 60.0),
        s if s < 172_800.0 => format!("{:.0} h", s / 3600.0),
        s if s < 63_072_000.0 => format!("{:.0} days", s / 86400.0),
        s => format!("{:.0} years", s / 31_536_000.0),
    }
}

/// An answer and the time it took, or would take.
fn cell(found: Answer, time: Duration) -> String {
    match found {
        Answer::Path => format!("yes in {}", readable(time)),
        Answer::NoPath => format!("no in {}", readable(time)),
        Answer::GaveUp => format!("gave up, needs {}", readable(time)),
    }
}

/// Runs the three methods on one graph and prints a row. Depth-first search is not run again
/// once it gave up on an easier graph (`searching` false).
fn row<T: Exact, B: Backend<T>>(
    backend: &B,
    graph: &Graph,
    length: usize,
    expected: Answer,
    budget: Duration,
    searching: &mut bool,
    random: &mut Random,
) {
    let start = Instant::now();
    let found = exterior_algebra(backend, graph, length, random);
    let algebra = cell(found, start.elapsed());
    assert_eq!(found, expected, "the exterior algebra got {length} wrong");

    let mut search = "-".to_owned();
    if *searching {
        let start = Instant::now();
        let found = depth_first_search(graph, length, start + budget);
        // How long the search would need is not known, only that the budget was not enough.
        search = match found {
            Answer::GaveUp => "gave up".to_owned(),
            _ => cell(found, start.elapsed()),
        };
        assert!(
            found == expected || found == Answer::GaveUp,
            "depth-first search got {length} wrong"
        );
        *searching = found != Answer::GaveUp;
    }

    let start = Instant::now();
    let (found, time) = colour_coding(graph, length, random, start + budget);
    assert!(
        found == expected || found == Answer::GaveUp,
        "colour coding got {length} wrong"
    );

    println!(
        "{length:>4} {:>9} {:>6}   {algebra:<17}{search:<17}{}",
        graph.len(),
        graph.arcs(),
        cell(found, time),
    );
}

struct Options {
    leaves: usize,
    budget: Duration,
    seed: u64,
    backend: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            leaves: 60,
            budget: Duration::from_secs(2),
            seed: 1,
            backend: "cpu".to_owned(),
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let text = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            let number = || {
                text.parse::<u64>()
                    .ok()
                    .filter(|n| *n > 0)
                    .unwrap_or_else(|| panic!("{flag} needs a positive number, not {text}"))
            };
            match flag.as_str() {
                "--leaves" => options.leaves = number() as usize,
                "--budget" => options.budget = Duration::from_secs(number()),
                "--seed" => options.seed = number(),
                "--backend" => options.backend = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        assert!(
            options.leaves >= DIM,
            "--leaves needs at least {DIM}, so that the longest paths fit"
        );
        options
    }
}

fn run<T: Exact, B: Backend<T>>(backend: &B, name: &str, options: &Options) {
    let mut random = Random(options.seed);
    println!(
        "{name}, integers modulo {} (a run misses a path on 18 vertices with probability below {:.0e})",
        T::PRIME,
        35.0 / T::PRIME as f64
    );
    let graphs = check(backend, &mut random);
    println!("all three methods agree on {graphs} small random graphs\n");

    let Options { leaves, budget, .. } = *options;
    println!(
        "Is there a simple path on k vertices? h hubs, each joined to {leaves} leaves: the longest \
         path has 2h + 1 vertices,\nso k = 2h + 2 asks for one that is not there. The other two \
         methods get {} per graph.\n",
        readable(budget)
    );
    println!("   k  vertices   arcs   exterior algebra depth-first      colour coding");
    let mut searching = true;
    for hubs in 2..=8 {
        let graph = Graph::hubs(hubs, leaves);
        row(
            backend,
            &graph,
            2 * hubs + 2,
            Answer::NoPath,
            budget,
            &mut searching,
            &mut random,
        );
    }

    println!(
        "\nThe last graph next to one separate path on 18 vertices, all numbered in random order:\n"
    );
    let graph = Graph::needle(leaves, &mut random);
    row(
        backend,
        &graph,
        DIM,
        Answer::Path,
        budget,
        &mut true,
        &mut random,
    );
}

fn main() {
    let options = Options::parse();
    println!("Grassmann algebra, signature (0, 0, 18): 18 null dimensions, 262144 basis blades");
    match options.backend.as_str() {
        "cpu" => run::<f64, _>(&CpuBackend::parallel(), "CpuBackend", &options),
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let name = format!("SimdBackend ({})", backend.instruction_set());
            run::<f64, _>(&backend, &name, &options);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            run::<f32, _>(&backend, &name, &options);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
