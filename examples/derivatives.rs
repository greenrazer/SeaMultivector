//! Every mixed derivative of a function of nine variables from one evaluation, exact to rounding,
//! where finite differences need up to 512 evaluations and lose their digits.
//!
//! Take an algebra in which every basis vector squares to zero, signature (0, 0, 18), and pair
//! its 18 vectors into nine bivectors ε1 = e1 e2, ε2 = e3 e4, ..., ε9 = e17 e18. Each εi squares
//! to zero and they commute with one another, so they behave as nine independent "infinitely
//! small" numbers. Now evaluate a function at (x1 + ε1, ..., x9 + ε9) instead of (x1, ..., x9),
//! with the ordinary geometric product and sum. Since εi² = 0, a Taylor expansion of the function
//! stops after the terms that are first order in each variable, and nothing is approximated:
//!
//! * the scalar part of the result is the function's value,
//! * the coefficient of εi is the first derivative ∂f/∂xi,
//! * the coefficient of εi εj is the mixed second derivative ∂²f/∂xi∂xj,
//! * and so on up to ε1 ε2 ... ε9, which holds ∂⁹f/∂x1...∂x9.
//!
//! That is one coefficient for each of the 2⁹ = 512 subsets of the variables. Only derivatives
//! that are first order in each variable appear: ∂²f/∂x1² is not among them, because ε1² = 0
//! discards it. (Giving one variable two infinitesimals, x1 + ε1 + ε2, would recover it.)
//!
//! Polynomials need nothing more than `*` and `+`. For `exp`, `1/x`, `sqrt`, `ln`, `sin` and
//! `cos`, split the argument into its scalar part x and the rest n. Every term of n holds an ε,
//! so n¹⁰ = 0 and the Taylor series of the function around x, in powers of n, ends after at most
//! nine terms. That finite sum is the exact answer.
//!
//! Two things are on show:
//!
//! * The algebra has 2¹⁸ = 262,144 basis blades, and a value stores only the ones its function
//!   couples. A potential of three particles that interact in pairs stores 169 blades, because no
//!   term involves all three particles, and nobody had to say so in advance. A dense library
//!   would store all 262,144 per value. The same code runs on single values and, a batch of
//!   points at a time, on any [`Backend`].
//! * Finite differences, the method most programmers reach for, need 2ᵐ evaluations for one mixed
//!   derivative of order m and keep fewer digits with every order: about 11 of 16 at order 1, 5
//!   at order 3 and fewer than 2 at order 9, even with the best step for each. The example
//!   measures both methods against closed forms, hands finite differences that best step, and
//!   reuses every evaluation when all 512 derivatives are wanted (3⁹ = 19,683 evaluations).
//!
//! What this is not: a faster automatic differentiation. Dual numbers and hyper-dual numbers are
//! this same idea, and a library written for them (or one that generates code for a function)
//! would tie or beat this example on speed. The comparison here is with finite differences only.
//! Nor does it win on time when one derivative is wanted of a cheap function: 512 evaluations of
//! a neuron take microseconds, and the program prints that. It is faster when all 512 are wanted,
//! and what it buys at every order is accuracy that finite differences cannot reach at any cost
//! in `f64`.
//!
//! "Exact" means that nothing is truncated; rounding remains. The terms of a series partly
//! cancel, more so for higher orders, so the last digits of a ninth-order derivative are less
//! sure than those of the value: the program prints the largest error it meets at every order.
//! In `f32`, which is what the GPU computes in, that leaves 7 digits of the low orders and 2 or 3
//! of the ninth.
//!
//! Run with `cargo run --release --example derivatives`. Options: `--points N` (the batch size),
//! `--seed N`, and `--backend cpu|simd|gpu` (the last two need `--features simd` and
//! `--features gpu`). The GPU keeps batches below 20,000 points on the CPU, so pass
//! `--points 20000` or more to reach it. A [`Backend`] offers products only, so sums and the
//! coefficients of the series are computed on the CPU between products, and on a GPU every such
//! step copies the batch there and back.

use std::array;
use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
use seagrass_math::GpuBackend;
#[cfg(feature = "simd")]
use seagrass_math::SimdBackend;
use seagrass_math::{
    Backend, Batch, BladeIndex, BladeSet, Coefficient, CpuBackend, Metric, Multivector, Product,
    Signature,
};

/// The algebra of 18 null dimensions: every basis vector squares to zero.
type Grassmann = Signature<0, 0, 18>;
/// A set of blades of the algebra.
type Blades = <Grassmann as Metric>::Bits;
/// A single value in `f64`.
type Value = Multivector<f64, Grassmann>;

/// The number of variables: one per pair of basis vectors.
const VARIABLES: usize = 9;
/// The number of subsets of the variables, each with its own mixed derivative.
const SUBSETS: usize = 1 << VARIABLES;
/// A point: the values of the nine variables.
type Point = [f64; VARIABLES];

/// The blade ∏ εi over the variables in `subset` (bit i for variable i + 1), which holds the
/// mixed derivative in those variables. εi is the bivector e(2i+1) e(2i+2), counting i from 0;
/// bivectors commute, so no sign appears.
fn blade(subset: usize) -> BladeIndex {
    let pairs = (0..VARIABLES).filter(|i| subset >> i & 1 == 1);
    BladeIndex::new(pairs.fold(0, |bits, i| bits | 0b11 << (2 * i)))
}

/// The number of variables the blades involve. A value that involves v variables has a
/// non-scalar part n with n^(v+1) = 0.
fn variables(blades: &Blades) -> usize {
    let used = blades.iter().fold(0, |bits, index| bits | index.bits());
    (used.count_ones() / 2) as usize
}

fn cast<T: Coefficient>(x: f64) -> T {
    T::from(x).expect("f32 and f64 hold every f64, rounded")
}

// ---------------------------------------------------------------------------------------------
// Functions of one variable, as Taylor series
// ---------------------------------------------------------------------------------------------

/// The Taylor coefficients g⁽ᵏ⁾(x) / k! of a function at a point, for k from 0 to 9.
type Series = [f64; VARIABLES + 1];

/// A function of one variable that can be applied to a value with infinitesimal parts.
#[derive(Debug, Clone, Copy)]
enum Function {
    Exp,
    Reciprocal,
    Sqrt,
    Ln,
    Sin,
    Cos,
}

impl Function {
    /// The function at a plain number.
    fn at(self, x: f64) -> f64 {
        match self {
            Self::Exp => x.exp(),
            Self::Reciprocal => 1.0 / x,
            Self::Sqrt => x.sqrt(),
            Self::Ln => x.ln(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
        }
    }

    /// The Taylor coefficients at `x`: each from the one before, by the rule of its function.
    fn series(self, x: f64) -> Series {
        let mut series = [self.at(x); VARIABLES + 1];
        let (sin, cos) = x.sin_cos();
        let mut factorial = 1.0;
        for k in 1..=VARIABLES {
            let order = k as f64;
            factorial *= order;
            let previous = series[k - 1];
            series[k] = match self {
                Self::Exp => previous / order,
                Self::Reciprocal => -previous / x,
                // The binomial series: (1/2 choose k) x^(1/2 - k).
                Self::Sqrt => previous * (1.5 - order) / (order * x),
                Self::Ln if k == 1 => 1.0 / x,
                Self::Ln => -previous * (order - 1.0) / (order * x),
                Self::Sin => [sin, cos, -sin, -cos][k % 4] / factorial,
                Self::Cos => [cos, -sin, -cos, sin][k % 4] / factorial,
            };
        }
        series
    }
}

// ---------------------------------------------------------------------------------------------
// Three kinds of number
// ---------------------------------------------------------------------------------------------

/// What a function needs from its numbers. The functions below are written once against this
/// trait and run on plain `f64` (for finite differences), on one multivector, and on a batch of
/// multivectors on a backend.
trait Number: Sized {
    fn add(&self, rhs: &Self) -> Self;

    fn mul(&self, rhs: &Self) -> Self;

    /// The number times a constant.
    fn scale(&self, factor: f64) -> Self;

    /// The number plus a constant.
    fn shift(&self, constant: f64) -> Self;

    /// A function of one variable applied to the number.
    fn apply(&self, function: Function) -> Self;
}

impl Number for f64 {
    fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }

    fn mul(&self, rhs: &Self) -> Self {
        self * rhs
    }

    fn scale(&self, factor: f64) -> Self {
        self * factor
    }

    fn shift(&self, constant: f64) -> Self {
        self + constant
    }

    fn apply(&self, function: Function) -> Self {
        function.at(*self)
    }
}

impl Number for Value {
    fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }

    fn mul(&self, rhs: &Self) -> Self {
        self * rhs
    }

    fn scale(&self, factor: f64) -> Self {
        self * factor
    }

    fn shift(&self, constant: f64) -> Self {
        self + constant
    }

    /// With x the scalar part and n the rest, the sum of `series[k] nᵏ` by Horner's rule. n is
    /// nilpotent, so the sum ends at the number of variables n involves and is exact.
    fn apply(&self, function: Function) -> Self {
        let series = function.series(self.scalar());
        let mut rest = self - self.scalar();
        rest.remove_zeros();
        let order = variables(rest.blades());
        let mut out = Self::from_scalar(Grassmann::default(), series[order]);
        for coefficient in series[..order].iter().rev() {
            out = &out * &rest + *coefficient;
        }
        out
    }
}

/// A batch of values on a backend. Products run on the backend; sums, which a backend does not
/// offer, run on the CPU.
struct Many<'backend, T: Coefficient, B: Backend<T>> {
    backend: &'backend B,
    values: Batch<T, Grassmann>,
}

impl<T: Coefficient, B: Backend<T>> Many<'_, T, B> {
    fn with(&self, values: Batch<T, Grassmann>) -> Self {
        Self {
            backend: self.backend,
            values,
        }
    }

    fn product(
        &self,
        lhs: &Batch<T, Grassmann>,
        rhs: &B::Buffer<Grassmann>,
    ) -> Batch<T, Grassmann> {
        let backend = self.backend;
        backend.download(&backend.product(Product::Geometric, &backend.upload(lhs), rhs))
    }
}

/// A batch that stores `blades`, from one plane of coefficients per blade.
fn batch<T: Coefficient>(blades: Blades, len: usize, planes: Vec<T>) -> Batch<T, Grassmann> {
    Batch::from_planes(Grassmann::default(), blades, len, planes)
        .expect("one plane per stored blade")
}

/// The elementwise sum of two batches, which stores the blades of either.
fn sum<T: Coefficient>(a: &Batch<T, Grassmann>, b: &Batch<T, Grassmann>) -> Batch<T, Grassmann> {
    let len = a.len();
    let blades = a.blades().union(b.blades());
    let mut planes = vec![T::zero(); blades.count_ones() as usize * len];
    for (index, out) in blades.iter().zip(planes.chunks_exact_mut(len)) {
        for plane in [a.plane(index), b.plane(index)].into_iter().flatten() {
            for (sum, coefficient) in out.iter_mut().zip(plane) {
                *sum += *coefficient;
            }
        }
    }
    batch(blades, len, planes)
}

impl<T: Coefficient, B: Backend<T>> Number for Many<'_, T, B> {
    fn add(&self, rhs: &Self) -> Self {
        self.with(sum(&self.values, &rhs.values))
    }

    fn mul(&self, rhs: &Self) -> Self {
        let rhs = self.backend.upload(&rhs.values);
        self.with(self.product(&self.values, &rhs))
    }

    fn scale(&self, factor: f64) -> Self {
        let mut values = self.values.clone();
        for coefficient in values.planes_mut() {
            *coefficient *= cast(factor);
        }
        self.with(values)
    }

    fn shift(&self, constant: f64) -> Self {
        let len = self.values.len();
        let constants = batch(Blades::scalar(), len, vec![cast(constant); len]);
        self.with(sum(&self.values, &constants))
    }

    /// As for one value, with every element's own series: each step of Horner's rule is one
    /// batched product by n and one coefficient per element added to the scalars.
    fn apply(&self, function: Function) -> Self {
        let values = &self.values;
        let len = values.len();
        let series: Vec<Series> = match values.plane(BladeIndex::SCALAR) {
            Some(scalars) => scalars
                .iter()
                .map(|x| x.to_f64().unwrap_or(f64::NAN))
                .collect(),
            None => vec![0.0; len],
        }
        .into_iter()
        .map(|x| function.series(x))
        .collect();
        let coefficients = |k: usize| {
            let plane = series.iter().map(|series| cast(series[k])).collect();
            batch(Blades::scalar(), len, plane)
        };

        // The scalars are the first plane; the rest is n.
        let stored = values.blades().difference(&Blades::scalar());
        let skipped = values.planes().len() - stored.count_ones() as usize * len;
        let order = variables(&stored);
        let rest = batch(stored, len, values.planes()[skipped..].to_vec());
        let rest = self.backend.upload(&rest);
        let mut out = coefficients(order);
        for k in (0..order).rev() {
            out = sum(&self.product(&out, &rest), &coefficients(k));
        }
        self.with(out)
    }
}

/// The variables xi + εi at one point.
fn seed(point: &Point) -> [Value; VARIABLES] {
    array::from_fn(|i| {
        Value::from_blades(
            Grassmann::default(),
            [(BladeIndex::SCALAR, point[i]), (blade(1 << i), 1.0)],
        )
        .expect("the scalar and every εi are in the algebra")
    })
}

/// The variables xi + εi at many points, as batches of two blades each.
fn seed_many<'backend, T: Coefficient, B: Backend<T>>(
    backend: &'backend B,
    points: &[Point],
) -> [Many<'backend, T, B>; VARIABLES] {
    array::from_fn(|i| {
        let blades = Blades::scalar().union(&Blades::from_index(blade(1 << i)));
        let mut planes: Vec<T> = points.iter().map(|point| cast(point[i])).collect();
        planes.resize(2 * points.len(), T::one());
        Many {
            backend,
            values: batch(blades, points.len(), planes),
        }
    })
}

// ---------------------------------------------------------------------------------------------
// The two functions, each written once
// ---------------------------------------------------------------------------------------------

/// The spring constant of the trap.
const STIFFNESS: f64 = 0.8;
/// The height of the repulsion between two particles at the same place.
const REPULSION: f64 = 2.0;
/// The pairs of particles.
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// The energy of three particles in 3D (x1 to x3 the first, x4 to x6 the second, x7 to x9 the
/// third): each sits in a harmonic trap, and each pair repels with a Gaussian of its distance,
/// `STIFFNESS / 2 · Σ xi² + REPULSION · Σ exp(-r²/2)`. No term involves all three particles.
fn potential<N: Number>(x: &[N; VARIABLES]) -> N {
    let mut squares = x[0].mul(&x[0]);
    for xi in &x[1..] {
        squares = squares.add(&xi.mul(xi));
    }
    let mut energy = squares.scale(0.5 * STIFFNESS);
    for (p, q) in PAIRS {
        let apart: [N; 3] =
            array::from_fn(|axis| x[3 * p + axis].add(&x[3 * q + axis].scale(-1.0)));
        let mut distance_squared = apart[0].mul(&apart[0]);
        for d in &apart[1..] {
            distance_squared = distance_squared.add(&d.mul(d));
        }
        let repulsion = distance_squared.scale(-0.5).apply(Function::Exp);
        energy = energy.add(&repulsion.scale(REPULSION));
    }
    energy
}

/// The weights of the neuron's nine inputs.
const WEIGHTS: Point = [0.9, -1.2, 0.7, 1.1, -0.8, 1.3, -0.6, 1.0, -1.4];
/// The neuron's bias.
const BIAS: f64 = 0.2;

/// The weighted sum of the inputs plus the bias.
fn activation<N: Number>(x: &[N; VARIABLES]) -> N {
    let mut total = x[0].scale(WEIGHTS[0]);
    for (xi, weight) in x.iter().zip(WEIGHTS).skip(1) {
        total = total.add(&xi.scale(weight));
    }
    total.shift(BIAS)
}

/// One logistic neuron: `1 / (1 + exp(-(w · x + b)))`. It couples every input with every other.
fn neuron<N: Number>(x: &[N; VARIABLES]) -> N {
    activation(x)
        .scale(-1.0)
        .apply(Function::Exp)
        .shift(1.0)
        .apply(Function::Reciprocal)
}

// ---------------------------------------------------------------------------------------------
// Exact references, derived by hand
// ---------------------------------------------------------------------------------------------

/// The mixed derivative of [`potential`] in the variables of `subset`.
///
/// A pair's term is a product over the axes of h(d) = exp(-d²/2), with d the difference of the
/// pair's coordinates on that axis. Differentiating by the first coordinate gives h' = -d h, by
/// the second -h' = d h, and by both -h'' = (1 - d²) h.
fn potential_exact(point: &Point, subset: usize) -> f64 {
    let has = |i: usize| subset >> i & 1 == 1;
    let trap = match subset.count_ones() {
        0 => 0.5 * STIFFNESS * point.iter().map(|x| x * x).sum::<f64>(),
        1 => STIFFNESS * point[subset.trailing_zeros() as usize],
        _ => 0.0,
    };
    let mut value = trap;
    for (p, q) in PAIRS {
        let other = 3 - p - q;
        if (0..3).any(|axis| has(3 * other + axis)) {
            continue;
        }
        let mut term = REPULSION;
        for axis in 0..3 {
            let d = point[3 * p + axis] - point[3 * q + axis];
            let h = (-0.5 * d * d).exp();
            term *= match (has(3 * p + axis), has(3 * q + axis)) {
                (false, false) => h,
                (true, false) => -d * h,
                (false, true) => d * h,
                (true, true) => (1.0 - d * d) * h,
            };
        }
        value += term;
    }
    value
}

/// The polynomial at `x`. Its terms nearly cancel, so the sum is carried in two `f64`, a value
/// and the rounding error left over from it, which keeps the digits that one `f64` would lose.
fn evaluate(polynomial: &[f64], x: f64) -> f64 {
    let (mut high, mut low) = (0.0_f64, 0.0_f64);
    for coefficient in polynomial.iter().rev() {
        let product = high * x;
        let product_error = high.mul_add(x, -product) + low * x;
        let total = product + coefficient;
        let shifted = total - product;
        let total_error = (product - (total - shifted)) + (coefficient - shifted);
        high = total + (product_error + total_error);
        low = (product_error + total_error) - (high - total);
    }
    high + low
}

/// The derivatives of order 0 to 9 of a function g that satisfies g' = `factor`(g), a
/// polynomial in g: the derivative of order m is a polynomial P(g) with P₀ = g and
/// Pₘ₊₁ = Pₘ' · `factor`. Polynomials are lists of integer coefficients, lowest power first.
fn derivatives(factor: &[f64], g: f64) -> Series {
    let mut polynomial = vec![0.0, 1.0];
    array::from_fn(|_| {
        let value = evaluate(&polynomial, g);
        let mut next = vec![0.0; polynomial.len() + factor.len() - 2];
        for (k, coefficient) in polynomial.iter().enumerate().skip(1) {
            for (j, f) in factor.iter().enumerate() {
                next[k - 1 + j] += k as f64 * coefficient * f;
            }
        }
        polynomial = next;
        value
    })
}

/// The mixed derivative in the variables of `subset` of g(w · x + b), from the derivatives of g
/// at that argument: the derivative of order |subset| times the weights of the subset.
fn ridge_exact(orders: &Series, subset: usize) -> f64 {
    let weights: f64 = (0..VARIABLES)
        .filter(|i| subset >> i & 1 == 1)
        .map(|i| WEIGHTS[i])
        .product();
    weights * orders[subset.count_ones() as usize]
}

/// The derivatives of every order of the logistic function s at `u`, from s' = s - s².
fn logistic_orders(u: f64) -> Series {
    derivatives(&[0.0, 1.0, -1.0], 1.0 / (1.0 + (-u).exp()))
}

/// The mixed derivative of [`neuron`] in the variables of `subset`.
fn neuron_exact(point: &Point, subset: usize) -> f64 {
    ridge_exact(&logistic_orders(activation(point)), subset)
}

/// Asserts that all 512 coefficients equal their exact values, and returns the largest error by
/// order of derivative. An error is measured relative to 1 + |exact value|: relative for large
/// derivatives, absolute for small ones, whose digits cancel in any method.
///
/// Nothing is truncated, but the terms of a series partly cancel, more so for higher orders, so
/// the rounding error allowed is `tolerance` for the value and 4 times more with each order.
fn check(
    name: &str,
    coefficient: impl Fn(BladeIndex) -> f64,
    exact: impl Fn(usize) -> f64,
    tolerance: f64,
) -> [f64; VARIABLES + 1] {
    let mut worst = [0.0_f64; VARIABLES + 1];
    for subset in 0..SUBSETS {
        let got = coefficient(blade(subset));
        let want = exact(subset);
        let error = (got - want).abs() / (1.0 + want.abs());
        let order = subset.count_ones() as usize;
        assert!(
            error <= tolerance * 4.0_f64.powi(order as i32),
            "{name}: the derivative on {} is {got}, not {want}",
            blade(subset)
        );
        worst[order] = worst[order].max(error);
    }
    worst
}

/// The largest of the errors, as text.
fn largest(errors: &[f64]) -> String {
    small(errors.iter().fold(0.0, |m, e| m.max(*e)))
}

/// An error to one digit.
fn small(error: f64) -> String {
    if error == 0.0 {
        "0".to_owned()
    } else {
        format!("{error:.0e}")
    }
}

// ---------------------------------------------------------------------------------------------
// Finite differences in plain f64
// ---------------------------------------------------------------------------------------------

/// The mixed derivative in the variables of `subset` by central differences of step `h`: every
/// variable of the subset moves to xi + h and xi - h, which is 2ᵐ evaluations for m variables.
fn central_difference(f: impl Fn(&Point) -> f64, point: &Point, subset: usize, h: f64) -> f64 {
    let mut members = [0; VARIABLES];
    let mut order = 0;
    for i in (0..VARIABLES).filter(|i| subset >> i & 1 == 1) {
        members[order] = i;
        order += 1;
    }
    let mut total = 0.0;
    for corner in 0..1_usize << order {
        let mut moved = *point;
        for (j, i) in members[..order].iter().enumerate() {
            moved[*i] += if corner >> j & 1 == 1 { h } else { -h };
        }
        // Each variable moved down contributes a factor -1.
        let downs = order - corner.count_ones() as usize;
        total += if downs.is_multiple_of(2) {
            f(&moved)
        } else {
            -f(&moved)
        };
    }
    total / (2.0 * h).powi(order as i32)
}

/// All 512 mixed derivatives by central differences of step `h`, indexed by subset, from
/// 3⁹ = 19,683 evaluations: the function on the grid where every variable is xi, xi + h or
/// xi - h, each value used by every difference that needs it. The differences are then taken one
/// variable at a time, in place.
fn all_central_differences(f: impl Fn(&Point) -> f64, point: &Point, h: f64) -> Vec<f64> {
    const GRID: usize = 3_usize.pow(VARIABLES as u32);
    let offsets = [0.0, h, -h];
    let mut grid: Vec<f64> = (0..GRID)
        .map(|cell| {
            let mut digits = cell;
            let mut moved = *point;
            for xi in &mut moved {
                *xi += offsets[digits % 3];
                digits /= 3;
            }
            f(&moved)
        })
        .collect();
    // Along variable i, replace (f at xi, at xi + h, at xi - h) by (f, its difference, unused).
    let mut stride = 1;
    for _ in 0..VARIABLES {
        for start in (0..GRID).step_by(3 * stride) {
            for cell in start..start + stride {
                grid[cell + stride] = (grid[cell + stride] - grid[cell + 2 * stride]) / (2.0 * h);
            }
        }
        stride *= 3;
    }
    // The derivative of a subset is at the cell with digit 1 for its variables and 0 elsewhere.
    (0..SUBSETS)
        .map(|subset| {
            let cell = (0..VARIABLES)
                .rev()
                .fold(0, |cell, i| 3 * cell + (subset >> i & 1));
            grid[cell]
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

/// The result of the fastest of `runs` runs, and its time.
fn fastest<R>(runs: usize, mut run: impl FnMut() -> R) -> (R, Duration) {
    let mut best = None;
    for _ in 0..runs {
        let start = Instant::now();
        let result = black_box(run());
        let elapsed = start.elapsed();
        if best.as_ref().is_none_or(|(_, time)| elapsed < *time) {
            best = Some((result, elapsed));
        }
    }
    best.expect("at least one run")
}

/// The time of one call, from the fastest of `runs` runs of `calls` calls each.
fn time_per_call<R>(runs: usize, calls: u32, mut call: impl FnMut() -> R) -> Duration {
    let (_, time) = fastest(runs, || {
        for _ in 0..calls {
            black_box(call());
        }
    });
    time / calls
}

/// A duration in the largest unit that keeps it above 1.
fn readable(time: Duration) -> String {
    match time.as_secs_f64() {
        s if s < 1e-6 => format!("{:.0} ns", 1e9 * s),
        s if s < 1e-4 => format!("{:.1} µs", 1e6 * s),
        s if s < 1e-3 => format!("{:.0} µs", 1e6 * s),
        s if s < 1.0 => format!("{:.1} ms", 1e3 * s),
        s => format!("{s:.2} s"),
    }
}

/// The name of the mixed derivative of `function` in the variables of `subset`.
fn label(function: &str, subset: usize) -> String {
    const POWERS: [&str; VARIABLES + 1] = ["", "", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
    let order = subset.count_ones() as usize;
    let power = POWERS[order];
    let below: String = if order > 3 && subset == (1 << order) - 1 {
        format!("∂x1...∂x{order}")
    } else {
        (0..VARIABLES)
            .filter(|i| subset >> i & 1 == 1)
            .map(|i| format!("∂x{}", i + 1))
            .collect()
    };
    format!("∂{power}{function}/{below}")
}

/// The number of coefficients that are stored and not zero.
fn non_zero(value: &Value) -> usize {
    value.coefficients().iter().filter(|c| **c != 0.0).count()
}

/// The point the single values are evaluated at.
const POINT: Point = [0.4, -0.3, 0.2, -0.5, 0.6, 0.1, 0.3, 0.5, -0.7];
/// The rounding error allowed in a value in `f64`; see [`check`].
const TOLERANCE: f64 = 4e-15;
/// The same in `f32`.
#[cfg(feature = "gpu")]
const TOLERANCE_F32: f64 = 1e-6;

/// Prints a value's scalar, gradient and the chosen mixed derivatives.
fn table(function: &str, value: &Value, shown: &[(usize, &str)]) {
    println!("  {function:<22}{:>12.8}", value.scalar());
    let gradient: Vec<String> = (0..VARIABLES)
        .map(|i| format!("{:.5}", value.get(blade(1 << i))))
        .collect();
    println!("  gradient              [{}]", gradient.join(", "));
    for (subset, note) in shown {
        let name = label(function, *subset);
        println!("  {name:<22}{:>12.8}  {note}", value.get(blade(*subset)));
    }
}

/// Evaluates both functions once at [`POINT`], checks all 512 coefficients of each, and prints
/// them. Returns the neuron's value and the time one evaluation of it took.
fn single_values() -> (Value, Duration) {
    let x = seed(&POINT);

    let (energy, time) = fastest(20, || potential(&x));
    let errors = check(
        "the potential",
        |index| energy.get(index),
        |subset| potential_exact(&POINT, subset),
        TOLERANCE,
    );
    println!(
        "\nThree particles in a trap that repel in pairs, V(x1, ..., x9): one evaluation, {}",
        readable(time)
    );
    table(
        "V",
        &energy,
        &[
            (0b000_001_001, "particles 1 and 2"),
            (
                0b001_001_001,
                "not stored: no term involves all three particles",
            ),
            (0b000_111_111, "every coordinate of particles 1 and 2"),
        ],
    );
    println!(
        "  stores {} of {SUBSETS} blades, {} of them non-zero; all {SUBSETS} derivatives match \
         the closed form, largest error {}",
        energy.blades().count_ones(),
        non_zero(&energy),
        largest(&errors)
    );
    assert_eq!(
        energy.blades().count_ones(),
        169,
        "three pairs of 64 blades that share 8 per particle and the scalar"
    );

    let (output, time) = fastest(20, || neuron(&x));
    let errors = check(
        "the neuron",
        |index| output.get(index),
        |subset| neuron_exact(&POINT, subset),
        TOLERANCE,
    );
    println!(
        "\nOne logistic neuron with nine inputs, y = 1 / (1 + exp(-(w · x + b))): one evaluation, {}",
        readable(time)
    );
    table(
        "y",
        &output,
        &[
            (0b000_000_011, ""),
            (0b000_011_111, ""),
            (SUBSETS - 1, "all nine inputs"),
        ],
    );
    println!(
        "  stores {} of {SUBSETS} blades, {} of them non-zero; all {SUBSETS} derivatives match \
         the closed form, largest error {}",
        output.blades().count_ones(),
        non_zero(&output),
        largest(&errors)
    );
    (output, time)
}

/// Checks the functions of one variable that the two examples do not use, and the library's own
/// exponential, on g(w · x + b) for several g with known derivatives of every order.
fn functions_of_one_variable() {
    let x = seed(&POINT);
    let u = activation(&x);
    let u0 = activation(&POINT);
    let report = |name: &str, value: &Value, orders: &Series| {
        let errors = check(
            name,
            |index| value.get(index),
            |subset| ridge_exact(orders, subset),
            TOLERANCE,
        );
        println!("  {name:<28} largest error {}", largest(&errors));
    };
    println!(
        "\nThe other functions of one variable, all {SUBSETS} derivatives of each, u = w · x + b:"
    );

    // tan' = 1 + tan².
    let tangent = u
        .apply(Function::Sin)
        .mul(&u.apply(Function::Cos).apply(Function::Reciprocal));
    report(
        "sin(u) / cos(u) = tan(u)",
        &tangent,
        &derivatives(&[1.0, 0.0, 1.0], u0.tan()),
    );

    // The derivative of ln(1 + exp(u)) is the logistic function.
    let softplus = u.apply(Function::Exp).shift(1.0).apply(Function::Ln);
    let logistic = logistic_orders(u0);
    let mut orders = [u0.exp().ln_1p(); VARIABLES + 1];
    orders[1..].copy_from_slice(&logistic[..VARIABLES]);
    report("ln(1 + exp(u))", &softplus, &orders);

    // Every derivative of exp(u / 2) is a power of 1/2 times itself.
    let half = (0.5 * u0).exp();
    let orders: Series = array::from_fn(|m| half * 0.5_f64.powi(m as i32));
    let root = u.apply(Function::Exp).apply(Function::Sqrt);
    report("sqrt(exp(u)) = exp(u / 2)", &root, &orders);

    // The library's exponential: a 14-term series after halving the argument, then squarings.
    let halved = u.scale(0.5);
    let (library, library_time) = fastest(20, || halved.exp());
    let (_, series_time) = fastest(20, || halved.apply(Function::Exp));
    report("the library's (u / 2).exp()", &library, &orders);
    println!(
        "  The library's exp() is exact to rounding here too, but takes {} where the nine-term \
         series takes {}:\n  it cannot know that the argument is nilpotent beyond its scalar \
         part, so it runs its general series of\n  14 terms with squarings. The functions above \
         use the nine-term series.",
        readable(library_time),
        readable(series_time)
    );
}

/// Compares finite differences with the one evaluation, by order of derivative, on the neuron.
fn against_finite_differences(output: &Value, pass: Duration) {
    println!(
        "\nThe neuron's mixed derivative in x1 to xm by central differences in plain f64, against \
         the one evaluation above.\nThe step is the best of 2⁻¹ to 2⁻²⁶, chosen knowing the exact \
         answer, which real code cannot do.\n"
    );
    println!(" order  evaluations  best step  finite differences     time   one evaluation");
    let steps = || (1..=26).map(|k| 0.5_f64.powi(k));
    let mut longest = Duration::ZERO;
    for order in 1..=VARIABLES {
        let subset = (1 << order) - 1;
        let exact = neuron_exact(&POINT, subset);
        let relative = |value: f64| ((value - exact) / exact).abs();
        let (step, error) = steps()
            .map(|h| {
                let difference = central_difference(neuron::<f64>, &POINT, subset, h);
                (h, relative(difference))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("26 steps were tried");
        let time = time_per_call(20, 200, || {
            central_difference(neuron::<f64>, black_box(&POINT), subset, step)
        });
        longest = longest.max(time);
        let exact_error = relative(output.get(blade(subset)));
        println!(
            "{order:>6}  {:>11}  {step:>9.1e}  error {error:>12.1e}  {:>7}   error {}",
            1 << order,
            readable(time),
            small(exact_error)
        );
        assert!(
            exact_error < 1e-10 && (order < 3 || exact_error < 1e-3 * error),
            "the one evaluation should beat finite differences at order {order}"
        );
    }

    // All 512 from one grid of evaluations, at the step with the smallest largest error.
    let worst = |all: &[f64]| {
        (0..SUBSETS)
            .map(|subset| {
                let exact = neuron_exact(&POINT, subset);
                (all[subset] - exact).abs() / (1.0 + exact.abs())
            })
            .fold(0.0, f64::max)
    };
    let (step, error) = steps()
        .map(|h| (h, worst(&all_central_differences(neuron::<f64>, &POINT, h))))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("26 steps were tried");
    let (_, time) = fastest(10, || all_central_differences(neuron::<f64>, &POINT, step));
    println!(
        "   all  {:>11}  {step:>9.1e}  error {error:>12.1e}  {:>7}   {} for all {SUBSETS}",
        3_usize.pow(VARIABLES as u32),
        readable(time),
        readable(pass)
    );
    let ratio = |a: Duration, b: Duration| a.as_secs_f64() / b.as_secs_f64();
    if longest < pass {
        println!(
            "\nOne derivative: finite differences are faster at every order, {:.0} times at order \
             9, but keep fewer digits with each order.",
            ratio(pass, longest)
        );
    } else {
        println!(
            "\nOne derivative: finite differences take longer than the one evaluation at order 9."
        );
    }
    println!(
        "All {SUBSETS}: finite differences take {:.1} times as long as the one evaluation, and \
         the worst of them is wrong by {error:.0e}.",
        ratio(time, pass)
    );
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

    /// A coordinate from -1 to 1 that `f32` holds exactly.
    fn coordinate(&mut self) -> f64 {
        (self.next() >> 43) as f64 / f64::from(1 << 20) - 1.0
    }
}

struct Options {
    points: usize,
    seed: u64,
    backend: String,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            points: 2048,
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
                "--points" => options.points = number() as usize,
                "--seed" => options.seed = number(),
                "--backend" => options.backend = text,
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

/// Evaluates one function at every point as one batch, checks every coefficient of every point,
/// and prints the time next to a loop over single values and finite differences. `function` is
/// the same function on a batch, on one value, and on plain numbers.
fn batch_row<T: Coefficient>(
    name: &str,
    points: &[Point],
    tolerance: f64,
    exact: impl Fn(&Point, usize) -> f64,
    function: (
        impl Fn() -> Batch<T, Grassmann>,
        impl Fn(&[Value; VARIABLES]) -> Value,
        impl Fn(&Point) -> f64 + Copy,
    ),
) -> [f64; VARIABLES + 1] {
    let (evaluate, single, plain) = function;
    let (result, time) = fastest(3, evaluate);

    let mut worst = [0.0_f64; VARIABLES + 1];
    for (i, point) in points.iter().enumerate() {
        let value = result.get(i);
        let errors = check(
            name,
            |index| value.get(index).to_f64().unwrap_or(f64::NAN),
            |subset| exact(point, subset),
            tolerance,
        );
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
    }

    // The same points one value at a time, and by finite differences, on a sample of them.
    let sample = &points[..points.len().min(32)];
    let (_, one_by_one) = fastest(3, || {
        for point in sample {
            black_box(single(&seed(point)));
        }
    });
    let (_, differences) = fastest(3, || {
        for point in sample {
            black_box(all_central_differences(plain, point, 0.5_f64.powi(5)));
        }
    });
    let per_point = |time: Duration, count: usize| readable(time / count as u32);
    println!(
        "  {name}  {:>4} blades  {:>9}  {:>9}  {:>12}  {:>18}",
        result.blades().count_ones(),
        readable(time),
        per_point(time, points.len()),
        per_point(one_by_one, sample.len()),
        per_point(differences, sample.len()),
    );
    worst
}

fn run<T: Coefficient, B: Backend<T>>(backend: &B, name: &str, options: &Options, tolerance: f64) {
    let mut random = Random(options.seed);
    let points: Vec<Point> = (0..options.points)
        .map(|_| array::from_fn(|_| random.coordinate()))
        .collect();
    let x = seed_many(backend, &points);
    println!(
        "\n{} points at once on {name}, {} bits per coefficient. The time of the batch, then per \
         point: in the batch,\none value at a time, and all {SUBSETS} derivatives by finite \
         differences in plain f64.\n",
        points.len(),
        8 * size_of::<T>()
    );
    if options.backend == "gpu" && points.len() < 20_000 {
        println!("(The GPU backend keeps batches below 20,000 points on the CPU.)\n");
    }
    println!(
        "     {:>11}  {:>9}  {:>9}  {:>12}  {:>18}",
        "stored", "batch", "a point", "single value", "finite differences"
    );
    let energy = batch_row(
        "V",
        &points,
        tolerance,
        potential_exact,
        (|| potential(&x).values, potential, potential),
    );
    let output = batch_row(
        "y",
        &points,
        tolerance,
        neuron_exact,
        (|| neuron(&x).values, neuron, neuron),
    );
    backend.finish();

    println!(
        "\nEvery derivative of every point matches its closed form. Largest error by order, in \
         units of 1 + |exact value|, orders 0 to 9:"
    );
    for (function, errors) in [("V", energy), ("y", output)] {
        let errors: Vec<String> = errors.iter().map(|e| small(*e)).collect();
        println!("  {function}   {}", errors.join("  "));
    }
}

fn main() {
    let options = Options::parse();
    println!(
        "Signature (0, 0, 18): 18 null dimensions, 262144 basis blades, 9 infinitesimals εi = e(2i-1) e(2i)"
    );
    let (output, pass) = single_values();
    functions_of_one_variable();
    against_finite_differences(&output, pass);
    match options.backend.as_str() {
        "cpu" => run::<f64, _>(&CpuBackend::parallel(), "CpuBackend", &options, TOLERANCE),
        #[cfg(feature = "simd")]
        "simd" => {
            let backend = SimdBackend::parallel();
            let name = format!("SimdBackend ({})", backend.instruction_set());
            run::<f64, _>(&backend, &name, &options, TOLERANCE);
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let backend = GpuBackend::try_new().expect("a GPU that wgpu can use");
            let name = format!("GpuBackend ({})", backend.adapter_info().name);
            run::<f32, _>(&backend, &name, &options, TOLERANCE_F32);
        }
        other => panic!("backend {other} is unknown, or its feature is not enabled"),
    }
}
