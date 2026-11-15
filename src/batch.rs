//! Many multivectors that share one set of stored blades, kept as one array per blade.

use std::ops::Range;

#[cfg(feature = "nalgebra")]
use nalgebra::{Matrix4, Vector3};

#[cfg(feature = "nalgebra")]
use crate::blade::WordSet;
use crate::blade::{BladeIndex, BladeSet, Grades};
use crate::coefficient::Coefficient;
use crate::error::BladeError;
use crate::metric::Metric;
#[cfg(feature = "nalgebra")]
use crate::metric::Pga3;
use crate::multivector::Multivector;
use crate::plan::{
    Op, PlanEntry, PlanTerm, ProductPlan, Sandwich, SandwichPlan, Slot, ValueMatrix,
    with_product_plan, with_sandwich_plan,
};
#[cfg(feature = "nalgebra")]
use crate::typed::Motor;

/// The bilinear products a batch can compute elementwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Product {
    /// The geometric product, `a * b`.
    Geometric,
    /// The outer product, `a ^ b`.
    Outer,
    /// The inner product, `a | b`.
    Inner,
    /// The left contraction, `a << b`.
    LeftContraction,
    /// The right contraction, `a >> b`.
    RightContraction,
}

impl Product {
    pub(crate) fn op(self) -> Op {
        match self {
            Self::Geometric => Op::Geometric,
            Self::Outer => Op::Outer,
            Self::Inner => Op::Inner,
            Self::LeftContraction => Op::LeftContraction,
            Self::RightContraction => Op::RightContraction,
        }
    }
}

/// Elements processed together, so that a block of every plane stays in the CPU cache.
const BLOCK: usize = 256;

/// The inputs of a block kernel: the left and right operands' planes, and their length.
pub(crate) type Inputs<'planes, T> = (&'planes [T], &'planes [T], usize);

/// Many multivectors of one algebra that store the same blades, kept as one array per blade
/// ("structure of arrays"): the coefficient of blade slot k of element i is
/// `planes()[k * len() + i]`.
///
/// Elementwise products run one cached plan over whole arrays, so they compute exactly what the
/// single-value products compute, in the same order, with no per-element plan lookup. A batch has
/// one fixed structure: values that store fewer blades are padded with zeros, and products keep
/// every blade their plan can produce, including the blades a single-value sandwich would drop as
/// zero.
///
/// # Examples
///
/// ```
/// use nalgebra::Vector3;
/// use seagrass_math::{Batch, Motor, Multivector, Pga3};
///
/// let motor = Motor::<f64, Pga3>::new_translation_motor(0.0, 0.0, 1.0);
/// let points = [
///     Multivector::<f64, Pga3>::new_point(1.0, 0.0, 0.0),
///     Multivector::<f64, Pga3>::new_point(0.0, 2.0, 0.0),
/// ];
/// let motors = Batch::from_values(Pga3::default(), &[motor.clone(), motor]);
/// let points = Batch::from_values(Pga3::default(), &points);
/// let moved = motors.sandwich(&points);
/// assert_eq!(moved.get(1).point_to_euclidean(), Vector3::new(0.0, 2.0, 1.0));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Batch<T, M: Metric> {
    metric: M,
    blades: M::Bits,
    len: usize,
    planes: Vec<T>,
}

impl<T: Coefficient, M: Metric> Batch<T, M> {
    /// A batch of `len` zeros that store `blades`.
    #[must_use]
    pub fn zeros(metric: M, blades: M::Bits, len: usize) -> Self {
        let planes = vec![T::zero(); blades.count_ones() as usize * len];
        Self {
            metric,
            blades,
            len,
            planes,
        }
    }

    /// The values in order, storing the union of their blades; a value that does not store a
    /// blade of the union gets a zero there.
    ///
    /// # Panics
    ///
    /// Panics if a value's runtime metric differs from `metric`.
    #[must_use]
    pub fn from_values<V: AsRef<Multivector<T, M>>>(metric: M, values: &[V]) -> Self {
        let blades = values.iter().fold(M::Bits::default(), |union, v| {
            union.union(v.as_ref().blades())
        });
        let mut batch = Self::zeros(metric, blades, values.len());
        for (i, value) in values.iter().enumerate() {
            batch
                .set(i, value.as_ref())
                .expect("every value's blades are in the union");
        }
        batch
    }

    /// The batch with the given blades and planes, `planes[k * len + i]` holding blade slot k of
    /// element i.
    ///
    /// # Errors
    ///
    /// [`BladeError::CoefficientCount`] if `planes` does not hold one coefficient per blade and
    /// element.
    pub fn from_planes(
        metric: M,
        blades: M::Bits,
        len: usize,
        planes: Vec<T>,
    ) -> Result<Self, BladeError> {
        let expected = blades.count_ones() as usize * len;
        if planes.len() != expected {
            return Err(BladeError::CoefficientCount {
                expected,
                found: planes.len(),
            });
        }
        Ok(Self {
            metric,
            blades,
            len,
            planes,
        })
    }

    /// The metric.
    #[must_use]
    pub fn metric(&self) -> M {
        self.metric
    }

    /// The blades every element stores.
    #[must_use]
    pub fn blades(&self) -> &M::Bits {
        &self.blades
    }

    /// The number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the batch has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// All coefficients, plane by plane.
    #[must_use]
    pub fn planes(&self) -> &[T] {
        &self.planes
    }

    /// All coefficients, plane by plane, mutably.
    pub fn planes_mut(&mut self) -> &mut [T] {
        &mut self.planes
    }

    /// The coefficients of blade `index` for every element, or `None` if the batch does not store
    /// that blade.
    #[must_use]
    pub fn plane(&self, index: BladeIndex) -> Option<&[T]> {
        self.blades.has(index).then(|| {
            let slot = self.blades.count_below(index) as usize;
            &self.planes[slot * self.len..(slot + 1) * self.len]
        })
    }

    /// Element `i` as a multivector that stores every blade of the batch.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out of bounds.
    #[must_use]
    pub fn get(&self, i: usize) -> Multivector<T, M> {
        assert!(
            i < self.len,
            "index {i} out of bounds for a batch of {}",
            self.len
        );
        let coefficients = (0..self.blades.count_ones() as usize)
            .map(|k| self.planes[k * self.len + i])
            .collect();
        Multivector::from_raw(self.metric, self.blades.clone(), coefficients)
    }

    /// Replaces element `i` with `value`, writing zeros to the blades it does not store.
    ///
    /// # Errors
    ///
    /// [`BladeError::NotStored`] if `value` stores a blade the batch does not.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out of bounds or the metrics differ.
    pub fn set(&mut self, i: usize, value: &Multivector<T, M>) -> Result<(), BladeError> {
        assert!(
            i < self.len,
            "index {i} out of bounds for a batch of {}",
            self.len
        );
        assert_eq!(
            self.metric,
            value.metric(),
            "the value has a different metric"
        );
        if let Some(index) = value.blades().difference(&self.blades).iter().next() {
            return Err(BladeError::NotStored { index });
        }
        for (slot, index) in self.blades.iter().enumerate() {
            self.planes[slot * self.len + i] = value.get(index);
        }
        Ok(())
    }

    /// Every element as a multivector.
    #[must_use]
    pub fn to_values(&self) -> Vec<Multivector<T, M>> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    /// The elementwise product `op(self[i], rhs[i])`.
    ///
    /// # Panics
    ///
    /// Panics if the batches differ in length or runtime metric.
    #[must_use]
    pub fn product(&self, op: Product, rhs: &Self) -> Self {
        self.product_with(op, Grades::ALL, rhs, /* parallel= */ false)
    }

    /// The elementwise product `op(self[i], rhs[i])`, keeping only the blades whose grade is in
    /// `grades`. The plan leaves out the others, so they are neither computed nor stored.
    ///
    /// # Panics
    ///
    /// Panics if the batches differ in length or runtime metric.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Batch, Euclid3, Grades, Multivector, Product};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("e1 + e2").unwrap();
    /// let b = Multivector::<f64, Euclid3>::from_str("e1 + 2e3").unwrap();
    /// let (x, y) = (Batch::from_values(Euclid3::default(), &[&a]), Batch::from_values(Euclid3::default(), &[&b]));
    /// // The bivector part of the geometric product of two vectors is their outer product.
    /// let bivectors = x.product_kept(Product::Geometric, &y, Grades::only(2));
    /// assert_eq!(bivectors.get(0), &a ^ &b);
    /// ```
    #[must_use]
    pub fn product_kept(&self, op: Product, rhs: &Self, grades: Grades) -> Self {
        self.product_with(op, grades, rhs, /* parallel= */ false)
    }

    /// The elementwise geometric product.
    ///
    /// # Panics
    ///
    /// Panics if the batches differ in length or runtime metric.
    #[must_use]
    pub fn geometric_product(&self, rhs: &Self) -> Self {
        self.product(Product::Geometric, rhs)
    }

    /// The elementwise sandwich `self[i] * x[i] * reverse(self[i])`.
    ///
    /// # Panics
    ///
    /// Panics if the batches differ in length or runtime metric.
    #[must_use]
    pub fn sandwich(&self, x: &Self) -> Self {
        self.sandwich_with(Grades::ALL, x, /* parallel= */ false)
    }

    /// The elementwise sandwich `self[i] * x[i] * reverse(self[i])`, keeping only the blades
    /// whose grade is in `grades`, such as grade 1 for rotors applied to vectors, whose plans
    /// otherwise carry the terms of grades that cancel.
    ///
    /// # Panics
    ///
    /// Panics if the batches differ in length or runtime metric.
    #[must_use]
    pub fn sandwich_kept(&self, x: &Self, grades: Grades) -> Self {
        self.sandwich_with(grades, x, /* parallel= */ false)
    }

    /// `op(value, rhs[i])`: the plan summed with `value` into a matrix that every element of
    /// `rhs` multiplies.
    ///
    /// # Panics
    ///
    /// Panics if `value` has a different runtime metric.
    pub(crate) fn product_by_value(
        op: Product,
        kept: Grades,
        value: &Multivector<T, M>,
        rhs: &Self,
        parallel: bool,
    ) -> Self {
        rhs.assert_value_metric(value);
        let (metric, blades) = (&rhs.metric, &rhs.blades);
        with_product_plan(op.op(), kept, metric, value.blades(), blades, |plan| {
            rhs.times_matrix(&ValueMatrix::of_lhs(plan, value.coefficients()), parallel)
        })
    }

    /// `op(lhs[i], value)`, as [`product_by_value`](Self::product_by_value) does it.
    ///
    /// # Panics
    ///
    /// Panics if `value` has a different runtime metric.
    pub(crate) fn product_by_value_rhs(
        op: Product,
        kept: Grades,
        lhs: &Self,
        value: &Multivector<T, M>,
        parallel: bool,
    ) -> Self {
        lhs.assert_value_metric(value);
        let (metric, blades) = (&lhs.metric, &lhs.blades);
        with_product_plan(op.op(), kept, metric, blades, value.blades(), |plan| {
            lhs.times_matrix(&ValueMatrix::of_rhs(plan, value.coefficients()), parallel)
        })
    }

    /// `versor * x[i] * reverse(versor)`: the sandwich plan summed with the versor into a matrix
    /// that every element of `x` multiplies.
    ///
    /// # Panics
    ///
    /// Panics if `versor` has a different runtime metric.
    pub(crate) fn sandwich_by_value(
        kept: Grades,
        versor: &Multivector<T, M>,
        x: &Self,
        parallel: bool,
    ) -> Self {
        x.assert_value_metric(versor);
        let slots = x.blades.count_ones() as usize;
        with_sandwich_plan(kept, &x.metric, versor.blades(), &x.blades, |plan| {
            x.times_matrix(
                &ValueMatrix::of_sandwich(plan, versor.coefficients(), slots),
                parallel,
            )
        })
    }

    /// The batch multiplied by `matrix`: output plane k is the sum, over row k's pairs, of the
    /// coefficient times the plane of the pair's slot.
    pub(crate) fn times_matrix(&self, matrix: &ValueMatrix<T, M::Bits>, parallel: bool) -> Self {
        let mut out = Self::zeros(self.metric, M::Bits::default(), 0);
        Self::reset(&mut out, self.metric, matrix.output().clone(), self.len);
        let (planes, len) = (self.planes.as_slice(), self.len);
        run_blocks(&mut out.planes, len, parallel, |range, out, offset| {
            matrix_block(matrix, (planes, len), range, out, offset);
        });
        out
    }

    fn assert_value_metric(&self, value: &Multivector<T, M>) {
        assert_eq!(
            self.metric,
            value.metric(),
            "the value has a different metric"
        );
    }

    pub(crate) fn assert_matches(&self, rhs: &Self) {
        assert_eq!(self.metric, rhs.metric, "batches have different metrics");
        assert_eq!(self.len, rhs.len, "batches have different lengths");
    }

    pub(crate) fn product_with(
        &self,
        op: Product,
        kept: Grades,
        rhs: &Self,
        parallel: bool,
    ) -> Self {
        let mut out = Self::zeros(self.metric, M::Bits::default(), 0);
        self.product_into(op, kept, rhs, &mut out, parallel);
        out
    }

    pub(crate) fn sandwich_with(&self, kept: Grades, x: &Self, parallel: bool) -> Self {
        let mut out = Self::zeros(self.metric, M::Bits::default(), 0);
        self.sandwich_into(kept, x, &mut out, parallel);
        out
    }

    /// Gives `out` these blades and length, reusing its allocation. The coefficients are left
    /// as they are; the kernels overwrite every one.
    fn reset(out: &mut Self, metric: M, blades: M::Bits, len: usize) {
        out.planes
            .resize(blades.count_ones() as usize * len, T::zero());
        out.metric = metric;
        out.blades = blades;
        out.len = len;
    }

    /// The elementwise product written into `out`, whose allocation is reused. Writing into a
    /// batch that is already the right size avoids allocating (and, for large batches, the page
    /// faults of touching fresh memory).
    pub(crate) fn product_into(
        &self,
        op: Product,
        kept: Grades,
        rhs: &Self,
        out: &mut Self,
        parallel: bool,
    ) {
        self.product_into_with(op, kept, rhs, out, parallel, product_block);
    }

    /// Like [`product_into`](Self::product_into), with `kernel` computing each block.
    pub(crate) fn product_into_with(
        &self,
        op: Product,
        kept: Grades,
        rhs: &Self,
        out: &mut Self,
        parallel: bool,
        kernel: impl ProductKernel<T, M::Bits>,
    ) {
        self.assert_matches(rhs);
        with_product_plan(
            op.op(),
            kept,
            &self.metric,
            &self.blades,
            &rhs.blades,
            |plan| {
                Self::run_product(plan, self, rhs, out, parallel, &kernel);
            },
        );
    }

    /// Runs `plan` on `lhs` and `rhs` into `out`, a block at a time with `kernel`.
    fn run_product(
        plan: &ProductPlan<M::Bits>,
        lhs: &Self,
        rhs: &Self,
        out: &mut Self,
        parallel: bool,
        kernel: &impl ProductKernel<T, M::Bits>,
    ) {
        Self::reset(out, lhs.metric, plan.output().clone(), lhs.len);
        let inputs = (lhs.planes.as_slice(), rhs.planes.as_slice(), lhs.len);
        run_blocks(&mut out.planes, lhs.len, parallel, |range, out, offset| {
            kernel(plan, inputs, range, out, offset);
        });
    }

    /// The elementwise sandwich written into `out`, whose allocation is reused.
    pub(crate) fn sandwich_into(&self, kept: Grades, x: &Self, out: &mut Self, parallel: bool) {
        self.sandwich_into_with(kept, x, out, parallel, sandwich_block, product_block);
    }

    /// Like [`sandwich_into`](Self::sandwich_into), with `kernel` computing each block of merged
    /// terms, and `products` each block of the two products of a sandwich too large to merge.
    pub(crate) fn sandwich_into_with(
        &self,
        kept: Grades,
        x: &Self,
        out: &mut Self,
        parallel: bool,
        kernel: impl SandwichKernel<T, M::Bits>,
        products: impl ProductKernel<T, M::Bits>,
    ) {
        self.assert_matches(x);
        with_sandwich_plan(
            kept,
            &self.metric,
            &self.blades,
            &x.blades,
            |plan| match plan {
                Sandwich::Merged(plan) => {
                    Self::reset(out, self.metric, plan.output().clone(), self.len);
                    let inputs = (self.planes.as_slice(), x.planes.as_slice(), self.len);
                    run_blocks(&mut out.planes, self.len, parallel, |range, out, offset| {
                        kernel(plan, inputs, range, out, offset);
                    });
                }
                Sandwich::Split { first, second } => {
                    let mut middle = Self::zeros(self.metric, M::Bits::default(), 0);
                    Self::run_product(first, self, x, &mut middle, parallel, &products);
                    Self::run_product(second, &middle, self, out, parallel, &products);
                }
            },
        );
    }
}

/// A kernel computing one block of an elementwise product: from the plan, the inputs, the
/// block's element range, the chunk's slice of every output plane and the block's offset in them.
pub(crate) trait ProductKernel<T, B: BladeSet>:
    Fn(&ProductPlan<B>, Inputs<'_, T>, Range<usize>, &mut [&mut [T]], usize) + Sync
{
}

impl<T, B: BladeSet, F> ProductKernel<T, B> for F where
    F: Fn(&ProductPlan<B>, Inputs<'_, T>, Range<usize>, &mut [&mut [T]], usize) + Sync
{
}

/// A kernel computing one block of an elementwise sandwich of merged terms.
pub(crate) trait SandwichKernel<T, B: BladeSet>:
    Fn(&SandwichPlan<B>, Inputs<'_, T>, Range<usize>, &mut [&mut [T]], usize) + Sync
{
}

impl<T, B: BladeSet, F> SandwichKernel<T, B> for F where
    F: Fn(&SandwichPlan<B>, Inputs<'_, T>, Range<usize>, &mut [&mut [T]], usize) + Sync
{
}

/// Splits the elements into chunks, one for the calling thread or a few per core with the
/// `rayon` feature and `parallel` set, and runs `kernel` over each chunk in blocks of [`BLOCK`]
/// elements. `kernel` gets the block's element range, the chunk's slice of every output plane,
/// and the block's offset in those slices.
fn run_blocks<T: Coefficient>(
    out: &mut [T],
    len: usize,
    parallel: bool,
    kernel: impl Fn(Range<usize>, &mut [&mut [T]], usize) + Sync,
) {
    if len == 0 {
        return;
    }
    let chunk = chunk_len(len, parallel);
    let mut chunks: Vec<Vec<&mut [T]>> = (0..len.div_ceil(chunk)).map(|_| Vec::new()).collect();
    for plane in out.chunks_mut(len) {
        for (c, piece) in plane.chunks_mut(chunk).enumerate() {
            chunks[c].push(piece);
        }
    }
    let run = |(c, mut planes): (usize, Vec<&mut [T]>)| {
        let (start, end) = (c * chunk, ((c + 1) * chunk).min(len));
        let mut block = start;
        while block < end {
            let block_end = (block + BLOCK).min(end);
            kernel(block..block_end, &mut planes, block - start);
            block = block_end;
        }
    };
    #[cfg(feature = "rayon")]
    if parallel {
        use rayon::prelude::*;
        chunks.into_par_iter().enumerate().for_each(run);
        return;
    }
    // `for_each` like the parallel path, so both run the same closure.
    chunks.into_iter().enumerate().for_each(run);
}

/// Elements per chunk: all of them on one thread, or about four chunks per core, in whole
/// blocks.
fn chunk_len(len: usize, parallel: bool) -> usize {
    #[cfg(feature = "rayon")]
    if parallel {
        let chunks = 4 * rayon::current_num_threads();
        return len.div_ceil(chunks).div_ceil(BLOCK).max(1) * BLOCK;
    }
    let _ = parallel;
    len
}

/// One block of an elementwise bilinear product. Each element sums its plan entries in plan
/// order, as the single-value product does, so the results agree bit for bit.
fn product_block<T: Coefficient, B: BladeSet>(
    plan: &ProductPlan<B>,
    (lhs, rhs, len): Inputs<'_, T>,
    range: Range<usize>,
    out: &mut [&mut [T]],
    offset: usize,
) {
    let count = range.len();
    for (entries, out) in plan.outputs().zip(out.iter_mut()) {
        let out = &mut out[offset..offset + count];
        let Some((first, rest)) = entries.split_first() else {
            out.fill(T::zero());
            continue;
        };
        let slot = |planes, slot| block_of(planes, slot, len, &range);
        // The first entry starts the sum from zero, as the single-value product does.
        multiply_start(
            out,
            slot(lhs, first.lhs().index()),
            slot(rhs, first.rhs().index()),
            first.negative(),
        );
        for entry in rest {
            let (a, b) = (
                slot(lhs, entry.lhs().index()),
                slot(rhs, entry.rhs().index()),
            );
            if entry.negative() {
                multiply_subtract(out, a, b);
            } else {
                multiply_add(out, a, b);
            }
        }
    }
}

/// One block of an elementwise sandwich, term by term as the single-value plan runs.
fn sandwich_block<T: Coefficient, B: BladeSet>(
    plan: &SandwichPlan<B>,
    (m, x, len): Inputs<'_, T>,
    range: Range<usize>,
    out: &mut [&mut [T]],
    offset: usize,
) {
    let count = range.len();
    for (terms, out) in plan.outputs().zip(out.iter_mut()) {
        let out = &mut out[offset..offset + count];
        out.fill(T::zero());
        for term in terms {
            let first = block_of(m, term.first().index(), len, &range);
            let operand = block_of(x, term.operand().index(), len, &range);
            let second = block_of(m, term.second().index(), len, &range);
            let c = T::from(term.coefficient()).expect("small integers are representable");
            triple_multiply_add(out, (first, operand, second), term.coefficient(), c);
        }
    }
}

/// One block of a batch multiplied by a matrix, row by row. A row sums in its pairs' order, and
/// a product's rows keep plan order, so a product by value gives the same bits as the batch
/// product with the value repeated.
fn matrix_block<T: Coefficient, B: BladeSet>(
    matrix: &ValueMatrix<T, B>,
    (x, len): (&[T], usize),
    range: Range<usize>,
    out: &mut [&mut [T]],
    offset: usize,
) {
    let count = range.len();
    for (row, out) in matrix.rows().zip(out.iter_mut()) {
        let out = &mut out[offset..offset + count];
        let Some((&(first, c), rest)) = row.split_first() else {
            out.fill(T::zero());
            continue;
        };
        scale_start(out, block_of(x, first as usize, len, &range), c);
        for &(slot, c) in rest {
            scale_add(out, block_of(x, slot as usize, len, &range), c);
        }
    }
}

// The loops below take their arrays as separate reference parameters, which tells the compiler
// they do not overlap, so it can vectorize them.

/// `out[i] = 0 + c * a[i]`: the first step of a sum, as [`multiply_start`] takes it.
#[inline]
fn scale_start<T: Coefficient>(out: &mut [T], a: &[T], c: T) {
    let zero = T::zero();
    for (o, &a) in out.iter_mut().zip(a) {
        *o = zero + c * a;
    }
}

/// `out[i] += c * a[i]`.
#[inline]
fn scale_add<T: Coefficient>(out: &mut [T], a: &[T], c: T) {
    for (o, &a) in out.iter_mut().zip(a) {
        *o += c * a;
    }
}

/// The coefficients of plane `slot` for the elements in `range`.
#[inline]
fn block_of<'a, T>(planes: &'a [T], slot: usize, len: usize, range: &Range<usize>) -> &'a [T] {
    &planes[slot * len + range.start..][..range.len()]
}

/// `out[i] = 0 + a[i] * b[i]`, or `0 - a[i] * b[i]` if `negative`: the first step of a sum.
#[inline]
fn multiply_start<T: Coefficient>(out: &mut [T], a: &[T], b: &[T], negative: bool) {
    let zero = T::zero();
    if negative {
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o = zero - *a * *b;
        }
    } else {
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o = zero + *a * *b;
        }
    }
}

/// `out[i] += a[i] * b[i]`.
#[inline]
fn multiply_add<T: Coefficient>(out: &mut [T], a: &[T], b: &[T]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o += *a * *b;
    }
}

/// `out[i] -= a[i] * b[i]`.
#[inline]
fn multiply_subtract<T: Coefficient>(out: &mut [T], a: &[T], b: &[T]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o -= *a * *b;
    }
}

/// `out[i] += c * (f[i] * x[i] * s[i])`, with the products for `c` of 1 and -1 added or
/// subtracted as the single-value plan does.
#[inline]
fn triple_multiply_add<T: Coefficient>(
    out: &mut [T],
    (f, x, s): (&[T], &[T], &[T]),
    coefficient: i8,
    c: T,
) {
    let terms = out.iter_mut().zip(f).zip(x).zip(s);
    match coefficient {
        1 => {
            for (((o, f), x), s) in terms {
                *o += *f * *x * *s;
            }
        }
        -1 => {
            for (((o, f), x), s) in terms {
                *o += -(*f * *x * *s);
            }
        }
        _ => {
            for (((o, f), x), s) in terms {
                *o += c * (*f * *x * *s);
            }
        }
    }
}

#[cfg(feature = "nalgebra")]
impl<T: Coefficient> Batch<T, Pga3> {
    /// The points (x, y, z), as PGA3D trivectors.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use seagrass_math::{Batch, Pga3};
    ///
    /// let points = [Vector3::new(1.0, 2.0, 3.0), Vector3::new(0.0, 0.0, 0.0)];
    /// let batch = Batch::<f64, Pga3>::from_points(&points);
    /// assert_eq!(batch.points_to_euclidean(), points);
    /// ```
    #[must_use]
    pub fn from_points(points: &[Vector3<T>]) -> Self {
        let len = points.len();
        let mut planes = Vec::with_capacity(4 * len);
        // Blade slots e123, e124, e134, e234 hold w, -z, y, -x.
        planes.extend(points.iter().map(|_| T::one()));
        planes.extend(points.iter().map(|p| -p.z));
        planes.extend(points.iter().map(|p| p.y));
        planes.extend(points.iter().map(|p| -p.x));
        Self {
            metric: Pga3::default(),
            blades: <u16 as WordSet>::GRADE[3],
            len,
            planes,
        }
    }

    /// The Euclidean coordinates of every element read as a point.
    ///
    /// # Panics
    ///
    /// Panics if the batch does not store the four trivector blades of a point.
    #[must_use]
    pub fn points_to_euclidean(&self) -> Vec<Vector3<T>> {
        let plane = |index| self.plane(index).expect("the batch stores points");
        let (w, z, y, x) = (
            plane(BladeIndex::E123),
            plane(BladeIndex::E124),
            plane(BladeIndex::E134),
            plane(BladeIndex::E234),
        );
        (0..self.len)
            .map(|i| Vector3::new(-x[i] / w[i], y[i] / w[i], -z[i] / w[i]))
            .collect()
    }

    /// The rigid motions of homogeneous matrices, as motors that store every even blade.
    #[expect(
        clippy::missing_panics_doc,
        reason = "a motor stores only even blades, all of which the batch stores"
    )]
    #[must_use]
    pub fn from_matrices(matrices: &[Matrix4<T>]) -> Self {
        let motors: Vec<Motor<T, Pga3>> = matrices.iter().map(Motor::from).collect();
        let mut batch = Self::zeros(Pga3::default(), <u16 as WordSet>::EVEN, matrices.len());
        for (i, motor) in motors.iter().enumerate() {
            batch
                .set(i, motor.as_multivector())
                .expect("motors store even blades");
        }
        batch
    }

    /// The homogeneous matrix of every element read as a unit motor.
    ///
    /// # Panics
    ///
    /// Panics if the batch stores a blade of odd grade.
    #[must_use]
    pub fn motors_to_matrices(&self) -> Vec<Matrix4<T>> {
        (0..self.len)
            .map(|i| {
                let motor = Motor::try_new(self.get(i)).expect("the batch stores motors");
                motor.to_homogeneous_transformation_matrices().forward
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, CpuBackend};
    use crate::blade::BladeTree;
    use crate::blade::sealed::Sealed;
    use crate::metric::Dynamic;
    use crate::traits::{
        GeometricProduct, InnerProduct, LeftContraction, OuterProduct, RightContraction,
        SandwichProduct,
    };

    /// A single-value product, to compare a batch product against.
    type SingleProduct<B> = fn(
        &Multivector<f64, Dynamic<B>>,
        &Multivector<f64, Dynamic<B>>,
    ) -> Multivector<f64, Dynamic<B>>;

    /// Random values with random structures, from a small deterministic generator: subsets of
    /// every blade of a 3D to 6D algebra, or of 24 random blades of a larger one, so that the
    /// union a batch stores stays small enough to multiply.
    fn values<B: BladeSet>(
        metric: Dynamic<B>,
        count: usize,
        seed: u64,
    ) -> Vec<Multivector<f64, Dynamic<B>>> {
        let mut state = seed;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let pool: Vec<BladeIndex> = if B::DIM <= 6 {
            (0..B::BLADES).map(BladeIndex::new).collect()
        } else {
            let mut pool: Vec<u32> = (0..24).map(|_| next() as u32 & (B::BLADES - 1)).collect();
            pool.sort_unstable();
            pool.dedup();
            pool.into_iter().map(BladeIndex::new).collect()
        };
        (0..count)
            .map(|_| {
                let word = next() & next();
                let blades = B::from_sorted(
                    pool.iter()
                        .enumerate()
                        .filter(|(k, _)| word >> k & 1 == 1)
                        .map(|(_, &blade)| blade),
                );
                let coefficients = blades
                    .iter()
                    .map(|_| (next() % 2001) as f64 / 500.0 - 2.0)
                    .collect();
                Multivector::from_raw(metric, blades, coefficients)
            })
            .collect()
    }

    fn check<B: BladeSet>(p: u8, q: u8, r: u8) {
        let metric = Dynamic::<B>::try_new(p, q, r).unwrap();
        // More elements than one block, so the block split is exercised.
        let (a, b) = (
            values(metric, 2 * BLOCK + 17, 1),
            values(metric, 2 * BLOCK + 17, 2),
        );
        let (batch_a, batch_b) = (
            Batch::from_values(metric, &a),
            Batch::from_values(metric, &b),
        );
        let padded = |v: &Multivector<f64, Dynamic<B>>, blades| {
            let mut out = Batch::zeros(metric, blades, 1);
            out.set(0, v).unwrap();
            out.get(0)
        };
        let single: [(Product, SingleProduct<B>); 5] = [
            (Product::Geometric, |a, b| a.geometric_product(b)),
            (Product::Outer, |a, b| a.outer_product(b)),
            (Product::Inner, |a, b| a.inner_product(b)),
            (Product::LeftContraction, |a, b| a.left_contraction(b)),
            (Product::RightContraction, |a, b| a.right_contraction(b)),
        ];
        let (pa, pb) = (
            |i: usize| padded(&a[i], batch_a.blades().clone()),
            |i: usize| padded(&b[i], batch_b.blades().clone()),
        );
        for (op, f) in single {
            let batch = batch_a.product(op, &batch_b);
            assert_eq!(
                batch_a.product_with(op, Grades::ALL, &batch_b, /* parallel= */ true),
                batch,
                "{op:?} in parallel"
            );
            for i in [0, 1, BLOCK, 2 * BLOCK + 16] {
                assert_eq!(
                    batch.get(i),
                    f(&pa(i), &pb(i)),
                    "{op:?} element {i} in ({p},{q},{r})"
                );
            }
        }
        let batch = batch_a.sandwich(&batch_b);
        for i in [0, BLOCK + 3] {
            let mut expected = pa(i).sandwich_product(&pb(i));
            let mut got = batch.get(i);
            expected.remove_zeros();
            got.remove_zeros();
            assert_eq!(got, expected, "sandwich element {i} in ({p},{q},{r})");
        }
    }

    #[test]
    fn elementwise_products_equal_single_value_products_bit_for_bit() {
        check::<u8>(3, 0, 0);
        check::<u16>(3, 0, 1);
        check::<u16>(1, 3, 0);
        check::<u32>(4, 1, 0);
        check::<u64>(3, 2, 1);
    }

    #[test]
    fn elementwise_products_equal_single_value_products_in_10d_and_18d() {
        check::<BladeTree<10>>(8, 1, 1);
        check::<BladeTree<18>>(17, 1, 0);
        check::<BladeTree<18>>(14, 3, 1);
    }

    /// Products by value equal the batch products with the value repeated, bit for bit, keeping
    /// every grade or the even ones; sandwiches by value sum each matrix entry first, so they
    /// agree to rounding.
    fn by_value_matches_the_batch_form<B: BladeSet>(
        value: &Multivector<f64, Dynamic<B>>,
        x: &Batch<f64, Dynamic<B>>,
        what: &str,
    ) {
        let cpu = CpuBackend::default();
        let repeated = Batch::from_values(x.metric(), &vec![value.clone(); x.len()]);
        let ops = [
            Product::Geometric,
            Product::Outer,
            Product::Inner,
            Product::LeftContraction,
            Product::RightContraction,
        ];
        for op in ops {
            for kept in [Grades::ALL, Grades::EVEN] {
                assert_eq!(
                    cpu.product_by_value_kept(op, value, x, kept),
                    repeated.product_kept(op, x, kept),
                    "{what}: {op:?} by value, {kept:?}"
                );
                assert_eq!(
                    cpu.product_by_value_rhs_kept(op, x, value, kept),
                    x.product_kept(op, &repeated, kept),
                    "{what}: {op:?} by value on the right, {kept:?}"
                );
            }
        }
        let (by_value, expected) = (cpu.sandwich_by_value(value, x), repeated.sandwich(x));
        assert_eq!(
            by_value.blades(),
            expected.blades(),
            "{what}: sandwich blades"
        );
        let l1 = |v: &[f64]| v.iter().map(|c| c.abs()).sum::<f64>();
        let scale = l1(value.coefficients()).powi(2) * l1(x.planes()).max(1.0);
        for (k, (a, b)) in by_value.planes().iter().zip(expected.planes()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-14 * scale,
                "{what}: sandwich coefficient {k}: {a} != {b}"
            );
        }
    }

    #[test]
    fn products_by_value_match_their_batch_forms() {
        for (p, q, r) in [(3, 0, 1), (1, 3, 0)] {
            let metric = Dynamic::<u16>::try_new(p, q, r).unwrap();
            let x = Batch::from_values(metric, &values(metric, BLOCK + 9, 5));
            for (i, value) in values(metric, 4, 6).iter().enumerate() {
                by_value_matches_the_batch_form(value, &x, &format!("({p},{q},{r}) value {i}"));
            }
        }
        let metric = Dynamic::<u64>::try_new(4, 1, 1).unwrap();
        let x = Batch::from_values(metric, &values(metric, 40, 7));
        for (i, value) in values(metric, 3, 8).iter().enumerate() {
            by_value_matches_the_batch_form(value, &x, &format!("(4,1,1) value {i}"));
        }
        // An 18D value of a rotor's shape, a scalar and the bivectors e(k+1) e(k+2), on vectors.
        let metric = Dynamic::<BladeTree<18>>::try_new(17, 1, 0).unwrap();
        let rotor = Multivector::from_blades(
            metric,
            (0..17_u32)
                .map(|k| (BladeIndex::new(0b11 << k), 0.1 * f64::from(k + 1)))
                .chain([(BladeIndex::SCALAR, 0.9)]),
        )
        .unwrap();
        let vectors: BladeTree<18> =
            BladeTree::from_sorted((0..18).map(|k| BladeIndex::new(1 << k)));
        let planes = (0..18 * 30).map(|k| f64::from(k % 7) - 3.0).collect();
        let x = Batch::from_planes(metric, vectors, 30, planes).unwrap();
        by_value_matches_the_batch_form(&rotor, &x, "18D rotor on vectors");
    }

    /// The matrix of a unit motor on PGA3D points is the motor's homogeneous 4 × 4 matrix, the
    /// one the hand-written WGSL shader of `BENCHMARKS.md` multiplies points by, with the
    /// coordinates in blade order and sign: e123, e124, e134 and e234 hold w, -z, y and -x.
    #[cfg(feature = "nalgebra")]
    #[test]
    fn a_motor_on_points_is_its_homogeneous_matrix() {
        let motor = Motor::<f64, Pga3>::new_translation_motor(1.0, -2.0, 0.5)
            * Motor::<f64, Pga3>::new_rotation_motor(0.3, -0.2, 1.1);
        let matrix = motor.to_homogeneous_transformation_matrices().forward;
        let points = <u16 as WordSet>::GRADE[3];
        // Element j holds point blade j alone, so moved element j is column j of the matrix.
        let mut planes = vec![0.0; 16];
        for j in 0..4 {
            planes[j * 4 + j] = 1.0;
        }
        let basis = Batch::from_planes(Pga3::default(), points, 4, planes).unwrap();
        let moved = CpuBackend::default().sandwich_by_value(motor.as_multivector(), &basis);
        assert_eq!(*moved.blades(), points);
        let (coordinate, sign) = ([3, 2, 1, 0], [1.0, -1.0, 1.0, -1.0]);
        for o in 0..4 {
            for j in 0..4 {
                let expected = sign[o] * sign[j] * matrix[(coordinate[o], coordinate[j])];
                let got = moved.planes()[o * 4 + j];
                assert!(
                    (got - expected).abs() < 1e-12,
                    "row {o}, column {j}: {got} != {expected}"
                );
            }
        }
    }

    #[test]
    fn set_rejects_blades_outside_the_batch() {
        let metric = Dynamic::<u8>::try_new(3, 0, 0).unwrap();
        let mut batch = Batch::<f64, _>::zeros(metric, 0b11, 1);
        let value = Multivector::basis(metric, BladeIndex::E2);
        assert_eq!(
            batch.set(0, &value),
            Err(BladeError::NotStored {
                index: BladeIndex::E2
            })
        );
    }
}
