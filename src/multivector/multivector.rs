//! The multivector type: a bitset of the stored blades plus their packed coefficients.

use smallvec::SmallVec;

use crate::blade::sealed::Sealed;
use crate::blade::{BladeIndex, BladeSet, Grades};
use crate::coefficient::{self, Coefficient, Coefficients};
use crate::error::BladeError;
use crate::metric::{self, Metric};
use crate::plan::{self, Op};

/// A multivector of the algebra with metric `M`, storing only the blades it holds.
///
/// A value is a bitset of its stored blades ([`Metric::Bits`]) plus one coefficient per stored
/// blade, packed in blade-index order; a blade's slot is the number of stored blades below it.
/// Products work out which blades their result can hold from the operands' bitsets before they
/// touch a coefficient, so the work grows with the stored blades rather than with 2^n.
///
/// Equality is structural: the stored blades are part of the value, so `1 + 0e12 != 1`. Use
/// [`remove_zeros`](Self::remove_zeros) to drop stored zeros, or compare coefficients with a
/// tolerance.
///
/// # Examples
///
/// ```
/// use std::str::FromStr;
///
/// use seagrass_math::{BladeIndex, Dyn6, Multivector, Pga3};
///
/// // A runtime metric: the signature comes from the string.
/// let a = Multivector::<f64, Dyn6>::from_str("6>e1 + 2e2").unwrap();
/// let b = Multivector::<f64, Dyn6>::from_str("6>3e5 + e6").unwrap();
/// assert_eq!((&a * &b).to_string(), "6,0,0>3e15 + 6e25 + e16 + 2e26");
///
/// // A compile-time metric needs no prefix.
/// let e1 = Multivector::<f64, Pga3>::basis(Pga3::default(), BladeIndex::E1);
/// assert_eq!((&e1 * &e1).scalar(), 1.0);
/// ```
#[derive(Debug, PartialEq)]
pub struct Multivector<T, M: Metric> {
    pub(super) metric: M,
    pub(super) blades: M::Bits,
    pub(super) coefficients: Coefficients<T>,
}

/// A multivector taken apart by [`Multivector::into_parts`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultivectorParts<T, M: Metric> {
    /// The metric.
    pub metric: M,
    /// The stored blades.
    pub blades: M::Bits,
    /// The coefficients of the stored blades, in blade-index order.
    pub coefficients: Vec<T>,
}

impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// Assembles a value whose coefficient count is known to match `blades`.
    #[inline]
    pub(crate) fn from_raw(metric: M, blades: M::Bits, coefficients: Coefficients<T>) -> Self {
        debug_assert_eq!(
            blades.count_ones() as usize,
            coefficients.len(),
            "a value stores one coefficient per stored blade"
        );
        Self {
            metric,
            blades,
            coefficients,
        }
    }

    /// The value that stores a zero for each of `blades`, for a product to write into.
    #[inline]
    pub(crate) fn zeros(metric: M, blades: M::Bits) -> Self {
        let len = blades.count_ones() as usize;
        Self::from_raw(metric, blades, coefficient::zeros(len))
    }

    /// The zero multivector, which stores no blades.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{Dyn4, Multivector};
    ///
    /// let zero = Multivector::<f64, Dyn4>::zero(Dyn4::try_new(1, 3, 0).unwrap());
    /// assert!(zero.is_zero());
    /// assert_eq!(zero.to_string(), "1,3,0>");
    /// ```
    #[must_use]
    pub fn zero(metric: M) -> Self {
        Self::from_raw(metric, M::Bits::default(), Coefficients::new())
    }

    /// The scalar `value`.
    #[must_use]
    pub fn from_scalar(metric: M, value: T) -> Self {
        Self::from_raw(
            metric,
            M::Bits::scalar(),
            Coefficients::from_slice(&[value]),
        )
    }

    /// The basis blade `index` with coefficient 1.
    ///
    /// # Panics
    ///
    /// Panics if `index` uses a basis vector beyond the metric's dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{BladeIndex, Multivector, Sta};
    ///
    /// // In spacetime algebra (1, 3) the time vector e1 squares to +1 and e2 to -1.
    /// let sta = Sta::default();
    /// let e1 = Multivector::<f64, Sta>::basis(sta, BladeIndex::E1);
    /// let e2 = Multivector::<f64, Sta>::basis(sta, BladeIndex::E2);
    /// assert_eq!(((&e1 * &e1).scalar(), (&e2 * &e2).scalar()), (1.0, -1.0));
    /// ```
    #[must_use]
    pub fn basis(metric: M, index: BladeIndex) -> Self {
        assert!(
            index.bits() < M::Bits::BLADES,
            "blade {index} is outside the algebra"
        );
        Self::from_raw(
            metric,
            M::Bits::from_index(index),
            Coefficients::from_slice(&[T::one()]),
        )
    }

    /// The sum of the given blades; a blade listed twice gets the sum of its coefficients.
    ///
    /// Building values from numbers this way skips the parser, which costs as much as dozens of
    /// products.
    ///
    /// # Errors
    ///
    /// [`BladeError::OutOfRange`] if a blade uses a basis vector beyond the metric's dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{BladeIndex, Multivector, Pga3};
    ///
    /// let line = Multivector::<f64, Pga3>::from_blades(
    ///     Pga3::default(),
    ///     [(BladeIndex::E12, 2.0), (BladeIndex::E34, -1.0)],
    /// )
    /// .unwrap();
    /// assert_eq!(line.to_string(), "3,0,1>2e12 - e34");
    /// ```
    #[expect(
        clippy::missing_panics_doc,
        reason = "the coefficient it adds to is pushed with the blade's first value"
    )]
    pub fn from_blades(
        metric: M,
        blades: impl IntoIterator<Item = (BladeIndex, T)>,
    ) -> Result<Self, BladeError> {
        let mut pairs: SmallVec<[(BladeIndex, T); 16]> = SmallVec::new();
        for (index, value) in blades {
            if index.bits() >= M::Bits::BLADES {
                return Err(BladeError::OutOfRange { index });
            }
            pairs.push((index, value));
        }
        pairs.sort_by_key(|(index, _)| *index);
        let mut indices: SmallVec<[BladeIndex; 16]> = SmallVec::new();
        let mut coefficients = Coefficients::new();
        for (index, value) in pairs {
            if indices.last() != Some(&index) {
                indices.push(index);
                coefficients.push(T::zero());
            }
            *coefficients.last_mut().expect("a coefficient per index") += value;
        }
        Ok(Self::from_raw(
            metric,
            M::Bits::from_sorted(indices),
            coefficients,
        ))
    }

    /// The value with the given stored blades and their coefficients in blade-index order.
    ///
    /// # Errors
    ///
    /// [`BladeError::CoefficientCount`] if the number of coefficients differs from the number of
    /// blades in `blades`.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{BladeError, Euclid3, Multivector};
    ///
    /// // Blades 1 (scalar) and 3 (e12) of a 3D algebra.
    /// let rotor = Multivector::<f64, Euclid3>::from_parts(Euclid3::default(), 0b1001, vec![0.6, 0.8]);
    /// assert_eq!(rotor.unwrap().to_string(), "3,0,0>0.6 + 0.8e12");
    /// let wrong = Multivector::<f64, Euclid3>::from_parts(Euclid3::default(), 0b1001, vec![1.0]);
    /// assert_eq!(wrong.unwrap_err(), BladeError::CoefficientCount { expected: 2, found: 1 });
    /// ```
    pub fn from_parts(
        metric: M,
        blades: M::Bits,
        coefficients: Vec<T>,
    ) -> Result<Self, BladeError> {
        let expected = blades.count_ones() as usize;
        if coefficients.len() != expected {
            return Err(BladeError::CoefficientCount {
                expected,
                found: coefficients.len(),
            });
        }
        Ok(Self::from_raw(
            metric,
            blades,
            Coefficients::from_vec(coefficients),
        ))
    }

    /// The metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> M {
        self.metric
    }

    /// The set of stored blades.
    #[inline]
    #[must_use]
    pub fn blades(&self) -> &M::Bits {
        &self.blades
    }

    /// The coefficients of the stored blades, in blade-index order.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// The coefficients of the stored blades, mutably. The stored blades cannot change.
    #[inline]
    pub fn coefficients_mut(&mut self) -> &mut [T] {
        &mut self.coefficients
    }

    /// The metric, the stored blades and their coefficients, which
    /// [`from_parts`](Self::from_parts) takes back.
    ///
    /// # Examples
    ///
    /// ```
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let rotor = Multivector::<f64, Euclid3>::from_parts(Euclid3::default(), 0b1001, vec![0.6, 0.8]);
    /// let parts = rotor.unwrap().into_parts();
    /// assert_eq!((parts.blades, parts.coefficients), (0b1001, vec![0.6, 0.8]));
    /// ```
    #[must_use]
    pub fn into_parts(self) -> MultivectorParts<T, M> {
        MultivectorParts {
            metric: self.metric,
            blades: self.blades,
            coefficients: self.coefficients.into_vec(),
        }
    }

    /// The coefficient of blade `index`, zero when it is not stored.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{BladeIndex, Multivector, Pga3};
    ///
    /// let a = Multivector::<f64, Pga3>::from_str("2 - 3e14").unwrap();
    /// assert_eq!((a.get(BladeIndex::E14), a.get(BladeIndex::E23), a.scalar()), (-3.0, 0.0, 2.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn get(&self, index: BladeIndex) -> T {
        if !self.blades.has(index) {
            return T::zero();
        }
        self.coefficients[self.blades.count_below(index) as usize]
    }

    /// The scalar part.
    #[inline]
    #[must_use]
    pub fn scalar(&self) -> T {
        self.get(BladeIndex::SCALAR)
    }

    /// The coefficient of the pseudoscalar e1..en.
    #[inline]
    #[must_use]
    pub fn pseudoscalar(&self) -> T {
        self.get(BladeIndex::first_vectors(M::Bits::DIM))
    }

    /// Whether no blade is stored. A value that stores zeros is not zero in this sense.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.blades.is_empty()
    }

    /// The grade-`k` part: the stored blades with `k` basis vectors.
    ///
    /// # Panics
    ///
    /// Panics if `k` is above the algebra's dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("1 + 2e1 + 3e12 - e23 + e123").unwrap();
    /// assert_eq!(a.grade(2).to_string(), "3,0,0>3e12 - e23");
    /// ```
    #[must_use]
    pub fn grade(&self, k: u32) -> Self {
        assert!(
            k <= u32::from(M::Bits::DIM),
            "grade {k} is above the algebra's dimension"
        );
        self.selected(Grades::only(k))
    }

    /// The stored blades whose grade is in `grades`, with their coefficients.
    pub(crate) fn selected(&self, grades: Grades) -> Self {
        self.restricted(self.blades.select(grades))
    }

    /// The stored blades that are in `mask`, with their coefficients.
    pub(crate) fn masked(&self, mask: &M::Bits) -> Self {
        self.restricted(self.blades.intersection(mask))
    }

    /// The value restricted to `kept`, a subset of its stored blades.
    fn restricted(&self, kept: M::Bits) -> Self {
        let coefficients = self
            .iter()
            .filter(|(index, _)| kept.has_in_algebra(*index))
            .map(|(_, c)| *c)
            .collect();
        Self::from_raw(self.metric, kept, coefficients)
    }

    /// Keeps the stored blades whose coefficient passes `keep`.
    fn retain(&mut self, keep: impl Fn(T) -> bool) {
        if self.coefficients.iter().all(|c| keep(*c)) {
            return;
        }
        self.blades = M::Bits::from_sorted(
            self.blades
                .iter()
                .zip(&self.coefficients)
                .filter(|(_, c)| keep(**c))
                .map(|(index, _)| index),
        );
        self.coefficients.retain(|c| keep(*c));
    }

    /// Drops the stored blades whose coefficient is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let mut a = Multivector::<f64, Euclid3>::from_str("1 + 0e12").unwrap();
    /// assert_ne!(a, Multivector::from(1.0)); // equality compares stored blades
    /// a.remove_zeros();
    /// assert_eq!(a, Multivector::from(1.0));
    /// ```
    pub fn remove_zeros(&mut self) {
        self.retain(|c| !c.is_zero());
    }

    /// Drops the stored blades whose coefficient is smaller than `epsilon` in magnitude.
    pub fn remove_approx_zeros(&mut self, epsilon: T) {
        self.retain(|c| c.abs() >= epsilon);
    }

    /// Rounds every coefficient to `decimals` decimal places.
    pub fn round_to_decimals(&mut self, decimals: i32) {
        let scale = coefficient::constant::<T>(10.0).powi(decimals);
        for c in &mut self.coefficients {
            *c = (*c * scale).round() / scale;
        }
    }

    /// Drops coefficients below 1e-15 and rounds the rest to 14 decimals, which cleans up the
    /// rounding noise of a chain of products.
    pub fn simplify(&mut self) {
        self.simplify_epsilon(coefficient::constant(1e-15));
    }

    /// Drops coefficients below `epsilon` and rounds the rest to 14 decimals.
    pub fn simplify_epsilon(&mut self, epsilon: T) {
        self.remove_approx_zeros(epsilon);
        self.round_to_decimals(14);
    }

    /// Panics unless both operands share a metric; only runtime metrics can differ.
    #[inline]
    pub(crate) fn assert_same_metric(&self, rhs: &Self) {
        assert_eq!(self.metric, rhs.metric, "operands have different metrics");
    }

    /// A bilinear product through its cached [plan](crate::plan::ProductPlan).
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    #[inline]
    pub(crate) fn planned_product(&self, op: Op, rhs: &Self) -> Self {
        self.assert_same_metric(rhs);
        plan::with_product_plan(
            op,
            Grades::ALL,
            &self.metric,
            &self.blades,
            &rhs.blades,
            |plan| {
                let mut out = Self::zeros(self.metric, plan.output().clone());
                plan.run_into(&self.coefficients, &rhs.coefficients, &mut out.coefficients);
                out
            },
        )
    }

    /// The metric's signature `[p, q, r]`.
    #[inline]
    pub(crate) fn signature(&self) -> [u8; 3] {
        metric::signature(&self.metric)
    }

    /// Whether the value is a scalar: only the scalar blade, or other blades that are all zero.
    pub(crate) fn is_scalar(&self) -> bool {
        self.blades.has(BladeIndex::SCALAR) && self.coefficients[1..].iter().all(|c| c.is_zero())
    }

    /// Negates the stored blades whose grade is in `grades`.
    #[inline]
    pub(crate) fn negate_grades(&mut self, grades: Grades) {
        self.blades.negate_grades(&mut self.coefficients, grades);
    }

    /// A copy with the stored blades whose grade is in `grades` negated.
    #[inline]
    pub(crate) fn negated_grades(&self, grades: Grades) -> Self {
        let mut out = self.clone();
        out.negate_grades(grades);
        out
    }
}

impl<T: Coefficient, M: Metric> Clone for Multivector<T, M> {
    /// Copies the coefficients with one `memcpy`, also when they do not fit inline.
    fn clone(&self) -> Self {
        Self::from_raw(
            self.metric,
            self.blades.clone(),
            Coefficients::from_slice(&self.coefficients),
        )
    }
}

impl<T: Coefficient, M: Metric + Default> Default for Multivector<T, M> {
    /// The zero multivector.
    fn default() -> Self {
        Self::zero(M::default())
    }
}

impl<T: Coefficient, M: Metric + Default> From<T> for Multivector<T, M> {
    /// The scalar `value` in a compile-time metric.
    fn from(value: T) -> Self {
        Self::from_scalar(M::default(), value)
    }
}

impl<T, M: Metric> AsRef<Multivector<T, M>> for Multivector<T, M> {
    fn as_ref(&self) -> &Self {
        self
    }
}
