//! The norm, and normalization by it.

use crate::blade::sealed::Sealed;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The norm `sqrt(|<self * reverse(self)>₀|)`.
    ///
    /// Blades that contain a null vector square to zero, so in degenerate metrics they do not
    /// contribute: the norm of a PGA motor is that of its rotation part.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("3e1 + 4e12").unwrap();
    /// assert_eq!(a.norm(), 5.0);
    /// ```
    #[must_use]
    pub fn norm(&self) -> T {
        self.blades
            .norm_squared(&self.coefficients, self.signature())
            .abs()
            .sqrt()
    }

    /// The value divided by its [`norm`](Self::norm).
    #[must_use]
    pub fn normalized(&self) -> Self {
        self / self.norm()
    }

    /// Divides the value by its [`norm`](Self::norm) in place.
    pub fn normalize(&mut self) {
        let norm = self.norm();
        *self /= norm;
    }
}
