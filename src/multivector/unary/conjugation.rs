//! Reversion, grade involution, Clifford conjugation and negation.

use crate::blade::Grades;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

/// Reversion, grade involution, Clifford conjugation and negation: each flips the signs of the
/// stored blades of a set of grades, which is one constant mask for a 3D to 6D bitset and one mask
/// per leaf of a blade tree.
impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The reverse: each blade's basis vectors in the opposite order, which negates grades 2 and 3
    /// modulo 4.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Multivector};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("1 + e1 + e12 + e123").unwrap();
    /// assert_eq!(a.reversed().to_string(), "3,0,0>1 + e1 - e12 - e123");
    /// ```
    #[must_use]
    pub fn reversed(&self) -> Self {
        self.negated_grades(Grades::REVERSION)
    }

    /// Reverses in place; see [`reversed`](Self::reversed).
    pub fn reverse(&mut self) {
        self.negate_grades(Grades::REVERSION);
    }

    /// The grade involution, which negates the odd grades.
    #[must_use]
    pub fn involuted(&self) -> Self {
        self.negated_grades(Grades::ODD)
    }

    /// Applies the grade involution in place.
    pub fn involute(&mut self) {
        self.negate_grades(Grades::ODD);
    }

    /// The Clifford conjugate, the reverse of the grade involution, which negates grades 1 and 2
    /// modulo 4.
    #[must_use]
    pub fn conjugated(&self) -> Self {
        self.negated_grades(Grades::CONJUGATION)
    }

    /// Applies the Clifford conjugate in place.
    pub fn conjugate(&mut self) {
        self.negate_grades(Grades::CONJUGATION);
    }

    /// The negation, `-self`.
    #[must_use]
    pub fn negated(&self) -> Self {
        let mut out = self.clone();
        out.negate();
        out
    }

    /// Negates in place.
    pub fn negate(&mut self) {
        for c in &mut self.coefficients {
            *c = -*c;
        }
    }
}
