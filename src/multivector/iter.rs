//! Iteration over the stored blades of a multivector and their coefficients.

use std::iter::Zip;
use std::slice;

use crate::blade::{BladeIndex, BladeSet};
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

/// Iterator over the stored blades of a multivector and their coefficients.
pub type Iter<'multivector, T, B> =
    Zip<<B as BladeSet>::Blades<'multivector>, slice::Iter<'multivector, T>>;

/// Iterator over the stored blades of a multivector and their coefficients, mutably.
pub type IterMut<'multivector, T, B> =
    Zip<<B as BladeSet>::Blades<'multivector>, slice::IterMut<'multivector, T>>;

impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The stored blades and their coefficients, in blade-index order.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{BladeIndex, Euclid3, Multivector};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("2 + 3e12").unwrap();
    /// let blades: Vec<_> = a.iter().map(|(index, c)| (index, *c)).collect();
    /// assert_eq!(blades, [(BladeIndex::SCALAR, 2.0), (BladeIndex::E12, 3.0)]);
    /// ```
    pub fn iter(&self) -> Iter<'_, T, M::Bits> {
        self.blades.iter().zip(self.coefficients.iter())
    }

    /// The stored blades and their coefficients, mutably.
    pub fn iter_mut(&mut self) -> IterMut<'_, T, M::Bits> {
        self.blades.iter().zip(self.coefficients.iter_mut())
    }

    /// The stored blades of grade `k` and their coefficients.
    ///
    /// # Panics
    ///
    /// Panics if `k` is above the algebra's dimension.
    pub fn grade_iter(&self, k: u32) -> impl Iterator<Item = (BladeIndex, &T)> {
        assert!(
            k <= u32::from(M::Bits::DIM),
            "grade {k} is above the algebra's dimension"
        );
        self.iter().filter(move |(index, _)| index.grade() == k)
    }

    /// The stored blades of grade `k` and their coefficients, mutably.
    ///
    /// # Panics
    ///
    /// Panics if `k` is above the algebra's dimension.
    pub fn grade_iter_mut(&mut self, k: u32) -> impl Iterator<Item = (BladeIndex, &mut T)> {
        assert!(
            k <= u32::from(M::Bits::DIM),
            "grade {k} is above the algebra's dimension"
        );
        self.iter_mut().filter(move |(index, _)| index.grade() == k)
    }
}

impl<'multivector, T: Coefficient, M: Metric> IntoIterator for &'multivector Multivector<T, M> {
    type Item = (BladeIndex, &'multivector T);
    type IntoIter = Iter<'multivector, T, M::Bits>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'multivector, T: Coefficient, M: Metric> IntoIterator for &'multivector mut Multivector<T, M> {
    type Item = (BladeIndex, &'multivector mut T);
    type IntoIter = IterMut<'multivector, T, M::Bits>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}
