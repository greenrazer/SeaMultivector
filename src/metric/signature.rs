//! Signatures fixed at compile time, and their named aliases.

use std::fmt::{self, Display, Formatter};

use super::metric::{self, Metric, sealed};
use crate::error::ParseError;

/// A signature fixed at compile time; a zero-sized type.
///
/// Implemented for every p + q + r from 3 to 18. Operations between values of different
/// signatures do not compile, and the metric costs nothing at runtime. From 7 dimensions up, the
/// blade set is a [`BladeTree`](crate::BladeTree).
///
/// # Examples
///
/// ```
/// use std::str::FromStr;
///
/// use seagrass_math::{Cga16, Multivector, Signature};
///
/// let a = Multivector::<f64, Signature<4, 1, 0>>::from_str("e4 + e5").unwrap();
/// assert_eq!((&a * &a).scalar(), 0.0); // e4 + e5 is a null vector in conformal 3D
/// assert_eq!(std::mem::size_of::<Signature<4, 1, 0>>(), 0);
///
/// // A null vector of the conformal model of 16D space, (17, 1, 0). Vectors above e9 are
/// // numbered: `e17` would be e1 e7.
/// let n = Multivector::<f64, Cga16>::from_str("e_17 + e_18").unwrap();
/// assert_eq!((&n * &n).scalar(), 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Signature<const P: u8, const Q: u8, const R: u8>;

impl<const P: u8, const Q: u8, const R: u8> Display for Signature<P, Q, R> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{P},{Q},{R}")
    }
}

impl<const P: u8, const Q: u8, const R: u8> sealed::Sealed for Signature<P, Q, R> {}

/// Every supported signature, p + q + r from 3 to 18.
impl<const P: u8, const Q: u8, const R: u8> Metric for Signature<P, Q, R>
where
    Self: sealed::Dimension,
{
    type Bits = <Self as sealed::Dimension>::Bits;

    #[inline]
    fn positive(&self) -> u8 {
        P
    }

    #[inline]
    fn negative(&self) -> u8 {
        Q
    }

    #[inline]
    fn zero(&self) -> u8 {
        R
    }

    fn from_prefix(prefix: Option<&str>) -> Result<Self, ParseError> {
        match prefix {
            None => Ok(Self),
            Some(s) if metric::parse_signature(s)? == (P, Q, R) => Ok(Self),
            Some(_) => Err(ParseError::MismatchedMetric),
        }
    }
}

/// Gives each listed signature the blade set of its dimension.
macro_rules! signatures {
    ($bits:ty: $(($p:literal, $q:literal, $r:literal))*) => {$(
        impl sealed::Dimension for Signature<$p, $q, $r> {
            type Bits = $bits;
        }
    )*};
}

signatures!(u8: (3, 0, 0) (2, 1, 0) (2, 0, 1) (1, 2, 0) (1, 1, 1) (1, 0, 2) (0, 3, 0) (0, 2, 1) (0, 1, 2) (0, 0, 3));
signatures!(u16: (4, 0, 0) (3, 1, 0) (3, 0, 1) (2, 2, 0) (2, 1, 1) (2, 0, 2) (1, 3, 0) (1, 2, 1) (1, 1, 2) (1, 0, 3) (0, 4, 0) (0, 3, 1) (0, 2, 2) (0, 1, 3) (0, 0, 4));
signatures!(u32: (5, 0, 0) (4, 1, 0) (4, 0, 1) (3, 2, 0) (3, 1, 1) (3, 0, 2) (2, 3, 0) (2, 2, 1) (2, 1, 2) (2, 0, 3) (1, 4, 0) (1, 3, 1) (1, 2, 2) (1, 1, 3) (1, 0, 4) (0, 5, 0) (0, 4, 1) (0, 3, 2) (0, 2, 3) (0, 1, 4) (0, 0, 5));
signatures!(u64: (6, 0, 0) (5, 1, 0) (5, 0, 1) (4, 2, 0) (4, 1, 1) (4, 0, 2) (3, 3, 0) (3, 2, 1) (3, 1, 2) (3, 0, 3) (2, 4, 0) (2, 3, 1) (2, 2, 2) (2, 1, 3) (2, 0, 4) (1, 5, 0) (1, 4, 1) (1, 3, 2) (1, 2, 3) (1, 1, 4) (1, 0, 5) (0, 6, 0) (0, 5, 1) (0, 4, 2) (0, 3, 3) (0, 2, 4) (0, 1, 5) (0, 0, 6));

// The 7D to 18D signatures, in a generated file, use the same macro.
pub(super) use signatures;

/// Euclidean 3D, (3, 0, 0).
pub type Euclid3 = Signature<3, 0, 0>;
/// Euclidean 4D, (4, 0, 0).
pub type Euclid4 = Signature<4, 0, 0>;
/// Euclidean 5D, (5, 0, 0).
pub type Euclid5 = Signature<5, 0, 0>;
/// Euclidean 6D, (6, 0, 0).
pub type Euclid6 = Signature<6, 0, 0>;
/// Euclidean 7D, (7, 0, 0).
pub type Euclid7 = Signature<7, 0, 0>;
/// Euclidean 8D, (8, 0, 0).
pub type Euclid8 = Signature<8, 0, 0>;
/// Euclidean 9D, (9, 0, 0).
pub type Euclid9 = Signature<9, 0, 0>;
/// Euclidean 10D, (10, 0, 0).
pub type Euclid10 = Signature<10, 0, 0>;
/// Euclidean 11D, (11, 0, 0).
pub type Euclid11 = Signature<11, 0, 0>;
/// Euclidean 12D, (12, 0, 0).
pub type Euclid12 = Signature<12, 0, 0>;
/// Euclidean 13D, (13, 0, 0).
pub type Euclid13 = Signature<13, 0, 0>;
/// Euclidean 14D, (14, 0, 0).
pub type Euclid14 = Signature<14, 0, 0>;
/// Euclidean 15D, (15, 0, 0).
pub type Euclid15 = Signature<15, 0, 0>;
/// Euclidean 16D, (16, 0, 0).
pub type Euclid16 = Signature<16, 0, 0>;
/// Euclidean 17D, (17, 0, 0).
pub type Euclid17 = Signature<17, 0, 0>;
/// Euclidean 18D, (18, 0, 0).
pub type Euclid18 = Signature<18, 0, 0>;
/// Projective geometric algebra of the plane, (2, 0, 1).
pub type Pga2 = Signature<2, 0, 1>;
/// Projective geometric algebra of space, (3, 0, 1); e4 is the null vector.
pub type Pga3 = Signature<3, 0, 1>;
/// Projective geometric algebra of 4D space, (4, 0, 1).
pub type Pga4 = Signature<4, 0, 1>;
/// Projective geometric algebra of 5D space, (5, 0, 1).
pub type Pga5 = Signature<5, 0, 1>;
/// Projective geometric algebra of 6D space, (6, 0, 1).
pub type Pga6 = Signature<6, 0, 1>;
/// Projective geometric algebra of 7D space, (7, 0, 1).
pub type Pga7 = Signature<7, 0, 1>;
/// Projective geometric algebra of 8D space, (8, 0, 1).
pub type Pga8 = Signature<8, 0, 1>;
/// Projective geometric algebra of 9D space, (9, 0, 1).
pub type Pga9 = Signature<9, 0, 1>;
/// Projective geometric algebra of 10D space, (10, 0, 1).
pub type Pga10 = Signature<10, 0, 1>;
/// Projective geometric algebra of 11D space, (11, 0, 1).
pub type Pga11 = Signature<11, 0, 1>;
/// Projective geometric algebra of 12D space, (12, 0, 1).
pub type Pga12 = Signature<12, 0, 1>;
/// Projective geometric algebra of 13D space, (13, 0, 1).
pub type Pga13 = Signature<13, 0, 1>;
/// Projective geometric algebra of 14D space, (14, 0, 1).
pub type Pga14 = Signature<14, 0, 1>;
/// Projective geometric algebra of 15D space, (15, 0, 1).
pub type Pga15 = Signature<15, 0, 1>;
/// Projective geometric algebra of 16D space, (16, 0, 1).
pub type Pga16 = Signature<16, 0, 1>;
/// Projective geometric algebra of 17D space, (17, 0, 1).
pub type Pga17 = Signature<17, 0, 1>;
/// Conformal geometric algebra of the plane, (3, 1, 0).
pub type Cga2 = Signature<3, 1, 0>;
/// Conformal geometric algebra of space, (4, 1, 0).
pub type Cga3 = Signature<4, 1, 0>;
/// Conformal geometric algebra of 4D space, (5, 1, 0).
pub type Cga4 = Signature<5, 1, 0>;
/// Conformal geometric algebra of 5D space, (6, 1, 0).
pub type Cga5 = Signature<6, 1, 0>;
/// Conformal geometric algebra of 6D space, (7, 1, 0).
pub type Cga6 = Signature<7, 1, 0>;
/// Conformal geometric algebra of 7D space, (8, 1, 0).
pub type Cga7 = Signature<8, 1, 0>;
/// Conformal geometric algebra of 8D space, (9, 1, 0).
pub type Cga8 = Signature<9, 1, 0>;
/// Conformal geometric algebra of 9D space, (10, 1, 0).
pub type Cga9 = Signature<10, 1, 0>;
/// Conformal geometric algebra of 10D space, (11, 1, 0).
pub type Cga10 = Signature<11, 1, 0>;
/// Conformal geometric algebra of 11D space, (12, 1, 0).
pub type Cga11 = Signature<12, 1, 0>;
/// Conformal geometric algebra of 12D space, (13, 1, 0).
pub type Cga12 = Signature<13, 1, 0>;
/// Conformal geometric algebra of 13D space, (14, 1, 0).
pub type Cga13 = Signature<14, 1, 0>;
/// Conformal geometric algebra of 14D space, (15, 1, 0).
pub type Cga14 = Signature<15, 1, 0>;
/// Conformal geometric algebra of 15D space, (16, 1, 0).
pub type Cga15 = Signature<16, 1, 0>;
/// Conformal geometric algebra of 16D space, (17, 1, 0).
pub type Cga16 = Signature<17, 1, 0>;
/// Quadric conformal geometric algebra, (9, 6, 0), in which every quadric surface of space
/// is a vector.
pub type Qcga = Signature<9, 6, 0>;
/// Spacetime algebra, (1, 3, 0).
pub type Sta = Signature<1, 3, 0>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_time_signature_accepts_only_its_own_prefix() {
        assert_eq!(Pga3::from_prefix(None), Ok(Pga3::default()));
        assert_eq!(Pga3::from_prefix(Some("3,0,1")), Ok(Pga3::default()));
        assert_eq!(
            Pga3::from_prefix(Some("4")),
            Err(ParseError::MismatchedMetric)
        );
    }
}
