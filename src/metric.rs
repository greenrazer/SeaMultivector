//! Metric signatures: how many basis vectors square to +1, -1 and 0.

use std::fmt;
use std::marker::PhantomData;
use std::str::FromStr;

use crate::blade::{BladeIndex, BladeSet, BladeTree};
use crate::error::{MetricError, ParseError};

mod sealed {
    pub trait Sealed {}

    /// The blade set of a compile-time signature's dimension: the one item each supported
    /// signature implements, so that the methods of [`Metric`](super::Metric) are written once.
    pub trait Dimension {
        type Bits: super::BladeSet;
    }
}

/// A metric signature (p, q, r): p basis vectors square to +1, q to -1 and r to 0.
///
/// Basis vectors are ordered positive, then negative, then null, so in (3, 0, 1) the null vector
/// is e4 (the vector many PGA texts call e0). The dimension p + q + r picks the bitset type
/// [`Metric::Bits`]. The trait is implemented by [`Signature`], fixed at compile time, and
/// [`Dynamic`], chosen at runtime, and cannot be implemented outside the crate.
///
/// # Examples
///
/// ```
/// use seagrass_math::prelude::*;
///
/// let sta = Dyn4::new(1, 3, 0).unwrap();
/// assert_eq!((sta.positive(), sta.negative(), sta.zero()), (1, 3, 0));
/// assert_eq!(Pga3::default().to_string(), "3,0,1");
/// ```
pub trait Metric:
    Copy + PartialEq + fmt::Debug + fmt::Display + Send + Sync + 'static + sealed::Sealed
{
    /// The bitset type that holds a set of blades of this dimension.
    type Bits: BladeSet;

    /// The number of basis vectors that square to +1.
    fn positive(&self) -> u8;

    /// The number of basis vectors that square to -1.
    fn negative(&self) -> u8;

    /// The number of basis vectors that square to 0.
    fn zero(&self) -> u8;

    /// The number of basis vectors, p + q + r.
    fn dimensions(&self) -> u8 {
        Self::Bits::DIM
    }

    /// The metric of a parsed value, from the `p,q,r` text before `>` if there is one.
    ///
    /// # Errors
    ///
    /// [`ParseError::MissingMetric`] when a runtime metric has no prefix,
    /// [`ParseError::InvalidMetric`] or [`ParseError::InvalidMetricDimensions`] when the prefix is
    /// not a signature of this dimension, and [`ParseError::MismatchedMetric`] when it differs
    /// from a compile-time signature.
    fn from_prefix(prefix: Option<&str>) -> Result<Self, ParseError>;
}

/// The counts and masks the product loops need from a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProductConstants {
    /// p + q: vectors numbered above this are null.
    pub(crate) non_null_count: u8,
    /// The blade holding every non-null vector.
    pub(crate) non_null: BladeIndex,
    /// The blade holding every negative vector.
    pub(crate) negative: BladeIndex,
}

impl ProductConstants {
    /// The constants of the signature `[p, q, r]`.
    #[inline]
    pub(crate) fn from_signature([p, q, _]: [u8; 3]) -> Self {
        let non_null_count = p + q;
        let non_null = BladeIndex::first_vectors(non_null_count);
        let positive = BladeIndex::first_vectors(p);
        Self {
            non_null_count,
            non_null,
            negative: non_null ^ positive,
        }
    }
}

/// The levels of a blade tree: the n basis vectors cut into chunks of at most six from e1 up,
/// chunk c holding vectors 6c + 1 to 6c + `widths[c]`. Vectors are ordered positive, negative,
/// null, so each chunk is an algebra of its own with a sub-signature read off the whole one, and
/// the word tricks run on a chunk with that sub-signature's constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Chunks {
    /// The vectors in each chunk; 0 for a chunk a smaller algebra does not have.
    pub(crate) widths: [u8; 3],
    /// Each chunk's sub-signature `[p, q, r]`.
    pub(crate) signatures: [[u8; 3]; 3],
    /// Each chunk's product constants, with vectors numbered from 1 within the chunk.
    pub(crate) constants: [ProductConstants; 3],
}

impl Chunks {
    /// The chunks of an algebra of `dim` vectors, 7 to 18, with signature `[p, q, r]`.
    pub(crate) fn of(dim: u8, [p, q, _]: [u8; 3]) -> Self {
        let mut widths = [0; 3];
        let mut signatures = [[0; 3]; 3];
        for c in 0..3 {
            let start = 6 * c as u8;
            let width = dim.saturating_sub(start).min(6);
            let end = start + width;
            // The vectors of [lo, hi) that fall in this chunk.
            let within = |lo: u8, hi: u8| hi.min(end).saturating_sub(lo.max(start));
            widths[c] = width;
            signatures[c] = [within(0, p), within(p, p + q), within(p + q, dim)];
        }
        Self {
            widths,
            signatures,
            constants: signatures.map(ProductConstants::from_signature),
        }
    }
}

/// The signature `[p, q, r]` of a metric.
#[inline]
pub(crate) fn signature<M: Metric>(metric: &M) -> [u8; 3] {
    [metric.positive(), metric.negative(), metric.zero()]
}

/// Whether the pseudoscalar's inverse is its negation: I * I = -1 when the reversion swaps of I
/// plus its negative vectors are odd.
pub(crate) fn pseudoscalar_inverse_negative([p, q, r]: [u8; 3]) -> bool {
    let n = u32::from(p + q + r);
    (n * (n - 1) / 2 + u32::from(q)) % 2 == 1
}

/// Parses `p`, `p,q` or `p,q,r`; missing counts are zero.
pub(crate) fn parse_signature(s: &str) -> Result<(u8, u8, u8), MetricError> {
    if s.trim().is_empty() {
        return Err(MetricError::MissingNumPositive);
    }
    let mut parts = s.split(',').map(str::trim);
    let mut count = |err| {
        parts
            .next()
            .map(|t| t.parse::<u8>().map_err(|_| err))
            .transpose()
    };
    let p = count(MetricError::InvalidNumPositive)?.unwrap_or(0);
    let q = count(MetricError::InvalidNumNegative)?.unwrap_or(0);
    let r = count(MetricError::InvalidNumZero)?.unwrap_or(0);
    if parts.next().is_some() {
        return Err(MetricError::InvalidMetricLength);
    }
    Ok((p, q, r))
}

/// A signature fixed at compile time; a zero-sized type.
///
/// Implemented for every p + q + r from 3 to 18. Operations between values of different
/// signatures do not compile, and the metric costs nothing at runtime. From 7 dimensions up, the
/// blade set is a [`BladeTree`].
///
/// # Examples
///
/// ```
/// use seagrass_math::prelude::*;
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

impl<const P: u8, const Q: u8, const R: u8> fmt::Display for Signature<P, Q, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
            Some(s) if parse_signature(s)? == (P, Q, R) => Ok(Self),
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
// 7 to 18 dimensions, 1,246 signatures, generated by a script.
mod signatures;

/// A signature chosen at runtime, for algebras of the dimension of the bitset type `B`.
///
/// Three bytes. Binary operations check that both operands share the signature and panic if not.
///
/// # Examples
///
/// ```
/// use seagrass_math::prelude::*;
///
/// let metric: Dyn4 = "3,0,1".parse().unwrap();
/// assert_eq!(metric, Dyn4::new(3, 0, 1).unwrap());
/// let e1 = Multivector::<f64, Dyn4>::basis(metric, BladeIndex::E1);
/// assert_eq!(e1.to_string(), "3,0,1>e1");
/// ```
#[derive(Debug)]
pub struct Dynamic<B> {
    positive: u8,
    negative: u8,
    zero: u8,
    bits: PhantomData<B>,
}

// Written out rather than derived: a derive would ask the same of the blade-set type, and a
// `BladeTree` is not `Copy`.
impl<B> Clone for Dynamic<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B> Copy for Dynamic<B> {}

impl<B> PartialEq for Dynamic<B> {
    fn eq(&self, other: &Self) -> bool {
        (self.positive, self.negative, self.zero) == (other.positive, other.negative, other.zero)
    }
}

impl<B> Eq for Dynamic<B> {}

impl<B> std::hash::Hash for Dynamic<B> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (self.positive, self.negative, self.zero).hash(state);
    }
}

impl<B: BladeSet> Dynamic<B> {
    /// The signature (p, q, r).
    ///
    /// # Errors
    ///
    /// [`MetricError::WrongDimension`] if p + q + r differs from the dimension of `B`.
    pub fn new(p: u8, q: u8, r: u8) -> Result<Self, MetricError> {
        let found = u16::from(p) + u16::from(q) + u16::from(r);
        if found != u16::from(B::DIM) {
            return Err(MetricError::WrongDimension {
                expected: B::DIM,
                found: found.min(255) as u8,
            });
        }
        Ok(Self {
            positive: p,
            negative: q,
            zero: r,
            bits: PhantomData,
        })
    }
}

impl<B> fmt::Display for Dynamic<B> {
    /// Writes `p,q,r`, the syntax [`FromStr`] reads.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{},{}", self.positive, self.negative, self.zero)
    }
}

impl<B: BladeSet> FromStr for Dynamic<B> {
    type Err = MetricError;

    /// Reads `p`, `p,q` or `p,q,r`; missing counts are zero.
    fn from_str(s: &str) -> Result<Self, MetricError> {
        let (p, q, r) = parse_signature(s)?;
        Self::new(p, q, r)
    }
}

impl<B> sealed::Sealed for Dynamic<B> {}

impl<B: BladeSet> Metric for Dynamic<B> {
    type Bits = B;

    #[inline]
    fn positive(&self) -> u8 {
        self.positive
    }

    #[inline]
    fn negative(&self) -> u8 {
        self.negative
    }

    #[inline]
    fn zero(&self) -> u8 {
        self.zero
    }

    fn from_prefix(prefix: Option<&str>) -> Result<Self, ParseError> {
        let (p, q, r) = parse_signature(prefix.ok_or(ParseError::MissingMetric)?)?;
        Self::new(p, q, r).map_err(|_| ParseError::InvalidMetricDimensions)
    }
}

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
/// A runtime signature of dimension 3.
pub type Dyn3 = Dynamic<u8>;
/// A runtime signature of dimension 4.
pub type Dyn4 = Dynamic<u16>;
/// A runtime signature of dimension 5.
pub type Dyn5 = Dynamic<u32>;
/// A runtime signature of dimension 6.
pub type Dyn6 = Dynamic<u64>;
/// A runtime signature of dimension 7.
pub type Dyn7 = Dynamic<BladeTree<7>>;
/// A runtime signature of dimension 8.
pub type Dyn8 = Dynamic<BladeTree<8>>;
/// A runtime signature of dimension 9.
pub type Dyn9 = Dynamic<BladeTree<9>>;
/// A runtime signature of dimension 10.
pub type Dyn10 = Dynamic<BladeTree<10>>;
/// A runtime signature of dimension 11.
pub type Dyn11 = Dynamic<BladeTree<11>>;
/// A runtime signature of dimension 12.
pub type Dyn12 = Dynamic<BladeTree<12>>;
/// A runtime signature of dimension 13.
pub type Dyn13 = Dynamic<BladeTree<13>>;
/// A runtime signature of dimension 14.
pub type Dyn14 = Dynamic<BladeTree<14>>;
/// A runtime signature of dimension 15.
pub type Dyn15 = Dynamic<BladeTree<15>>;
/// A runtime signature of dimension 16.
pub type Dyn16 = Dynamic<BladeTree<16>>;
/// A runtime signature of dimension 17.
pub type Dyn17 = Dynamic<BladeTree<17>>;
/// A runtime signature of dimension 18.
pub type Dyn18 = Dynamic<BladeTree<18>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_signatures_and_reports_each_error() {
        assert_eq!(parse_signature("3"), Ok((3, 0, 0)));
        assert_eq!(parse_signature(" 1, 3 "), Ok((1, 3, 0)));
        assert_eq!(parse_signature("3,0,1"), Ok((3, 0, 1)));
        let cases = [
            ("", MetricError::MissingNumPositive),
            ("a", MetricError::InvalidNumPositive),
            ("3,b", MetricError::InvalidNumNegative),
            ("3,0,c", MetricError::InvalidNumZero),
            ("3,0,1,0", MetricError::InvalidMetricLength),
        ];
        for (s, err) in cases {
            assert_eq!(parse_signature(s), Err(err), "{s:?}");
        }
    }

    #[test]
    fn product_constants_mark_null_and_negative_vectors() {
        let c = ProductConstants::from_signature(signature(&Signature::<2, 1, 1>));
        assert_eq!(c.non_null_count, 3);
        assert_eq!(c.non_null, BladeIndex::E123);
        assert_eq!(c.negative, BladeIndex::E3);
    }

    #[test]
    fn chunks_carry_their_sub_signatures() {
        let cases = [
            ([18, 0, 0], [6, 6, 6], [[6, 0, 0], [6, 0, 0], [6, 0, 0]]),
            ([17, 1, 0], [6, 6, 6], [[6, 0, 0], [6, 0, 0], [5, 1, 0]]),
            ([16, 0, 1], [6, 6, 5], [[6, 0, 0], [6, 0, 0], [4, 0, 1]]),
            ([9, 6, 0], [6, 6, 3], [[6, 0, 0], [3, 3, 0], [0, 3, 0]]),
            ([12, 3, 1], [6, 6, 4], [[6, 0, 0], [6, 0, 0], [0, 3, 1]]),
            ([3, 2, 2], [6, 1, 0], [[3, 2, 1], [0, 0, 1], [0, 0, 0]]),
        ];
        for (signature, widths, signatures) in cases {
            let dim = signature.iter().sum();
            let chunks = Chunks::of(dim, signature);
            assert_eq!(chunks.widths, widths, "{signature:?}");
            assert_eq!(chunks.signatures, signatures, "{signature:?}");
        }
        let chunks = Chunks::of(15, [9, 6, 0]);
        assert_eq!(chunks.constants[1].negative, BladeIndex::new(0b111_000));
        assert_eq!(chunks.constants[2].non_null_count, 3);
    }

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
