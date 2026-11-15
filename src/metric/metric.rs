//! The metric trait, and the counts and masks the product loops read from a metric.

use std::fmt::{Debug, Display};

use crate::blade::{BladeIndex, BladeSet};
use crate::error::{MetricError, ParseError};

/// Traits that only the crate's metrics implement.
pub(super) mod sealed {
    use crate::blade::BladeSet;

    /// Seals [`Metric`](super::Metric).
    pub trait Sealed {}

    /// The blade set of a compile-time signature's dimension: the one item each supported
    /// signature implements, so that the methods of [`Metric`](super::Metric) are written once.
    pub trait Dimension {
        type Bits: BladeSet;
    }
}

/// A metric signature (p, q, r): p basis vectors square to +1, q to -1 and r to 0.
///
/// Basis vectors are ordered positive, then negative, then null, so in (3, 0, 1) the null vector
/// is e4 (the vector many PGA texts call e0). The dimension p + q + r picks the bitset type
/// [`Metric::Bits`]. The trait is implemented by [`Signature`](crate::Signature), fixed at
/// compile time, and [`Dynamic`](crate::Dynamic), chosen at runtime, and cannot be implemented
/// outside the crate.
///
/// # Examples
///
/// ```
/// use seagrass_math::{Dyn4, Metric, Pga3};
///
/// let sta = Dyn4::try_new(1, 3, 0).unwrap();
/// assert_eq!((sta.positive(), sta.negative(), sta.zero()), (1, 3, 0));
/// assert_eq!(Pga3::default().to_string(), "3,0,1");
/// ```
pub trait Metric:
    Copy + PartialEq + Debug + Display + Send + Sync + 'static + sealed::Sealed
{
    /// The bitset type that holds a set of blades of this dimension.
    type Bits: BladeSet;

    /// The number of basis vectors that square to +1.
    #[must_use]
    fn positive(&self) -> u8;

    /// The number of basis vectors that square to -1.
    #[must_use]
    fn negative(&self) -> u8;

    /// The number of basis vectors that square to 0.
    #[must_use]
    fn zero(&self) -> u8;

    /// The number of basis vectors, p + q + r.
    #[must_use]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::Signature;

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
}
