//! Signatures chosen at runtime.

use std::fmt::{self, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::str::FromStr;

use super::metric::{self, Metric, sealed};
use crate::blade::{BladeSet, BladeTree};
use crate::error::{MetricError, ParseError};

/// A signature chosen at runtime, for algebras of the dimension of the bitset type `B`.
///
/// Three bytes. Binary operations check that both operands share the signature and panic if not.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, Dyn4, Multivector};
///
/// let metric: Dyn4 = "3,0,1".parse().unwrap();
/// assert_eq!(metric, Dyn4::try_new(3, 0, 1).unwrap());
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

impl<B> Hash for Dynamic<B> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.positive, self.negative, self.zero).hash(state);
    }
}

impl<B: BladeSet> Dynamic<B> {
    /// The signature (p, q, r).
    ///
    /// # Errors
    ///
    /// [`MetricError::WrongDimension`] if p + q + r differs from the dimension of `B`.
    pub fn try_new(p: u8, q: u8, r: u8) -> Result<Self, MetricError> {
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

impl<B> Display for Dynamic<B> {
    /// Writes `p,q,r`, the syntax [`FromStr`] reads.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{},{},{}", self.positive, self.negative, self.zero)
    }
}

impl<B: BladeSet> FromStr for Dynamic<B> {
    type Err = MetricError;

    /// Reads `p`, `p,q` or `p,q,r`; missing counts are zero.
    fn from_str(s: &str) -> Result<Self, MetricError> {
        let (p, q, r) = metric::parse_signature(s)?;
        Self::try_new(p, q, r)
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
        let (p, q, r) = metric::parse_signature(prefix.ok_or(ParseError::MissingMetric)?)?;
        Self::try_new(p, q, r).map_err(|_| ParseError::InvalidMetricDimensions)
    }
}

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
