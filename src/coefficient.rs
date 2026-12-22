//! The scalar type of multivector coefficients.

use std::fmt::{Debug, Display};
use std::ops::{AddAssign, DivAssign, MulAssign, SubAssign};
use std::str::FromStr;

use num_traits::real::Real;
use smallvec::SmallVec;

/// Coefficient storage: up to 16 coefficients inline, so values up to 4D never allocate.
pub(crate) type Coefficients<T> = SmallVec<[T; INLINE]>;

/// The most coefficients stored inline.
const INLINE: usize = 16;

/// A real number type usable as a multivector coefficient, in practice `f32` or `f64`.
///
/// Implemented for every type with the listed capabilities, so it never needs an explicit impl.
///
/// # Examples
///
/// ```
/// use seagrass_math::Coefficient;
///
/// fn halve<T: Coefficient>(x: T) -> T {
///     x / (T::one() + T::one())
/// }
/// assert_eq!(halve(3.0_f32), 1.5);
/// ```
pub trait Coefficient:
    Real
    + Debug
    + Display
    + FromStr
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Send
    + Sync
    + 'static
{
}

impl<T> Coefficient for T where
    T: Real
        + Debug
        + Display
        + FromStr
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + Send
        + Sync
        + 'static
{
}

/// `len` zeros. Up to 16 are written as one fixed-size array, without a call to `memset`.
#[inline]
pub(crate) fn zeros<T: Coefficient>(len: usize) -> Coefficients<T> {
    if len <= INLINE {
        Coefficients::from_buf_and_len([T::zero(); INLINE], len)
    } else {
        Coefficients::from_elem(T::zero(), len)
    }
}

/// Converts a constant such as `0.5` or a factorial to `T`.
pub(crate) fn constant<T: Coefficient>(x: f64) -> T {
    T::from(x).expect("f32 and f64 represent every constant used by the crate")
}
