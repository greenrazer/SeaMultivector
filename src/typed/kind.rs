//! Grade parities: the kinds a typed multivector can guarantee, and the kind of a product.

use std::fmt::Debug;

use crate::blade::{BladeSet, Grades};
use crate::metric::Metric;

mod sealed {
    pub trait Sealed {}
}

/// A grade parity that a [`Typed`](crate::Typed) value guarantees: [`Even`], [`Odd`] or [`Any`].
///
/// The kind of a product follows from the kinds of its operands (see [`KindMul`]), so a motor
/// times a motor is a motor and a motor applied to a flector is a flector, checked at compile
/// time. The trait cannot be implemented outside the crate.
pub trait Kind:
    Copy + Default + Debug + PartialEq + Eq + Send + Sync + 'static + sealed::Sealed
{
    /// Whether a value storing `blades` has this kind.
    #[must_use]
    fn admits<B: BladeSet>(blades: &B) -> bool;
}

/// Only even grades: rotors, motors, and lines in projective geometric algebra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Even;

/// Only odd grades: reflections, flectors, and points and planes in projective geometric algebra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Odd;

/// No parity guarantee: a versor whose parity is not tracked, such as a general product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Any;

impl sealed::Sealed for Even {}
impl sealed::Sealed for Odd {}
impl sealed::Sealed for Any {}

impl Kind for Even {
    fn admits<B: BladeSet>(blades: &B) -> bool {
        !blades.has_any(Grades::ODD)
    }
}

impl Kind for Odd {
    fn admits<B: BladeSet>(blades: &B) -> bool {
        !blades.has_any(Grades::EVEN)
    }
}

impl Kind for Any {
    fn admits<B: BladeSet>(_: &B) -> bool {
        true
    }
}

/// The kind of a product: parities add, so even times odd is odd and odd times odd is even.
///
/// This holds for the geometric, outer and inner products and the contractions, because their
/// grades are `r + s` or `|r - s|`, which have the parity of `r + s`. [`Any`] absorbs everything.
///
/// # Examples
///
/// ```
/// use seagrass_math::{Flector, Motor, Multivector, Pga3};
///
/// let point: Flector<f64, Pga3> = Multivector::new_point(1.0, 0.0, 0.0);
/// let plane: Flector<f64, Pga3> = Multivector::new_plane(0.0, 0.0, 1.0, 0.0);
/// // A reflection times a reflection is a motion: odd times odd is even.
/// let _: Motor<f64, Pga3> = &point * &plane;
/// ```
pub trait KindMul<Rhs: Kind>: Kind {
    /// The kind of the product.
    type Output: Kind;
}

macro_rules! kind_table {
    ($($lhs:ty, $rhs:ty => $out:ty;)*) => {$(
        impl KindMul<$rhs> for $lhs {
            type Output = $out;
        }
    )*};
}

kind_table! {
    Even, Even => Even;
    Even, Odd => Odd;
    Odd, Even => Odd;
    Odd, Odd => Even;
    Even, Any => Any;
    Odd, Any => Any;
    Any, Even => Any;
    Any, Odd => Any;
    Any, Any => Any;
}

/// The kind of a product of kinds `K1` and `K2`.
pub(crate) type ProductKind<K1, K2> = <K1 as KindMul<K2>>::Output;

/// The parity the dimension of metric `M` adds to duals and regressive products: the dual of a
/// grade-k blade has grade n - k.
pub(crate) type DimensionParity<M> = <<M as Metric>::Bits as BladeSet>::Parity;
