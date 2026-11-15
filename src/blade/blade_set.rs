//! The interface every set of basis blades implements, and its crate-only half.

use std::fmt::Debug;
use std::hash::Hash;

use super::{BladeIndex, Grades};
use crate::typed::Kind;

/// The crate's side of a blade set: the slot width of its plans, its structure as a plan-cache
/// key, its plan caches and its planner, and the sign masks of the unary operations.
///
/// The trait is `pub` inside a module the crate does not export, so it can be a supertrait of
/// [`BladeSet`] without being nameable outside the crate, which seals [`BladeSet`].
pub(crate) mod sealed {
    use std::fmt::Debug;
    use std::hash::Hash;
    use std::rc::Rc;

    use smallvec::SmallVec;

    use crate::blade::{BladeIndex, Grades};
    use crate::coefficient::Coefficient;
    use crate::error::PlanError;
    use crate::plan::{Caches, Op, ProductPlan, Slot, TreePlan};

    /// Which complement or dual [`Sealed::negate_complement`] applies the signs of.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Complement {
        /// The right complement r of x, with `r ^ x = I`.
        Right,
        /// The left complement l of x, with `x ^ l = I`.
        Left,
        /// The dual `x * I⁻¹` (`inverse == false`) or the undual `x * I`, for a metric without
        /// null vectors.
        Dual {
            /// Whether this is the undual.
            inverse: bool,
        },
    }

    /// See the [module docs](self).
    pub trait Sealed: Sized {
        /// The slot type of this set's plans: `u8` for words, `u32` for trees.
        type Slot: Slot;
        /// The structure as a plan-cache key: the word itself, or a tree's words.
        type Key: Clone + Eq + Hash + Debug;

        /// The structure as a key.
        #[must_use]
        fn key(&self) -> Self::Key;

        /// Whether `key` is this structure's key, without building one.
        #[must_use]
        fn matches_key(&self, key: &Self::Key) -> bool;

        /// A key as words, for keys that cannot be generic over the set type.
        #[must_use]
        fn key_words(key: &Self::Key) -> SmallVec<[u64; 1]>;

        /// Runs `run` with this thread's plan caches for this set type.
        fn with_caches<R>(run: impl FnOnce(&Caches<Self>) -> R) -> R;

        /// The plan of `op` for operands with these blades, in the metric `signature`, keeping
        /// the output blades whose grade is in `kept`.
        ///
        /// # Errors
        ///
        /// [`PlanError::TooLarge`] if the plan would have more entries than the cap.
        fn plan_product(
            op: Op,
            kept: Grades,
            signature: [u8; 3],
            lhs: &Self,
            rhs: &Self,
        ) -> Result<ProductPlan<Self>, PlanError>;

        /// The set of the given indices, which are ascending and distinct.
        #[must_use]
        fn from_sorted(indices: impl IntoIterator<Item = BladeIndex>) -> Self;

        /// Whether the set holds `index`, which is a blade of the algebra: unlike
        /// [`BladeSet::has`](super::BladeSet::has), it does not check that.
        #[must_use]
        fn has_in_algebra(&self, index: BladeIndex) -> bool;

        /// Negates the coefficients, stored in this set's order, of the blades whose grade is in
        /// `grades`.
        fn negate_grades<T: Coefficient>(&self, coefficients: &mut [T], grades: Grades);

        /// Negates the coefficients of a value storing this set, which is a bit-reversed set, where
        /// `complement` negates them in the metric `signature`.
        fn negate_complement<T: Coefficient>(
            &self,
            coefficients: &mut [T],
            complement: Complement,
            signature: [u8; 3],
        );

        /// The cached tree form of the plan of `op` keeping the grades `kept`, which only trees
        /// have.
        ///
        /// # Errors
        ///
        /// [`PlanError::TooLarge`] if the flat plan would pass the entry cap.
        #[must_use]
        fn tree_plan(
            op: Op,
            kept: Grades,
            signature: [u8; 3],
            lhs: &Self,
            rhs: &Self,
        ) -> Option<Result<Rc<TreePlan>, PlanError>>;

        /// The cached tree form of the second product of the sandwich `M X reverse(M)` run as two
        /// products, which only trees have: `(M X) reverse(M)` for M X with blades `middle`,
        /// with M's reverse folded into its signs, keeping the grades `kept` and computing only
        /// the sandwich's `output` blades, which merged terms may have left fewer than the
        /// product's.
        ///
        /// # Errors
        ///
        /// [`PlanError::TooLarge`] if the flat plan would pass the entry cap.
        #[must_use]
        fn sandwich_tree_plan(
            kept: Grades,
            signature: [u8; 3],
            versor_and_operand: (&Self, &Self),
            middle_and_output: (&Self, &Self),
        ) -> Option<Result<Rc<TreePlan>, PlanError>>;

        /// The scalar part of the geometric product of `a` (with blades `lhs`) and `b` (with
        /// blades `rhs`), summed in ascending blade order.
        #[must_use]
        fn scalar_product<T: Coefficient>(
            lhs: &Self,
            a: &[T],
            rhs: &Self,
            b: &[T],
            signature: [u8; 3],
        ) -> T;

        /// The scalar part of `x * reverse(x)` for a value with these blades and `coefficients`.
        #[must_use]
        fn norm_squared<T: Coefficient>(&self, coefficients: &[T], signature: [u8; 3]) -> T;
    }
}

/// A set of basis blades of one algebra.
///
/// Implemented for `u8` (3D, 8 blades), `u16` (4D), `u32` (5D) and `u64` (6D), which are bitsets
/// with bit i set when the set holds the blade with [`BladeIndex`] i, and for
/// [`BladeTree<N>`](crate::BladeTree), a tree of such words for 7 to 18 dimensions. This is the
/// interface every multivector needs: membership, coefficient slots, iteration in index order,
/// set operations and selection by grade. The bitsets add the masks and bit tricks of
/// [`WordSet`](crate::WordSet). The trait cannot be implemented outside the crate.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, BladeSet, Grades};
///
/// // {1, e12, e3} in 3D.
/// let set = 0b0001_1001_u8;
/// assert!(set.has(BladeIndex::E12));
/// assert_eq!(set.count_below(BladeIndex::E3), 2); // e3's coefficient is in slot 2
/// assert_eq!(set.select(Grades::only(2)), 0b1000);
/// ```
pub trait BladeSet:
    Clone + Eq + Ord + Hash + Debug + Default + Send + Sync + 'static + sealed::Sealed
{
    /// The number of basis vectors, 3 to 18.
    const DIM: u8;
    /// The number of basis blades, 2^`DIM`.
    const BLADES: u32;

    /// The grade parity the dual and the regressive product add: [`Even`](crate::Even) in even
    /// dimensions, [`Odd`](crate::Odd) in odd ones.
    type Parity: Kind;

    /// Iterator over the blades of a set, lowest index first.
    type Blades<'set>: Iterator<Item = BladeIndex> + ExactSizeIterator + Clone
    where
        Self: 'set;

    /// The set holding only the scalar blade.
    #[must_use]
    fn scalar() -> Self;

    /// The set holding only `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` uses a basis vector beyond the algebra's dimension.
    #[must_use]
    fn from_index(index: BladeIndex) -> Self;

    /// Whether the set holds `index`.
    #[must_use]
    fn has(&self, index: BladeIndex) -> bool;

    /// Whether the set is empty.
    #[must_use]
    fn is_empty(&self) -> bool;

    /// The number of blades in the set.
    #[must_use]
    fn count_ones(&self) -> u32;

    /// The number of blades in the set with index below `index`, which is the coefficient slot of
    /// `index` in a multivector with these blades.
    #[must_use]
    fn count_below(&self, index: BladeIndex) -> u32;

    /// The blades in ascending order.
    #[must_use]
    fn iter(&self) -> Self::Blades<'_>;

    /// The blades of either set.
    #[must_use]
    fn union(&self, other: &Self) -> Self;

    /// The blades of both sets.
    #[must_use]
    fn intersection(&self, other: &Self) -> Self;

    /// The blades of `self` that `other` does not hold.
    #[must_use]
    fn difference(&self, other: &Self) -> Self;

    /// Every blade i replaced by its complement 2^n - 1 - i, which reverses the order of the
    /// blades.
    #[must_use]
    fn reverse_bits(&self) -> Self;

    /// The blades whose grade is in `grades`.
    #[must_use]
    fn select(&self, grades: Grades) -> Self;

    /// Whether the set holds a blade whose grade is in `grades`.
    #[must_use]
    fn has_any(&self, grades: Grades) -> bool;
}
