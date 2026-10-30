//! Sets of basis blades: the interface every multivector needs, and the word tricks that compute
//! the product structure of 3D to 6D algebras.

use std::fmt::Debug;
use std::hash::Hash;
use std::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, ShlAssign, Shr,
    ShrAssign,
};
use std::rc::Rc;

use smallvec::SmallVec;

use super::tables::{self, GRADE_SETS};
use super::{BladeIndex, Grades};
use crate::coefficient::Coefficient;
use crate::error::PlanError;
use crate::metric::{ProductConstants, pseudoscalar_inverse_negative};
use crate::plan::tree_plan::TreePlan;
use crate::plan::{Caches, Op, ProductPlan};
use crate::typed::{Even, Kind, Odd};

/// The crate's side of a blade set: the slot width of its plans, its structure as a plan-cache
/// key, its plan caches and its planner, and the sign masks of the unary operations.
///
/// The trait is `pub` inside a module the crate does not export, so it can be a supertrait of
/// [`BladeSet`] without being nameable outside the crate, which seals [`BladeSet`].
pub(crate) mod sealed {
    use super::*;
    use crate::plan::Slot;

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
        fn key(&self) -> Self::Key;

        /// Whether `key` is this structure's key, without building one.
        fn matches_key(&self, key: &Self::Key) -> bool;

        /// A key as words, for keys that cannot be generic over the set type.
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
        fn from_sorted(indices: impl IntoIterator<Item = BladeIndex>) -> Self;

        /// Whether the set holds `index`, which is a blade of the algebra: unlike
        /// [`BladeSet::has`], it does not check that.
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
        fn sandwich_tree_plan(
            kept: Grades,
            signature: [u8; 3],
            versor_and_operand: (&Self, &Self),
            middle_and_output: (&Self, &Self),
        ) -> Option<Result<Rc<TreePlan>, PlanError>>;

        /// The scalar part of the geometric product of `a` (with blades `lhs`) and `b` (with
        /// blades `rhs`), summed in ascending blade order.
        fn scalar_product<T: Coefficient>(
            lhs: &Self,
            a: &[T],
            rhs: &Self,
            b: &[T],
            signature: [u8; 3],
        ) -> T;

        /// The scalar part of `x * reverse(x)` for a value with these blades and `coefficients`.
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
/// [`WordSet`]. The trait cannot be implemented outside the crate.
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

    /// The grade parity the dual and the regressive product add: [`Even`] in even dimensions,
    /// [`Odd`] in odd ones.
    type Parity: Kind;

    /// Iterator over the blades of a set, lowest index first.
    type Blades<'a>: Iterator<Item = BladeIndex> + ExactSizeIterator + Clone
    where
        Self: 'a;

    /// The set holding only the scalar blade.
    fn scalar() -> Self;

    /// The set holding only `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` uses a basis vector beyond the algebra's dimension.
    fn from_index(index: BladeIndex) -> Self;

    /// Whether the set holds `index`.
    fn has(&self, index: BladeIndex) -> bool;

    /// Whether the set is empty.
    fn is_empty(&self) -> bool;

    /// The number of blades in the set.
    fn count_ones(&self) -> u32;

    /// The number of blades in the set with index below `index`, which is the coefficient slot of
    /// `index` in a multivector with these blades.
    fn count_below(&self, index: BladeIndex) -> u32;

    /// The blades in ascending order.
    fn iter(&self) -> Self::Blades<'_>;

    /// The blades of either set.
    fn union(&self, other: &Self) -> Self;

    /// The blades of both sets.
    fn intersection(&self, other: &Self) -> Self;

    /// The blades of `self` that `other` does not hold.
    fn difference(&self, other: &Self) -> Self;

    /// Every blade i replaced by its complement 2^n - 1 - i, which reverses the order of the
    /// blades.
    fn reverse_bits(&self) -> Self;

    /// The blades whose grade is in `grades`.
    fn select(&self, grades: Grades) -> Self;

    /// Whether the set holds a blade whose grade is in `grades`.
    fn has_any(&self, grades: Grades) -> bool;
}

/// A set of blades of a 3D to 6D algebra as one machine word, with the sign masks of the algebra
/// and the bit tricks that find which blade pairs of two multivectors land on each output blade.
///
/// Implemented for `u8`, `u16`, `u32` and `u64`. Bit i is set when the set holds the blade with
/// [`BladeIndex`] i, so the set operations are the bit operations. The tricks also run on the
/// words of each level of a [`BladeTree`](crate::BladeTree), with a level's own constants.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, BladeSet, WordSet};
///
/// // {1, e12, e3} in 3D, then every blade multiplied by e2 at once.
/// let set = 0b0001_1001_u8;
/// assert_eq!(set.times_vector(2), 0b0100_0110); // {e1, e2, e23}
/// assert_eq!(<u8 as WordSet>::GRADE[2], 0b0110_1000);
/// ```
pub trait WordSet:
    BladeSet
    + Copy
    + sealed::Sealed<Slot = u8, Key = u64>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
    + BitAndAssign
    + BitOrAssign
    + BitXorAssign
    + ShlAssign<u32>
    + ShrAssign<u32>
{
    /// The empty set.
    const EMPTY: Self;
    /// The set holding only the scalar blade.
    const SCALAR: Self;
    /// Every blade.
    const ALL: Self;
    /// Blades of even grade.
    const EVEN: Self;
    /// Blades of odd grade.
    const ODD: Self;
    /// Blades that reversion negates.
    const REVERSE_SIGNS: Self;
    /// Blades that grade involution negates.
    const INVOLUTE_SIGNS: Self;
    /// Blades that Clifford conjugation negates.
    const CONJUGATE_SIGNS: Self;
    /// Output blades the right complement negates after bit reversal.
    const RIGHT_COMPLEMENT_SIGNS: Self;
    /// Output blades the left complement negates after bit reversal.
    const LEFT_COMPLEMENT_SIGNS: Self;
    /// Output blades the dual negates after bit reversal, for a metric without negative or null
    /// vectors.
    const DUAL_SIGNS: Self;
    /// `GRADE[g]` holds the blades of grade g.
    const GRADE: [Self; 7];
    /// `CONTAINS[k]` holds the blades that contain e(k); `CONTAINS[0]` is every blade.
    const CONTAINS: [Self; 7];
    /// `EXCLUDES[k]` holds the blades without e(k).
    const EXCLUDES: [Self; 7];
    /// `REORDER[k]` holds the blades that contain a vector numbered above k.
    const REORDER: [Self; 7];

    /// The index of the lowest blade in the set; `BLADES` when the set is empty.
    fn trailing_zeros(self) -> u32;
    /// The low `BLADES` bits of a 6D mask.
    fn from_u64(bits: u64) -> Self;
    /// The bits as a `u64`.
    fn to_u64(self) -> u64;
    /// The blades with index below `index`.
    fn below(index: BladeIndex) -> Self;

    /// The blades of a set of grades 0 to 6.
    #[inline]
    fn of_grades(grades: Grades) -> Self {
        Self::from_u64(GRADE_SETS[grades.low_seven()])
    }

    /// Multiplies every blade in the set by basis vector e(`vector`), ignoring signs.
    ///
    /// Multiplying by e(k) flips bit k - 1 of every index, which swaps neighbouring groups of
    /// 2^(k-1) bits of the set: blades that contain e(k) move down and lose it, the rest move up
    /// and gain it. For example `{1, e12, e3} * e2` swaps groups of 2 bits:
    /// `0b0001_1001` becomes `0b0100_0110`, which is `{e1, e2, e23}`.
    ///
    /// # Panics
    ///
    /// Panics if `vector` is 0.
    #[inline]
    fn times_vector(self, vector: u8) -> Self {
        assert_ne!(vector, 0, "basis vectors are numbered from 1");
        let contains = Self::CONTAINS[vector as usize];
        let shift = 1 << (vector - 1);
        ((self & !contains) << shift) | ((self & contains) >> shift)
    }

    /// The sub-blades of `index`: the blades whose vectors all lie in `index`.
    ///
    /// Built by doubling: start from {1} and, for each vector at bit k of `index`, add a copy of
    /// the set shifted by 2^k, which adds that vector to every blade so far.
    #[inline]
    fn sub_blades(index: BladeIndex) -> Self {
        let mut out = Self::SCALAR;
        for position in index.positions() {
            out ^= out << (1_u32 << position);
        }
        out
    }

    /// The blades that contain none of the vectors of `index`.
    #[inline]
    fn without_any(index: BladeIndex) -> Self {
        let mut out = Self::ALL;
        for position in index.positions() {
            out &= Self::EXCLUDES[position as usize + 1];
        }
        out
    }

    /// The blades that contain every vector of `index`.
    #[inline]
    fn with_all(index: BladeIndex) -> Self {
        let mut out = Self::ALL;
        for position in index.positions() {
            out &= Self::CONTAINS[position as usize + 1];
        }
        out
    }

    /// For output blade `output`, the left blades x whose pair (x, x XOR `output`) has a
    /// negative reordering sign.
    #[inline]
    fn reorder_signs(output: BladeIndex) -> Self {
        let mut out = Self::REVERSE_SIGNS;
        for position in output.positions() {
            out ^= Self::REORDER[position as usize + 1];
        }
        out
    }

    /// For output blade `output`, the left blades x whose pair gets a factor -1 from the metric:
    /// every negative vector outside `output` lies in both blades of the pair when it lies in x,
    /// and squares to -1.
    #[inline]
    fn metric_signs(output: BladeIndex, negative_vectors: BladeIndex) -> Self {
        let squared = !output & negative_vectors;
        let mut out = Self::EMPTY;
        for position in squared.positions() {
            out ^= Self::CONTAINS[position as usize + 1];
        }
        out
    }

    /// The full sign mask of the pairs landing on `output`: reordering and metric signs.
    #[inline]
    fn product_signs(output: BladeIndex, negative_vectors: BladeIndex) -> Self {
        Self::reorder_signs(output) ^ Self::metric_signs(output, negative_vectors)
    }

    /// The sign mask for the dual (`inverse == false`) or undual in a metric without null vectors.
    #[inline]
    fn dual_signs(
        inverse: bool,
        pseudoscalar_inverse_negative: bool,
        negative_vectors: BladeIndex,
    ) -> Self {
        let mut out = Self::DUAL_SIGNS;
        if !inverse && pseudoscalar_inverse_negative {
            out = !out;
        }
        for position in negative_vectors.positions() {
            out ^= !Self::CONTAINS[position as usize + 1];
        }
        out
    }

    /// The blades of the product structure of a blade set with one blade `index` on its left,
    /// skipping pairs that share a null vector (one numbered above `non_null`).
    #[inline]
    fn geometric_structure_blade(self, index: BladeIndex, non_null: u8) -> Self {
        let mut out = self;
        for position in index.positions() {
            let vector = position + 1;
            out = out.times_vector(vector);
            if vector > non_null {
                out &= Self::CONTAINS[vector as usize];
            }
        }
        out
    }

    /// The blades the geometric product of two sets can produce.
    #[inline]
    fn geometric_structure(self, rhs: Self, non_null: u8) -> Self {
        let mut out = Self::EMPTY;
        for index in self.iter() {
            out |= rhs.geometric_structure_blade(index, non_null);
        }
        out
    }

    /// The blades `index ⌋ y` can produce for y in this set.
    #[inline]
    fn left_contraction_structure_blade(self, index: BladeIndex, non_null: u8) -> Self {
        if index.has_vector_above(non_null) {
            return Self::EMPTY;
        }
        let mut out = self >> index.bits();
        for position in index.positions() {
            out &= !Self::CONTAINS[position as usize + 1];
        }
        out
    }

    /// The blades the left contraction of two sets can produce.
    #[inline]
    fn left_contraction_structure(self, rhs: Self, non_null: u8) -> Self {
        let mut out = Self::EMPTY;
        for index in self.iter() {
            out |= rhs.left_contraction_structure_blade(index, non_null);
        }
        out
    }

    /// The blades the right contraction of two sets can produce.
    #[inline]
    fn right_contraction_structure(self, rhs: Self, non_null: u8) -> Self {
        rhs.left_contraction_structure(self, non_null)
    }

    /// The blades the inner product (left plus right contraction) of two sets can produce.
    #[inline]
    fn inner_structure(self, rhs: Self, non_null: u8) -> Self {
        self.left_contraction_structure(rhs, non_null)
            | self.right_contraction_structure(rhs, non_null)
    }

    /// The blades `index ∧ y` can produce for y in this set.
    #[inline]
    fn outer_structure_blade(self, index: BladeIndex) -> Self {
        let mut out = self << index.bits();
        for position in index.positions() {
            out &= Self::CONTAINS[position as usize + 1];
        }
        out
    }

    /// The blades the outer product of two sets can produce.
    #[inline]
    fn outer_structure(self, rhs: Self) -> Self {
        let mut out = Self::EMPTY;
        for index in self.iter() {
            out |= rhs.outer_structure_blade(index);
        }
        out
    }

    /// For a right operand with these blades, the left blades x whose partner `x XOR output` is
    /// in the set and whose pair does not vanish on a null vector: the pairs of a geometric
    /// product that land on `output`. `non_null` holds the vectors that are not null.
    ///
    /// Multiplying the set by `output` moves each partner onto x; ANDing with the sub-blades of
    /// `output | non_null` drops pairs that share a null vector.
    #[inline]
    fn geometric_pairs(self, output: BladeIndex, non_null: BladeIndex) -> Self {
        let mut out = self;
        for position in output.positions() {
            out = out.times_vector(position + 1);
        }
        out & Self::sub_blades(output | non_null)
    }

    /// The left blades x whose pair `x ⌋ (x + output)` is in the set and does not vanish.
    ///
    /// Every partner is `x + output`, so one right shift by `output` lines them all up.
    #[inline]
    fn left_contraction_pairs(self, output: BladeIndex, non_null: BladeIndex) -> Self {
        let shifted = (self >> output.bits()) & Self::without_any(output);
        shifted & Self::sub_blades(output | non_null)
    }

    /// The left blades x whose pair `x ⌊ (x - output)` is in the set and does not vanish.
    #[inline]
    fn right_contraction_pairs(self, output: BladeIndex, non_null: BladeIndex) -> Self {
        let shifted = (self << output.bits()) & Self::with_all(output);
        shifted & Self::sub_blades(output | non_null)
    }

    /// For the bit-reversed blades of a right operand, the left blades x whose pair
    /// `x ∧ (output - x)` is in the set.
    ///
    /// Reversal sends y to `MAX - y`, which turns the reflection `y = output - x` into a right
    /// shift by `MAX - output`.
    #[inline]
    fn outer_pairs(self, output: BladeIndex) -> Self {
        let max = Self::BLADES - 1;
        (self >> (max - output.bits())) & Self::sub_blades(output)
    }
}

/// Negates the coefficients, stored in the order of `set`, of the blades in `mask`.
#[inline]
fn negate_masked<W: WordSet, T: Coefficient>(set: W, coefficients: &mut [T], mask: W) {
    for index in (set & mask).iter() {
        let slot = set.count_below(index) as usize;
        coefficients[slot] = -coefficients[slot];
    }
}

/// The low bits of seven 6D masks as a narrower bitset type, optionally complemented.
macro_rules! truncate {
    ($ty:ty, $masks:expr, $complement:expr) => {{
        let mut out = [0 as $ty; 7];
        let mut k = 0;
        while k < 7 {
            out[k] = if $complement {
                !($masks[k] as $ty)
            } else {
                $masks[k] as $ty
            };
            k += 1;
        }
        out
    }};
}

macro_rules! impl_word_set {
    ($($ty:ty => $dim:literal, $parity:ty;)*) => {$(
        impl BladeSet for $ty {
            const DIM: u8 = $dim;
            const BLADES: u32 = <$ty>::BITS;

            type Parity = $parity;
            type Blades<'a> = SetBlades<$ty>;

            #[inline]
            fn scalar() -> Self {
                1
            }

            #[inline]
            fn from_index(index: BladeIndex) -> Self {
                assert!(index.bits() < Self::BLADES, "blade {index} is outside the algebra");
                1 << index.bits()
            }

            #[inline]
            fn has(&self, index: BladeIndex) -> bool {
                index.bits() < Self::BLADES && *self >> index.bits() & 1 == 1
            }

            #[inline]
            fn is_empty(&self) -> bool {
                *self == 0
            }

            #[inline]
            fn count_ones(&self) -> u32 {
                <$ty>::count_ones(*self)
            }

            #[inline]
            fn count_below(&self, index: BladeIndex) -> u32 {
                (*self & Self::below(index)).count_ones()
            }

            #[inline]
            fn iter(&self) -> SetBlades<$ty> {
                SetBlades(*self)
            }

            #[inline]
            fn union(&self, other: &Self) -> Self {
                *self | *other
            }

            #[inline]
            fn intersection(&self, other: &Self) -> Self {
                *self & *other
            }

            #[inline]
            fn difference(&self, other: &Self) -> Self {
                *self & !*other
            }

            #[inline]
            fn reverse_bits(&self) -> Self {
                <$ty>::reverse_bits(*self)
            }

            #[inline]
            fn select(&self, grades: Grades) -> Self {
                *self & Self::of_grades(grades)
            }

            #[inline]
            fn has_any(&self, grades: Grades) -> bool {
                *self & Self::of_grades(grades) != 0
            }
        }

        impl WordSet for $ty {
            const EMPTY: Self = 0;
            const SCALAR: Self = 1;
            const ALL: Self = <$ty>::MAX;
            const EVEN: Self = tables::EVEN as $ty;
            const ODD: Self = !tables::EVEN as $ty;
            const REVERSE_SIGNS: Self = tables::REVERSE_SIGNS as $ty;
            const INVOLUTE_SIGNS: Self = !tables::EVEN as $ty;
            const CONJUGATE_SIGNS: Self = tables::CONJUGATE_SIGNS as $ty;
            const RIGHT_COMPLEMENT_SIGNS: Self = tables::right_complement_signs($dim) as $ty;
            const LEFT_COMPLEMENT_SIGNS: Self = tables::left_complement_signs($dim) as $ty;
            const DUAL_SIGNS: Self = tables::dual_signs($dim) as $ty;
            const GRADE: [Self; 7] = truncate!($ty, tables::GRADE, false);
            const CONTAINS: [Self; 7] = truncate!($ty, tables::CONTAINS, false);
            const EXCLUDES: [Self; 7] = truncate!($ty, tables::CONTAINS, true);
            const REORDER: [Self; 7] = truncate!($ty, tables::REORDER, false);

            #[inline]
            fn trailing_zeros(self) -> u32 {
                <$ty>::trailing_zeros(self)
            }

            #[inline]
            fn from_u64(bits: u64) -> Self {
                bits as $ty
            }

            #[inline]
            fn to_u64(self) -> u64 {
                u64::from(self)
            }

            #[inline]
            fn below(index: BladeIndex) -> Self {
                (1 as $ty).checked_shl(index.bits()).unwrap_or(0).wrapping_sub(1)
            }
        }

        impl sealed::Sealed for $ty {
            type Slot = u8;
            type Key = u64;

            #[inline]
            fn key(&self) -> u64 {
                u64::from(*self)
            }

            #[inline]
            fn matches_key(&self, key: &u64) -> bool {
                u64::from(*self) == *key
            }

            fn key_words(key: &u64) -> SmallVec<[u64; 1]> {
                smallvec::smallvec![*key]
            }

            #[inline]
            fn with_caches<R>(run: impl FnOnce(&Caches<Self>) -> R) -> R {
                thread_local! {
                    static CACHES: Caches<$ty> = Caches::default();
                }
                CACHES.with(run)
            }

            fn tree_plan(
                _: Op,
                _: Grades,
                _: [u8; 3],
                _: &Self,
                _: &Self,
            ) -> Option<Result<Rc<TreePlan>, PlanError>> {
                None
            }

            fn sandwich_tree_plan(
                _: Grades,
                _: [u8; 3],
                _: (&Self, &Self),
                _: (&Self, &Self),
            ) -> Option<Result<Rc<TreePlan>, PlanError>> {
                None
            }

            fn plan_product(
                op: Op,
                kept: Grades,
                signature: [u8; 3],
                lhs: &Self,
                rhs: &Self,
            ) -> Result<ProductPlan<Self>, PlanError> {
                Ok(ProductPlan::build_words(
                    op,
                    kept,
                    ProductConstants::from_signature(signature),
                    *lhs,
                    *rhs,
                ))
            }

            #[inline]
            fn from_sorted(indices: impl IntoIterator<Item = BladeIndex>) -> Self {
                indices
                    .into_iter()
                    .fold(0, |set, index| set | Self::from_index(index))
            }

            #[inline]
            fn has_in_algebra(&self, index: BladeIndex) -> bool {
                debug_assert!(index.bits() < Self::BLADES, "blade {index} is outside the algebra");
                *self >> index.bits() & 1 == 1
            }

            #[inline]
            fn negate_grades<T: Coefficient>(&self, coefficients: &mut [T], grades: Grades) {
                negate_masked(*self, coefficients, Self::of_grades(grades));
            }

            #[inline]
            fn negate_complement<T: Coefficient>(
                &self,
                coefficients: &mut [T],
                complement: sealed::Complement,
                signature: [u8; 3],
            ) {
                let signs = match complement {
                    sealed::Complement::Right => Self::RIGHT_COMPLEMENT_SIGNS,
                    sealed::Complement::Left => Self::LEFT_COMPLEMENT_SIGNS,
                    sealed::Complement::Dual { inverse } => Self::dual_signs(
                        inverse,
                        pseudoscalar_inverse_negative(signature),
                        ProductConstants::from_signature(signature).negative,
                    ),
                };
                negate_masked(*self, coefficients, signs);
            }

            #[inline]
            fn scalar_product<T: Coefficient>(
                lhs: &Self,
                a: &[T],
                rhs: &Self,
                b: &[T],
                signature: [u8; 3],
            ) -> T {
                let constants = ProductConstants::from_signature(signature);
                // Only a blade times itself lands on the scalar, and only when it holds no null
                // vector.
                let pairs = *lhs & *rhs & Self::sub_blades(constants.non_null);
                let signs = Self::product_signs(BladeIndex::SCALAR, constants.negative);
                let mut out = T::zero();
                for x in pairs.iter() {
                    let c = a[lhs.count_below(x) as usize] * b[rhs.count_below(x) as usize];
                    out += if signs.has_in_algebra(x) { -c } else { c };
                }
                out
            }

            #[inline]
            fn norm_squared<T: Coefficient>(&self, coefficients: &[T], signature: [u8; 3]) -> T {
                let constants = ProductConstants::from_signature(signature);
                let signs = Self::product_signs(BladeIndex::SCALAR, constants.negative)
                    ^ Self::REVERSE_SIGNS;
                let squares_to_nonzero = Self::sub_blades(constants.non_null);
                let mut out = T::zero();
                for (x, &c) in self.iter().zip(coefficients) {
                    if squares_to_nonzero.has_in_algebra(x) {
                        out += if signs.has_in_algebra(x) { -(c * c) } else { c * c };
                    }
                }
                out
            }
        }
    )*};
}

impl_word_set! {
    u8 => 3, Odd;
    u16 => 4, Even;
    u32 => 5, Odd;
    u64 => 6, Even;
}

/// Iterator over the blades of a [`WordSet`], lowest index first.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, BladeSet};
///
/// let blades: Vec<BladeIndex> = 0b0100_1001_u8.iter().collect();
/// assert_eq!(blades, [BladeIndex::SCALAR, BladeIndex::E12, BladeIndex::E23]);
/// ```
#[derive(Debug, Clone)]
pub struct SetBlades<W>(W);

impl<W: WordSet> Iterator for SetBlades<W> {
    type Item = BladeIndex;

    #[inline]
    fn next(&mut self) -> Option<BladeIndex> {
        if self.0 == W::EMPTY {
            return None;
        }
        let index = self.0.trailing_zeros();
        self.0 ^= W::SCALAR << index;
        // The bit position of a word is below 64, so the index is in range without a check.
        Some(BladeIndex(index))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count_ones() as usize;
        (n, Some(n))
    }
}

impl<W: WordSet> ExactSizeIterator for SetBlades<W> {}

#[cfg(test)]
mod tests {
    use super::sealed::Sealed;
    use super::*;

    #[test]
    fn selects_blades_by_grade() {
        let set = u16::MAX;
        assert_eq!(set.select(Grades::only(3)), <u16 as WordSet>::GRADE[3]);
        assert_eq!(set.select(Grades::EVEN), <u16 as WordSet>::EVEN);
        assert_eq!(
            set.select(Grades::REVERSION),
            <u16 as WordSet>::REVERSE_SIGNS
        );
        assert!(!0b0110_u8.has_any(Grades::EVEN));
        assert!(0b0111_u8.has_any(Grades::EVEN));
    }

    #[test]
    fn negates_coefficients_by_grade() {
        // {1, e1, e12}: reversion negates e12, the third coefficient.
        let set = 0b1011_u8;
        let mut coefficients = [1.0, 2.0, 3.0];
        set.negate_grades(&mut coefficients, Grades::REVERSION);
        assert_eq!(coefficients, [1.0, 2.0, -3.0]);
    }

    #[test]
    fn set_operations_and_slots() {
        let (a, b) = (0b1011_u8, 0b0110_u8);
        assert_eq!(a.union(&b), 0b1111);
        assert_eq!(a.intersection(&b), 0b0010);
        assert_eq!(a.difference(&b), 0b1001);
        assert_eq!(a.count_below(BladeIndex::E12), 2);
        assert_eq!(u8::from_sorted([BladeIndex::E1, BladeIndex::E12]), 0b1010);
        assert!(!a.has(BladeIndex::E1234));
    }
}
