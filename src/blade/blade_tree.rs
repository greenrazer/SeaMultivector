//! Blade sets of 7 to 18 dimensions: a tree of 64-bit words, one level per chunk of six vectors.

use std::cmp::Ordering;
use std::fmt::{self, Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::{iter, slice};

use smallvec::SmallVec;

use super::sealed::{Complement, Sealed};
use super::tables::{
    DUAL_BY_WIDTH, GRADE_SETS, LEFT_COMPLEMENT_BY_WIDTH, RIGHT_COMPLEMENT_BY_WIDTH,
};
use super::{BladeIndex, BladeSet, Grades, WordSet};
use crate::coefficient::Coefficient;
use crate::error::PlanError;
use crate::metric::{self, Chunks};
use crate::plan::{Caches, ENTRY_CAP, Op, ProductPlan, TreePlan, tree as planner};
use crate::typed::{Even, Odd};

/// A set of blades of an N-dimensional algebra, 7 ≤ N ≤ 18, as a tree of 64-bit words.
///
/// The basis vectors are cut into chunks of at most six from e1 up: chunk 0 holds e1 to e6,
/// chunk 1 e7 to e12, chunk 2 the rest. A blade index splits the same way into its chunk blades
/// I₀, I₁ and I₂, which are its 6-bit fields, and the tree has one level of words per chunk. A leaf
/// word holds the chunk-0 blades of the stored blades whose upper chunk blades are the leaf's; a
/// word one level up has one bit per chunk-1 blade with a leaf below it, and the top word one per
/// chunk-2 blade with a word below it. Twelve dimensions are two levels, eighteen three.
///
/// Every word is a blade set of a ≤6D algebra, so the bit tricks of [`WordSet`] run on each level
/// unchanged, and products are planned from today's cached 6D plans at the leaves. Words are kept
/// level by level in index order, which is the tree's depth-first order, so the slot of a blade is
/// found with three popcounts, and coefficients stay one flat array in index order.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, BladeSet, BladeTree, Grades};
///
/// // e1, e2, e7 and e1 ∧ e13 in 18D.
/// let e1_13 = BladeIndex::new(1 | 1 << 12);
/// let set = BladeTree::<18>::from_index(BladeIndex::E1)
///     .union(&BladeTree::from_index(BladeIndex::E2))
///     .union(&BladeTree::from_index(BladeIndex::new(1 << 6)))
///     .union(&BladeTree::from_index(e1_13));
/// assert_eq!(set.count_ones(), 4);
/// assert_eq!(set.count_below(e1_13), 3);
/// assert_eq!(set.select(Grades::only(2)), BladeTree::from_index(e1_13));
/// assert_eq!(set.iter().last(), Some(e1_13));
/// ```
#[derive(Clone)]
pub struct BladeTree<const N: u8> {
    /// The words top-down: the top word, then with three levels one middle word per set bit of the
    /// top word, then one leaf per set bit of the level above, each level in index order. No word
    /// below the top is empty, so equal sets have equal words.
    words: SmallVec<[u64; 4]>,
    /// With three levels, for each middle word the number of leaves under the middle words before
    /// it, then their total; after that, for each leaf the number of blades in the leaves before
    /// it, then their total.
    counts: SmallVec<[u32; 4]>,
}

/// The blades of a word with index below `k`, for `k` below 64.
#[inline]
fn below(k: u32) -> u64 {
    (1 << k) - 1
}

/// Whether bit `k` of `word` is set.
#[inline]
fn bit(word: u64, k: u32) -> bool {
    word >> k & 1 == 1
}

/// The chunk blades of a leaf's ancestors: chunk 1 in bits 0 to 5 and chunk 2 in bits 6 to 11, the
/// index bits above chunk 0.
fn upper_parts(upper: u32) -> (u32, u32) {
    (upper & 63, upper >> 6)
}

impl<const N: u8> BladeTree<N> {
    /// Rejects trees of a dimension the crate does not support, when the tree is first built.
    const VALID: () = assert!(N >= 7 && N <= 18, "a blade tree has 7 to 18 dimensions");

    /// Whether the tree has three levels rather than two.
    const THREE_LEVELS: bool = N > 12;

    /// The tree with these leaves: `(upper, word)` pairs in ascending order of `upper`, the index
    /// bits above chunk 0, with non-empty words.
    pub(crate) fn from_leaves(leaves: impl IntoIterator<Item = (u32, u64)>) -> Self {
        let () = Self::VALID;
        let mut top = 0_u64;
        let mut middles: SmallVec<[u64; 8]> = SmallVec::new();
        let mut middle_prefix: SmallVec<[u32; 8]> = SmallVec::new();
        let mut leaves_out: SmallVec<[u64; 8]> = SmallVec::new();
        let mut leaf_offsets: SmallVec<[u32; 8]> = SmallVec::new();
        let mut blades = 0;
        for (upper, word) in leaves {
            debug_assert_ne!(word, 0, "a leaf holds a blade");
            let (chunk1, chunk2) = upper_parts(upper);
            if Self::THREE_LEVELS {
                if !bit(top, chunk2) {
                    top |= 1 << chunk2;
                    middles.push(0);
                    middle_prefix.push(leaves_out.len() as u32);
                }
                *middles.last_mut().expect("a middle word per top bit") |= 1 << chunk1;
            } else {
                debug_assert_eq!(chunk2, 0, "two levels have no chunk 2");
                top |= 1 << chunk1;
            }
            leaf_offsets.push(blades);
            blades += word.count_ones();
            leaves_out.push(word);
        }
        let mut words = SmallVec::with_capacity(1 + middles.len() + leaves_out.len());
        words.push(top);
        words.extend(middles);
        words.extend(leaves_out.iter().copied());
        let mut counts = SmallVec::new();
        if Self::THREE_LEVELS {
            counts.extend(middle_prefix);
            counts.push(leaves_out.len() as u32);
        }
        counts.extend(leaf_offsets);
        counts.push(blades);
        Self { words, counts }
    }

    /// The number of middle words: one per bit of the top word with three levels, none with two.
    fn middle_count(&self) -> usize {
        if Self::THREE_LEVELS {
            self.words[0].count_ones() as usize
        } else {
            0
        }
    }

    /// The leaf words, in index order.
    pub(crate) fn leaf_words(&self) -> &[u64] {
        &self.words[1 + self.middle_count()..]
    }

    /// The number of blades in the leaves before each leaf, then their total.
    pub(crate) fn leaf_offsets(&self) -> &[u32] {
        let start = if Self::THREE_LEVELS {
            self.middle_count() + 1
        } else {
            0
        };
        &self.counts[start..]
    }

    /// The leaves in index order, with the upper chunk blades of each.
    pub(crate) fn leaves(&self) -> impl ExactSizeIterator<Item = (u32, u64)> + Clone + '_ {
        Uppers::new(self).zip(self.leaf_words().iter().copied())
    }

    /// The top word: chunk 2 with three levels, chunk 1 with two.
    pub(crate) fn top(&self) -> u64 {
        self.words[0]
    }

    /// The middle word under top bit `chunk2`, with the number of leaves before it, for three
    /// levels; `None` if the top word does not hold the bit.
    pub(crate) fn middle(&self, chunk2: u32) -> Option<(u64, u32)> {
        let top = self.words[0];
        if !bit(top, chunk2) {
            return None;
        }
        let j = (top & below(chunk2)).count_ones() as usize;
        Some((self.words[1 + j], self.counts[j]))
    }

    /// The leaf whose upper chunk blades are `upper`, and whether it exists; when it does not, the
    /// number of leaves before where it would be.
    fn find_leaf(&self, upper: u32) -> (usize, bool) {
        let top = self.words[0];
        let (chunk1, chunk2) = upper_parts(upper);
        if !Self::THREE_LEVELS {
            let before = (top & below(chunk1)).count_ones() as usize;
            return (before, bit(top, chunk1));
        }
        let j = (top & below(chunk2)).count_ones() as usize;
        let before = self.counts[j] as usize;
        if !bit(top, chunk2) {
            return (before, false);
        }
        let middle = self.words[1 + j];
        let before = before + (middle & below(chunk1)).count_ones() as usize;
        (before, bit(middle, chunk1))
    }

    /// The word of the leaf whose upper chunk blades are `upper`; 0 if there is none.
    pub(crate) fn leaf_word(&self, upper: u32) -> u64 {
        match self.find_leaf(upper) {
            (k, true) => self.leaf_words()[k],
            _ => 0,
        }
    }

    /// The tree of the leaves of `self` and `other` combined by `op`, which maps an absent leaf to
    /// 0 and drops leaves that come out empty.
    fn combine(&self, other: &Self, op: impl Fn(u64, u64) -> u64) -> Self {
        let mut a = self.leaves().peekable();
        let mut b = other.leaves().peekable();
        Self::from_leaves(iter::from_fn(|| {
            loop {
                let (upper, word) = match (a.peek().copied(), b.peek().copied()) {
                    (None, None) => return None,
                    (Some((ua, wa)), Some((ub, wb))) if ua == ub => {
                        a.next();
                        b.next();
                        (ua, op(wa, wb))
                    }
                    (Some((ua, wa)), Some((ub, _))) if ua < ub => {
                        a.next();
                        (ua, op(wa, 0))
                    }
                    (Some((ua, wa)), None) => {
                        a.next();
                        (ua, op(wa, 0))
                    }
                    (_, Some((ub, wb))) => {
                        b.next();
                        (ub, op(0, wb))
                    }
                };
                if word != 0 {
                    return Some((upper, word));
                }
            }
        }))
    }

    /// The blades of a leaf whose ancestors contribute `upper`'s vectors, among those of `grades`.
    fn grade_mask(upper: u32, grades: Grades) -> u64 {
        GRADE_SETS[grades.shifted_down(upper.count_ones()).low_seven()]
    }

    /// The chunks of this dimension with signature `signature`.
    fn chunks(signature: [u8; 3]) -> Chunks {
        Chunks::of(N, signature)
    }

    /// For each leaf with upper chunk blades `upper`, the chunk-0 blades whose sign `complement`
    /// flips: the chunk's own mask, flipped for odd chunk-0 grades and for the whole leaf by the
    /// signs between chunks, which depend only on the grades above.
    ///
    /// The blades r here are the result, complements of the blades x the value stored. For the right
    /// complement `r ∧ x = I`; by the identity behind the tree, `r ∧ x` is the product of the
    /// chunks' `r_c ∧ x_c = ±I_c` times (−1)^κ with κ = Σ_{c<c'} |x_c|·|r_c'| and
    /// |x_c| = w_c − |r_c|. The left complement and the dual follow the same way, the dual with
    /// each chunk's negative vectors that x holds and r does not.
    fn complement_mask(
        chunks: &Chunks,
        complement: Complement,
        signature: [u8; 3],
        upper: u32,
    ) -> u64 {
        let [_, w1, w2] = chunks.widths.map(u32::from);
        let (r1, r2) = upper_parts(upper);
        let (g1, g2) = (r1.count_ones(), r2.count_ones());
        let odd = <u64 as WordSet>::ODD;
        let (mask, odd_flip, constant) = match complement {
            Complement::Right => (
                RIGHT_COMPLEMENT_BY_WIDTH[6],
                (g1 + g2) % 2 == 1,
                ((w1 - g1) * g2 % 2 == 1)
                    ^ bit(RIGHT_COMPLEMENT_BY_WIDTH[w1 as usize], r1)
                    ^ bit(RIGHT_COMPLEMENT_BY_WIDTH[w2 as usize], r2),
            ),
            Complement::Left => (
                LEFT_COMPLEMENT_BY_WIDTH[6],
                (w1 - g1 + w2 - g2) % 2 == 1,
                (g1 * (w2 - g2) % 2 == 1)
                    ^ bit(LEFT_COMPLEMENT_BY_WIDTH[w1 as usize], r1)
                    ^ bit(LEFT_COMPLEMENT_BY_WIDTH[w2 as usize], r2),
            ),
            Complement::Dual { inverse } => {
                let negatives = |c: usize, r: u32| {
                    (chunks.constants[c].negative.bits() & !r).count_ones() % 2 == 1
                };
                let mut mask = DUAL_BY_WIDTH[6];
                for position in chunks.constants[0].negative.positions() {
                    mask ^= !<u64 as WordSet>::CONTAINS[position as usize + 1];
                }
                let constant = bit(DUAL_BY_WIDTH[w1 as usize], r1)
                    ^ bit(DUAL_BY_WIDTH[w2 as usize], r2)
                    ^ negatives(1, r1)
                    ^ negatives(2, r2)
                    ^ (w1 * (w2 - g2) % 2 == 1)
                    ^ (!inverse && metric::pseudoscalar_inverse_negative(signature));
                (mask, false, constant)
            }
        };
        let mask = if odd_flip { mask ^ odd } else { mask };
        if constant { !mask } else { mask }
    }

    /// Negates `coefficients[slot]` for each blade of `word & mask`, the leaf's slots from `offset`.
    fn negate_leaf<T: Coefficient>(coefficients: &mut [T], word: u64, offset: u32, mask: u64) {
        let mut flip = word & mask;
        while flip != 0 {
            let k = flip.trailing_zeros();
            flip &= flip - 1;
            let slot = (offset + (word & below(k)).count_ones()) as usize;
            coefficients[slot] = -coefficients[slot];
        }
    }
}

impl<const N: u8> Default for BladeTree<N> {
    /// The empty set.
    fn default() -> Self {
        Self::from_leaves([])
    }
}

impl<const N: u8> PartialEq for BladeTree<N> {
    /// Equal sets have equal words, since no word below the top is empty.
    fn eq(&self, other: &Self) -> bool {
        self.words == other.words
    }
}

impl<const N: u8> Eq for BladeTree<N> {}

impl<const N: u8> PartialOrd for BladeTree<N> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const N: u8> Ord for BladeTree<N> {
    /// An order of the words, level by level; it is not the order of the sets as numbers.
    fn cmp(&self, other: &Self) -> Ordering {
        self.words.cmp(&other.words)
    }
}

impl<const N: u8> Hash for BladeTree<N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.words.hash(state);
    }
}

impl<const N: u8> Debug for BladeTree<N> {
    /// Lists the blades, as in `BladeTree<18> {1, e1, e1_13}`.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        struct Name(BladeIndex);
        impl Debug for Name {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                Display::fmt(&self.0, f)
            }
        }
        write!(f, "BladeTree<{N}> ")?;
        f.debug_set()
            .entries(TreeBlades::new(self).map(Name))
            .finish()
    }
}

/// The upper chunk blades of each leaf of a tree, in index order.
#[derive(Debug, Clone)]
struct Uppers<'tree> {
    /// The top bits not yet visited.
    top: u64,
    /// The middle words not yet visited, with three levels.
    middles: &'tree [u64],
    /// The bits not yet visited of the current middle word.
    middle: u64,
    /// The chunk-2 blade of the current middle word.
    chunk2: u32,
    /// The leaves not yet visited.
    remaining: usize,
    three_levels: bool,
}

impl<'tree> Uppers<'tree> {
    fn new<const N: u8>(tree: &'tree BladeTree<N>) -> Self {
        let middles = tree.middle_count();
        Self {
            top: tree.words[0],
            middles: &tree.words[1..1 + middles],
            middle: 0,
            chunk2: 0,
            remaining: tree.leaf_words().len(),
            three_levels: BladeTree::<N>::THREE_LEVELS,
        }
    }
}

impl Iterator for Uppers<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        if !self.three_levels {
            if self.top == 0 {
                return None;
            }
            let chunk1 = self.top.trailing_zeros();
            self.top &= self.top - 1;
            self.remaining -= 1;
            return Some(chunk1);
        }
        while self.middle == 0 {
            let (&middle, rest) = self.middles.split_first()?;
            self.chunk2 = self.top.trailing_zeros();
            self.top &= self.top - 1;
            self.middle = middle;
            self.middles = rest;
        }
        let chunk1 = self.middle.trailing_zeros();
        self.middle &= self.middle - 1;
        self.remaining -= 1;
        Some(self.chunk2 << 6 | chunk1)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Uppers<'_> {}

/// Iterator over the blades of a [`BladeTree`], lowest index first.
///
/// # Examples
///
/// ```
/// use seagrass_math::{BladeIndex, BladeSet, BladeTree};
///
/// let set = BladeTree::<12>::from_index(BladeIndex::new(1 << 11)).union(&BladeTree::scalar());
/// let blades: Vec<String> = set.iter().map(|b| b.to_string()).collect();
/// assert_eq!(blades, ["1", "e_12"]);
/// ```
#[derive(Debug, Clone)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct TreeBlades<'tree> {
    uppers: Uppers<'tree>,
    leaves: slice::Iter<'tree, u64>,
    /// The index bits above chunk 0 of the current leaf, shifted into place.
    upper: u32,
    /// The bits not yet visited of the current leaf.
    leaf: u64,
    remaining: usize,
}

impl<'tree> TreeBlades<'tree> {
    fn new<const N: u8>(tree: &'tree BladeTree<N>) -> Self {
        Self {
            uppers: Uppers::new(tree),
            leaves: tree.leaf_words().iter(),
            upper: 0,
            leaf: 0,
            remaining: *tree.counts.last().expect("a total") as usize,
        }
    }
}

impl Iterator for TreeBlades<'_> {
    type Item = BladeIndex;

    #[inline]
    fn next(&mut self) -> Option<BladeIndex> {
        while self.leaf == 0 {
            self.leaf = *self.leaves.next()?;
            self.upper = self.uppers.next().expect("an upper part per leaf") << 6;
        }
        let k = self.leaf.trailing_zeros();
        self.leaf &= self.leaf - 1;
        self.remaining -= 1;
        // The words of a tree only hold blades of its algebra, so no check is needed.
        Some(BladeIndex(self.upper | k))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for TreeBlades<'_> {}

/// The set interface and the crate's side of it for one dimension, with the parity its duals add.
macro_rules! impl_blade_tree {
    ($($n:literal => $parity:ty;)*) => {$(
        impl BladeSet for BladeTree<$n> {
            const DIM: u8 = $n;
            const BLADES: u32 = 1 << $n;

            type Parity = $parity;
            type Blades<'tree> = TreeBlades<'tree>;

            fn scalar() -> Self {
                Self::from_leaves([(0, 1)])
            }

            fn from_index(index: BladeIndex) -> Self {
                assert!(index.bits() < Self::BLADES, "blade {index} is outside the algebra");
                Self::from_leaves([(index.bits() >> 6, 1 << (index.bits() & 63))])
            }

            #[inline]
            fn has(&self, index: BladeIndex) -> bool {
                if index.bits() >= Self::BLADES {
                    return false;
                }
                let (leaf, found) = self.find_leaf(index.bits() >> 6);
                found && bit(self.leaf_words()[leaf], index.bits() & 63)
            }

            #[inline]
            fn is_empty(&self) -> bool {
                self.words[0] == 0
            }

            #[inline]
            fn count_ones(&self) -> u32 {
                *self.counts.last().expect("a total")
            }

            #[inline]
            fn count_below(&self, index: BladeIndex) -> u32 {
                if index.bits() >= Self::BLADES {
                    return self.count_ones();
                }
                let (leaf, found) = self.find_leaf(index.bits() >> 6);
                let before = self.leaf_offsets()[leaf];
                if found {
                    before + (self.leaf_words()[leaf] & below(index.bits() & 63)).count_ones()
                } else {
                    before
                }
            }

            fn iter(&self) -> TreeBlades<'_> {
                TreeBlades::new(self)
            }

            fn union(&self, other: &Self) -> Self {
                self.combine(other, |a, b| a | b)
            }

            fn intersection(&self, other: &Self) -> Self {
                self.combine(other, |a, b| a & b)
            }

            fn difference(&self, other: &Self) -> Self {
                self.combine(other, |a, b| a & !b)
            }

            fn reverse_bits(&self) -> Self {
                // Each chunk blade goes to its complement within its chunk, which reverses the
                // order of the leaves and the bits of each.
                let chunks = Chunks::of($n, [$n, 0, 0]);
                let [_, w1, w2] = chunks.widths.map(u32::from);
                let flip = ((1_u32 << w2) - 1) << 6 | ((1 << w1) - 1);
                let leaves: SmallVec<[(u32, u64); 8]> = self.leaves().collect();
                Self::from_leaves(
                    leaves
                        .into_iter()
                        .rev()
                        .map(|(upper, word)| (upper ^ flip, word.reverse_bits())),
                )
            }

            fn select(&self, grades: Grades) -> Self {
                Self::from_leaves(self.leaves().filter_map(|(upper, word)| {
                    let word = word & Self::grade_mask(upper, grades);
                    (word != 0).then_some((upper, word))
                }))
            }

            fn has_any(&self, grades: Grades) -> bool {
                self.leaves()
                    .any(|(upper, word)| word & Self::grade_mask(upper, grades) != 0)
            }
        }

        impl Sealed for BladeTree<$n> {
            type Slot = u32;
            type Key = SmallVec<[u64; 4]>;

            fn key(&self) -> SmallVec<[u64; 4]> {
                self.words.clone()
            }

            #[inline]
            fn matches_key(&self, key: &SmallVec<[u64; 4]>) -> bool {
                self.words[..] == key[..]
            }

            fn key_words(key: &SmallVec<[u64; 4]>) -> SmallVec<[u64; 1]> {
                key.iter().copied().collect()
            }

            fn with_caches<R>(run: impl FnOnce(&Caches<Self>) -> R) -> R {
                thread_local! {
                    static CACHES: Caches<BladeTree<$n>> = Caches::default();
                }
                CACHES.with(run)
            }

            fn plan_product(
                op: Op,
                kept: Grades,
                signature: [u8; 3],
                lhs: &Self,
                rhs: &Self,
            ) -> Result<ProductPlan<Self>, PlanError> {
                planner::plan_product(op, kept, signature, lhs, rhs, ENTRY_CAP)
            }

            fn tree_plan(
                op: Op,
                kept: Grades,
                signature: [u8; 3],
                lhs: &Self,
                rhs: &Self,
            ) -> Option<Result<Rc<TreePlan>, PlanError>> {
                Some(Self::with_caches(|caches| {
                    caches.tree.borrow_mut().get_shared(op, kept, signature, lhs, rhs, || {
                        TreePlan::build(op, kept, signature, lhs, rhs, ENTRY_CAP)
                    })
                }))
            }

            fn sandwich_tree_plan(
                kept: Grades,
                signature: [u8; 3],
                (versor, operand): (&Self, &Self),
                (middle, output): (&Self, &Self),
            ) -> Option<Result<Rc<TreePlan>, PlanError>> {
                // Cached under the sandwich's own operands, which determine the other two sets.
                Some(Self::with_caches(|caches| {
                    caches.tree.borrow_mut().get_shared(
                        Op::Sandwich,
                        kept,
                        signature,
                        versor,
                        operand,
                        || {
                            TreePlan::build_within(
                                Op::Geometric,
                                kept,
                                signature,
                                (middle, versor),
                                Some(output),
                                ENTRY_CAP,
                            )
                            .map(|plan| plan.with_rhs_reversed(versor))
                        },
                    )
                }))
            }

            fn from_sorted(indices: impl IntoIterator<Item = BladeIndex>) -> Self {
                let mut indices = indices.into_iter().peekable();
                Self::from_leaves(iter::from_fn(|| {
                    let first = indices.next()?;
                    assert!(first.bits() < Self::BLADES, "blade {first} is outside the algebra");
                    let upper = first.bits() >> 6;
                    let mut word = 1_u64 << (first.bits() & 63);
                    while let Some(index) = indices.next_if(|i| i.bits() >> 6 == upper) {
                        word |= 1 << (index.bits() & 63);
                    }
                    Some((upper, word))
                }))
            }

            #[inline]
            fn has_in_algebra(&self, index: BladeIndex) -> bool {
                self.has(index)
            }

            fn negate_grades<T: Coefficient>(&self, coefficients: &mut [T], grades: Grades) {
                for ((upper, word), &offset) in self.leaves().zip(self.leaf_offsets()) {
                    Self::negate_leaf(coefficients, word, offset, Self::grade_mask(upper, grades));
                }
            }

            fn negate_complement<T: Coefficient>(
                &self,
                coefficients: &mut [T],
                complement: Complement,
                signature: [u8; 3],
            ) {
                let chunks = Self::chunks(signature);
                for ((upper, word), &offset) in self.leaves().zip(self.leaf_offsets()) {
                    let mask = Self::complement_mask(&chunks, complement, signature, upper);
                    Self::negate_leaf(coefficients, word, offset, mask);
                }
            }

            fn scalar_product<T: Coefficient>(
                lhs: &Self,
                a: &[T],
                rhs: &Self,
                b: &[T],
                signature: [u8; 3],
            ) -> T {
                let chunks = Self::chunks(signature);
                let [c0, c1, c2] = chunks.constants;
                // The sign of x_c x_c in chunk c: its reversion sign and its negative vectors.
                let square = |c: crate::metric::ProductConstants| {
                    <u64 as WordSet>::product_signs(BladeIndex::SCALAR, c.negative)
                };
                let (leaf_signs, signs1, signs2) = (square(c0), square(c1), square(c2));
                let leaf_non_null = <u64 as WordSet>::sub_blades(c0.non_null);
                let (lhs_offsets, rhs_offsets) = (lhs.leaf_offsets(), rhs.leaf_offsets());
                let mut out = T::zero();
                let mut rhs_leaves = rhs.leaves().enumerate().peekable();
                for (k, (upper, a_word)) in lhs.leaves().enumerate() {
                    while rhs_leaves.next_if(|(_, (u, _))| *u < upper).is_some() {}
                    let Some((l, (_, b_word))) = rhs_leaves.next_if(|(_, (u, _))| *u == upper)
                    else {
                        continue;
                    };
                    let (x1, x2) = upper_parts(upper);
                    // A null vector above makes every blade of the leaf square to zero.
                    if x1 & !c1.non_null.bits() != 0 || x2 & !c2.non_null.bits() != 0 {
                        continue;
                    }
                    let (g1, g2) = (x1.count_ones(), x2.count_ones());
                    // κ(x, x) = |x0|(|x1| + |x2|) + |x1||x2|, with the chunk signs above.
                    let constant = bit(signs1, x1) ^ bit(signs2, x2) ^ (g1 * g2 % 2 == 1);
                    let mut mask = leaf_signs;
                    if (g1 + g2) % 2 == 1 {
                        mask ^= <u64 as WordSet>::ODD;
                    }
                    if constant {
                        mask = !mask;
                    }
                    let mut common = a_word & b_word & leaf_non_null;
                    while common != 0 {
                        let x = common.trailing_zeros();
                        common &= common - 1;
                        let i = lhs_offsets[k] + (a_word & below(x)).count_ones();
                        let j = rhs_offsets[l] + (b_word & below(x)).count_ones();
                        let c = a[i as usize] * b[j as usize];
                        out += if bit(mask, x) { -c } else { c };
                    }
                }
                out
            }

            fn norm_squared<T: Coefficient>(&self, coefficients: &[T], signature: [u8; 3]) -> T {
                let chunks = Self::chunks(signature);
                let [c0, c1, c2] = chunks.constants;
                let leaf_signs = <u64 as WordSet>::metric_signs(BladeIndex::SCALAR, c0.negative);
                let leaf_non_null = <u64 as WordSet>::sub_blades(c0.non_null);
                let mut out = T::zero();
                for ((upper, word), &offset) in self.leaves().zip(self.leaf_offsets()) {
                    let (x1, x2) = upper_parts(upper);
                    if x1 & !c1.non_null.bits() != 0 || x2 & !c2.non_null.bits() != 0 {
                        continue;
                    }
                    // A blade times its reverse is the product of its vectors' squares.
                    let negatives = (x1 & c1.negative.bits()).count_ones()
                        + (x2 & c2.negative.bits()).count_ones();
                    let mask = if negatives % 2 == 1 { !leaf_signs } else { leaf_signs };
                    let mut rest = word;
                    let mut slot = offset as usize;
                    while rest != 0 {
                        let x = rest.trailing_zeros();
                        rest &= rest - 1;
                        if bit(leaf_non_null, x) {
                            let c = coefficients[slot];
                            out += if bit(mask, x) { -(c * c) } else { c * c };
                        }
                        slot += 1;
                    }
                }
                out
            }
        }
    )*};
}

impl_blade_tree! {
    7 => Odd;
    8 => Even;
    9 => Odd;
    10 => Even;
    11 => Odd;
    12 => Even;
    13 => Odd;
    14 => Even;
    15 => Odd;
    16 => Even;
    17 => Odd;
    18 => Even;
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// A small deterministic generator, so failures reproduce.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// A random blade of grade at most `grade` in `dim` dimensions.
        fn blade(&mut self, dim: u8, grade: u32) -> u32 {
            let mut bits = 0;
            for _ in 0..self.below(u64::from(grade) + 1) {
                bits |= 1 << self.below(u64::from(dim));
            }
            bits
        }

        /// Three shapes of set: blades of low grade, dense blocks in a few leaves, and random
        /// indices.
        fn set(&mut self, dim: u8) -> BTreeSet<u32> {
            let mut out = BTreeSet::new();
            match self.below(3) {
                0 => {
                    for _ in 0..self.below(40) {
                        out.insert(self.blade(dim, 4));
                    }
                }
                1 => {
                    for _ in 0..1 + self.below(3) {
                        let upper = (self.next() as u32 & ((1 << dim) - 1)) & !63;
                        let word = self.next() & self.next();
                        for k in 0..64 {
                            if word >> k & 1 == 1 {
                                out.insert(upper | k);
                            }
                        }
                    }
                }
                _ => {
                    for _ in 0..self.below(60) {
                        out.insert(self.next() as u32 & ((1 << dim) - 1));
                    }
                }
            }
            out
        }
    }

    fn tree<const N: u8>(set: &BTreeSet<u32>) -> BladeTree<N>
    where
        BladeTree<N>: BladeSet,
    {
        BladeTree::from_sorted(set.iter().map(|&b| BladeIndex::new(b)))
    }

    fn model<const N: u8>(tree: &BladeTree<N>) -> BTreeSet<u32>
    where
        BladeTree<N>: BladeSet,
    {
        tree.iter().map(BladeIndex::bits).collect()
    }

    /// Every operation agrees with a `BTreeSet` of indices.
    fn check<const N: u8>(cases: usize)
    where
        BladeTree<N>: BladeSet,
    {
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15 ^ u64::from(N));
        let all = (1_u32 << N) - 1;
        for case in 0..cases {
            let (a, b) = (rng.set(N), rng.set(N));
            let (ta, tb) = (tree::<N>(&a), tree::<N>(&b));
            let what = format!("{N}D case {case}");
            assert_eq!(model(&ta), a, "{what}: iteration");
            assert_eq!(ta.count_ones() as usize, a.len(), "{what}: count");
            assert_eq!(ta.iter().len(), a.len(), "{what}: exact size");
            assert_eq!(ta.is_empty(), a.is_empty(), "{what}: empty");
            for _ in 0..20 {
                let probe = match rng.below(2) {
                    0 if !a.is_empty() => {
                        *a.iter().nth(rng.below(a.len() as u64) as usize).unwrap()
                    }
                    _ => rng.next() as u32 & all,
                };
                let index = BladeIndex::new(probe);
                assert_eq!(ta.has(index), a.contains(&probe), "{what}: has {probe}");
                let rank = a.range(..probe).count() as u32;
                assert_eq!(ta.count_below(index), rank, "{what}: count_below {probe}");
            }
            assert_eq!(model(&ta.union(&tb)), &a | &b, "{what}: union");
            assert_eq!(
                model(&ta.intersection(&tb)),
                &a & &b,
                "{what}: intersection"
            );
            let difference = ta.difference(&tb);
            assert_eq!(model(&difference), &a - &b, "{what}: difference");
            // A difference that empties leaves leaves no empty words behind.
            assert_eq!(
                difference,
                tree::<N>(&(&a - &b)),
                "{what}: canonical difference"
            );
            assert_eq!(
                ta.difference(&ta),
                BladeTree::default(),
                "{what}: empty difference"
            );
            let reversed: BTreeSet<u32> = a.iter().map(|x| x ^ all).collect();
            assert_eq!(model(&ta.reverse_bits()), reversed, "{what}: reverse");
            for grades in [
                Grades::EVEN,
                Grades::REVERSION,
                Grades::only(2),
                Grades::ODD,
            ] {
                let kept: BTreeSet<u32> = a
                    .iter()
                    .copied()
                    .filter(|x| grades.contains(x.count_ones()))
                    .collect();
                assert_eq!(model(&ta.select(grades)), kept, "{what}: select {grades:?}");
                assert_eq!(ta.has_any(grades), !kept.is_empty(), "{what}: has_any");
                let mut coefficients: Vec<f64> = (1..=a.len()).map(|k| k as f64).collect();
                ta.negate_grades(&mut coefficients, grades);
                for ((x, c), k) in a.iter().zip(&coefficients).zip(1..) {
                    let k = f64::from(k);
                    let expected = if grades.contains(x.count_ones()) {
                        -k
                    } else {
                        k
                    };
                    assert_eq!(*c, expected, "{what}: negate_grades {grades:?}");
                }
            }
            assert_eq!(ta == tb, a == b, "{what}: equality");
            assert_eq!(ta.key() == tb.key(), a == b, "{what}: keys");
            assert!(ta.matches_key(&ta.key()), "{what}: own key");
        }
    }

    #[test]
    fn trees_match_a_set_model_in_7d() {
        check::<7>(300);
    }

    #[test]
    fn trees_match_a_set_model_in_12d() {
        check::<12>(300);
    }

    #[test]
    fn trees_match_a_set_model_in_13d() {
        check::<13>(300);
    }

    #[test]
    fn trees_match_a_set_model_in_16d() {
        check::<16>(300);
    }

    #[test]
    fn trees_match_a_set_model_in_18d() {
        check::<18>(300);
    }

    #[test]
    fn a_single_blade_has_one_word_per_level() {
        let set = BladeTree::<18>::from_index(BladeIndex::new(1 << 17));
        assert_eq!(set.words.len(), 3);
        assert_eq!(BladeTree::<12>::scalar().words.len(), 2);
        assert_eq!(BladeTree::<18>::default().words[..], [0]);
        assert_eq!(format!("{set:?}"), "BladeTree<18> {e_18}");
    }

    #[test]
    #[should_panic(expected = "outside the algebra")]
    fn from_index_rejects_blades_outside_the_algebra() {
        let _ = BladeTree::<9>::from_index(BladeIndex::new(1 << 9));
    }
}
