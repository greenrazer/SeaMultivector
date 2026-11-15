//! Coefficient slots, and the plan entries and sandwich terms that name them.
//!
//! Word plans name at most 64 coefficients and keep today's 3-byte entries; tree plans name up to
//! 2¹⁸ and pack two 32-bit slots, with the sign in the top bit of the first.

use std::fmt::Debug;

use crate::blade::sealed::Sealed;

/// The entry type of `B`'s plans.
pub(crate) type EntryOf<B> = <<B as Sealed>::Slot as Slot>::Entry;

/// The sandwich term type of `B`'s plans.
pub(crate) type TermOf<B> = <<B as Sealed>::Slot as Slot>::Term;

/// The width of the coefficient slots of a plan: `u8` for the 64 blades of a word, `u32` for the
/// 2¹⁸ of a tree.
pub trait Slot: Copy + Debug + Eq + Send + Sync + 'static {
    /// One multiply-add of a bilinear product between slots of this width.
    type Entry: PlanEntry<Slot = Self>;
    /// One term of a sandwich between slots of this width.
    type Term: PlanTerm<Slot = Self>;

    /// The slot as an index into coefficients or planes.
    #[must_use]
    fn index(self) -> usize;
}

/// One multiply-add of a bilinear product: `± lhs[lhs] * rhs[rhs]`.
pub trait PlanEntry: Copy + Debug + Eq + Send + Sync + 'static {
    /// The slot width.
    type Slot: Slot;

    /// The entry `± lhs[lhs] * rhs[rhs]`, negative if `negative`.
    #[must_use]
    fn new(lhs: usize, rhs: usize, negative: bool) -> Self;
    /// The left operand's slot.
    #[must_use]
    fn lhs(&self) -> Self::Slot;
    /// The right operand's slot.
    #[must_use]
    fn rhs(&self) -> Self::Slot;
    /// Whether the product is subtracted.
    #[must_use]
    fn negative(&self) -> bool;

    /// The same entry with its sign flipped if `flip`.
    #[inline]
    #[must_use]
    fn flipped(self, flip: bool) -> Self {
        Self::new(
            self.lhs().index(),
            self.rhs().index(),
            self.negative() ^ flip,
        )
    }
}

/// One term of a sandwich: `coefficient * m[first] * x[operand] * m[second]`.
pub trait PlanTerm: Copy + Debug + Eq + Send + Sync + 'static {
    /// The slot width.
    type Slot: Slot;

    /// The term `coefficient * m[first] * x[operand] * m[second]`, with a coefficient of -2, -1,
    /// 1 or 2.
    #[must_use]
    fn new(first: usize, operand: usize, second: usize, coefficient: i8) -> Self;
    /// The versor's first slot.
    #[must_use]
    fn first(&self) -> Self::Slot;
    /// The operand's slot.
    #[must_use]
    fn operand(&self) -> Self::Slot;
    /// The versor's second slot.
    #[must_use]
    fn second(&self) -> Self::Slot;
    /// The integer coefficient: -2, -1, 1 or 2.
    #[must_use]
    fn coefficient(&self) -> i8;
}

/// An entry between slots below 256: 3 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    lhs: u8,
    rhs: u8,
    negative: bool,
}

/// An entry between slots below 2³¹: 8 bytes, with the sign in bit 31 of the first word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideEntry([u32; 2]);

/// A sandwich term between slots below 256: 4 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Term {
    first: u8,
    operand: u8,
    second: u8,
    coefficient: i8,
}

/// A sandwich term between slots below 2²⁴: 12 bytes, with the coefficient in the top byte of
/// the first word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideTerm([u32; 3]);

/// The sign bit of a [`WideEntry`]'s first word.
const NEGATIVE: u32 = 1 << 31;

impl Slot for u8 {
    type Entry = Entry;
    type Term = Term;

    #[inline]
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl Slot for u32 {
    type Entry = WideEntry;
    type Term = WideTerm;

    #[inline]
    fn index(self) -> usize {
        self as usize
    }
}

impl PlanEntry for Entry {
    type Slot = u8;

    #[inline]
    fn new(lhs: usize, rhs: usize, negative: bool) -> Self {
        debug_assert!(lhs < 256 && rhs < 256, "word slots are below 256");
        Self {
            lhs: lhs as u8,
            rhs: rhs as u8,
            negative,
        }
    }

    #[inline]
    fn lhs(&self) -> u8 {
        self.lhs
    }

    #[inline]
    fn rhs(&self) -> u8 {
        self.rhs
    }

    #[inline]
    fn negative(&self) -> bool {
        self.negative
    }
}

impl PlanEntry for WideEntry {
    type Slot = u32;

    #[inline]
    fn new(lhs: usize, rhs: usize, negative: bool) -> Self {
        debug_assert!(lhs < 1 << 31 && rhs < 1 << 31, "tree slots are below 2^31");
        Self([lhs as u32 | u32::from(negative) << 31, rhs as u32])
    }

    #[inline]
    fn lhs(&self) -> u32 {
        self.0[0] & !NEGATIVE
    }

    #[inline]
    fn rhs(&self) -> u32 {
        self.0[1]
    }

    #[inline]
    fn negative(&self) -> bool {
        self.0[0] & NEGATIVE != 0
    }
}

impl PlanTerm for Term {
    type Slot = u8;

    #[inline]
    fn new(first: usize, operand: usize, second: usize, coefficient: i8) -> Self {
        debug_assert!(
            first < 256 && operand < 256 && second < 256,
            "word slots are below 256"
        );
        Self {
            first: first as u8,
            operand: operand as u8,
            second: second as u8,
            coefficient,
        }
    }

    #[inline]
    fn first(&self) -> u8 {
        self.first
    }

    #[inline]
    fn operand(&self) -> u8 {
        self.operand
    }

    #[inline]
    fn second(&self) -> u8 {
        self.second
    }

    #[inline]
    fn coefficient(&self) -> i8 {
        self.coefficient
    }
}

impl PlanTerm for WideTerm {
    type Slot = u32;

    #[inline]
    fn new(first: usize, operand: usize, second: usize, coefficient: i8) -> Self {
        debug_assert!(first < 1 << 24, "tree slots are below 2^24");
        let code = u32::from(coefficient as u8) << 24;
        Self([first as u32 | code, operand as u32, second as u32])
    }

    #[inline]
    fn first(&self) -> u32 {
        self.0[0] & 0x00ff_ffff
    }

    #[inline]
    fn operand(&self) -> u32 {
        self.0[1]
    }

    #[inline]
    fn second(&self) -> u32 {
        self.0[2]
    }

    #[inline]
    fn coefficient(&self) -> i8 {
        (self.0[0] >> 24) as u8 as i8
    }
}

#[cfg(test)]
mod tests {
    use std::mem;

    use super::*;

    #[test]
    fn word_entries_and_terms_keep_their_size() {
        assert_eq!(mem::size_of::<Entry>(), 3);
        assert_eq!(mem::size_of::<Term>(), 4);
        assert_eq!(mem::size_of::<WideEntry>(), 8);
        assert_eq!(mem::size_of::<WideTerm>(), 12);
    }

    #[test]
    fn entries_and_terms_round_trip_their_parts() {
        for negative in [false, true] {
            let e = Entry::new(63, 7, negative);
            assert_eq!(
                (e.lhs(), e.rhs(), e.negative()),
                (63, 7, negative),
                "negative: {negative}"
            );
            let w = WideEntry::new((1 << 18) - 1, 5, negative);
            assert_eq!(
                (w.lhs(), w.rhs(), w.negative()),
                ((1 << 18) - 1, 5, negative),
                "negative: {negative}"
            );
            assert_eq!(
                w.flipped(true).negative(),
                !negative,
                "flipping negative: {negative}"
            );
        }
        for coefficient in [-2, -1, 1, 2] {
            let t = Term::new(1, 2, 3, coefficient);
            assert_eq!(
                (t.first(), t.operand(), t.second(), t.coefficient()),
                (1, 2, 3, coefficient),
                "coefficient {coefficient}"
            );
            let w = WideTerm::new(200_000, 3, 262_143, coefficient);
            assert_eq!(
                (w.first(), w.operand(), w.second(), w.coefficient()),
                (200_000, 3, 262_143, coefficient),
                "coefficient {coefficient}"
            );
        }
    }
}
