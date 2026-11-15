//! Sets of grades, the form in which unary operations and kept-grade products name blades.

use std::fmt::{self, Debug, Formatter};
use std::ops::{BitAnd, BitOr};

use super::MAX_VECTORS;
use crate::macros::binary_operator;

/// A set of grades from 0 to 18.
///
/// Unary operations name the blades they change by grade (reversion negates grades 2 and 3
/// modulo 4), and so do products that keep only some grades of their result. A blade set turns a
/// grade set into the blades it selects with [`BladeSet::select`](crate::BladeSet::select): one
/// constant mask for a 3D to 6D bitset, one mask per leaf for a [`BladeTree`](crate::BladeTree).
///
/// # Examples
///
/// ```
/// use seagrass_math::Grades;
///
/// let kept = Grades::only(0) | Grades::only(2);
/// assert!(kept.contains(2) && !kept.contains(1));
/// assert_eq!(Grades::EVEN & Grades::REVERSION, Grades::only(2) | Grades::only(6) | Grades::only(10) | Grades::only(14) | Grades::only(18));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Grades(u32);

impl Grades {
    /// No grade.
    pub const NONE: Self = Self(0);
    /// Every grade, 0 to 18.
    pub const ALL: Self = Self((1 << (MAX_VECTORS + 1)) - 1);
    /// The even grades, which make up rotors and motors.
    pub const EVEN: Self = Self::modulo_four(0b0101);
    /// The odd grades, which grade involution negates.
    pub const ODD: Self = Self::modulo_four(0b1010);
    /// The grades reversion negates: 2 and 3 modulo 4.
    pub const REVERSION: Self = Self::modulo_four(0b1100);
    /// The grades Clifford conjugation negates: 1 and 2 modulo 4.
    pub const CONJUGATION: Self = Self::modulo_four(0b0110);

    /// The grades whose remainder modulo 4 is in `residues`, bit r for remainder r.
    const fn modulo_four(residues: u32) -> Self {
        let mut bits = 0;
        let mut g = 0;
        while g <= MAX_VECTORS as u32 {
            bits |= (residues >> (g % 4) & 1) << g;
            g += 1;
        }
        Self(bits)
    }

    /// The set holding grade `k` alone.
    ///
    /// # Panics
    ///
    /// Panics if `k` is above 18.
    #[must_use]
    pub const fn only(k: u32) -> Self {
        assert!(k <= MAX_VECTORS as u32, "grades run from 0 to 18");
        Self(1 << k)
    }

    /// Whether the set holds grade `k`.
    #[must_use]
    pub const fn contains(self, k: u32) -> bool {
        k <= MAX_VECTORS as u32 && self.0 >> k & 1 == 1
    }

    /// Whether the set holds no grade.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The grades of both sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The grades in both sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The grades of `self` with `shift` taken off, those below `shift` dropped: the grades a
    /// leaf's own blades must have when the leaf's ancestors contribute `shift` vectors.
    pub(crate) const fn shifted_down(self, shift: u32) -> Self {
        if shift > MAX_VECTORS as u32 {
            Self::NONE
        } else {
            Self(self.0 >> shift)
        }
    }

    /// The grades 0 to 6 of the set, as an index into a table of 128 masks.
    pub(crate) const fn low_seven(self) -> usize {
        (self.0 & 0x7f) as usize
    }

    /// The grades a leaf's own blades may have when its ancestors contribute `shift` vectors:
    /// [`shifted_down`](Self::shifted_down), limited to the grades 0 to 6 a leaf holds.
    pub(crate) const fn of_leaf(self, shift: u32) -> Self {
        Self(self.shifted_down(shift).0 & 0x7f)
    }

    /// The set as bits, bit k for grade k.
    pub(crate) const fn bits(self) -> u32 {
        self.0
    }
}

binary_operator!([] BitOr::bitor(a: Grades, b: Grades) -> Grades { a.union(*b) });
binary_operator!([] BitAnd::bitand(a: Grades, b: Grades) -> Grades { a.intersection(*b) });

impl Debug for Grades {
    /// Lists the grades: `Grades[0, 2]`.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("Grades")?;
        f.debug_list()
            .entries((0..=u32::from(MAX_VECTORS)).filter(|&k| self.contains(k)))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn by_grade(keep: impl Fn(u32) -> bool) -> Grades {
        (0..=u32::from(MAX_VECTORS))
            .filter(|&g| keep(g))
            .fold(Grades::NONE, |set, g| set | Grades::only(g))
    }

    #[test]
    fn constants_match_their_definitions() {
        assert_eq!(Grades::ALL, by_grade(|_| true));
        assert_eq!(Grades::EVEN, by_grade(|g| g % 2 == 0));
        assert_eq!(Grades::ODD, by_grade(|g| g % 2 == 1));
        assert_eq!(
            Grades::REVERSION,
            by_grade(|g| g * g.saturating_sub(1) / 2 % 2 == 1)
        );
        assert_eq!(Grades::CONJUGATION, by_grade(|g| g * (g + 1) / 2 % 2 == 1));
    }

    #[test]
    fn shifts_grades_down_for_a_leaf() {
        let set = Grades::only(3) | Grades::only(9);
        assert_eq!(set.shifted_down(3), Grades::only(0) | Grades::only(6));
        assert_eq!(set.shifted_down(4), Grades::only(5));
        assert_eq!(set.shifted_down(40), Grades::NONE);
        assert_eq!(set.low_seven(), 0b1000);
        assert_eq!(set.of_leaf(2), Grades::only(1));
        assert_eq!(
            Grades::ALL.of_leaf(15),
            Grades::only(0) | Grades::only(1) | Grades::only(2) | Grades::only(3)
        );
    }

    #[test]
    #[should_panic(expected = "grades run from 0 to 18")]
    fn only_rejects_grades_above_18() {
        let _ = Grades::only(19);
    }

    #[test]
    fn debug_lists_the_grades() {
        assert_eq!(
            format!("{:?}", Grades::only(0) | Grades::only(2)),
            "Grades[0, 2]"
        );
    }
}
