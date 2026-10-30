//! Basis blades: their indices, sets of them, and the sign tables behind every product.

use std::fmt;
use std::ops::{BitAnd, BitOr, BitXor, Not};
use std::str::FromStr;

use crate::error::ParseError;

mod grades;
mod set;
mod tables;
mod tree;

pub use grades::Grades;
pub(crate) use set::sealed;
pub use set::{BladeSet, SetBlades, WordSet};
pub use tree::{BladeTree, TreeBlades};

/// The most basis vectors an algebra has, and so the highest vector a blade can contain.
pub(crate) const MAX_VECTORS: u8 = 18;

/// The index of a basis blade.
///
/// Bit k is set when the blade contains basis vector e(k+1): e1 is 1, e2 is 2, e12 is 3, e3 is 4.
/// Multiplying two basis blades lands on the blade whose index is the XOR of theirs. An index
/// means the same blade in every dimension, so 3D blades are the indices below 8, and an index
/// has room for the 18 vectors of the largest algebra.
///
/// The text form is `1` for the scalar and `e` followed by the vector numbers in ascending order.
/// Vectors up to 9 take one digit each, as in `e124`. A blade with a vector above 9 is written
/// with its numbers joined by `_`, as in `e1_10_18`, and a lone vector above 9 with a leading `_`,
/// as in `e_12`, since `e12` is e1 ∧ e2.
///
/// # Examples
///
/// ```
/// use seagrass_math::BladeIndex;
///
/// assert_eq!(BladeIndex::E12.bits(), 0b011);
/// assert_eq!(BladeIndex::E12.grade(), 2);
/// assert_eq!(BladeIndex::E1.bits() ^ BladeIndex::E12.bits(), BladeIndex::E2.bits());
/// assert_eq!(BladeIndex::E134.to_string(), "e134");
/// assert_eq!(BladeIndex::new(1 | 1 << 9 | 1 << 17).to_string(), "e1_10_18");
/// assert_eq!("e_12".parse::<BladeIndex>(), Ok(BladeIndex::new(1 << 11)));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BladeIndex(u32);

macro_rules! blade {
    ($name:ident, $bits:literal) => {
        #[doc = concat!("The basis blade `", stringify!($name), "`.")]
        pub const $name: Self = Self($bits);
    };
}

impl BladeIndex {
    /// The scalar blade, 1.
    pub const SCALAR: Self = Self(0);
    blade!(E1, 1);
    blade!(E2, 2);
    blade!(E12, 3);
    blade!(E3, 4);
    blade!(E13, 5);
    blade!(E23, 6);
    blade!(E123, 7);
    blade!(E4, 8);
    blade!(E14, 9);
    blade!(E24, 10);
    blade!(E124, 11);
    blade!(E34, 12);
    blade!(E134, 13);
    blade!(E234, 14);
    blade!(E1234, 15);
    blade!(E5, 16);
    blade!(E15, 17);
    blade!(E25, 18);
    blade!(E125, 19);
    blade!(E35, 20);
    blade!(E135, 21);
    blade!(E235, 22);
    blade!(E1235, 23);
    blade!(E45, 24);
    blade!(E145, 25);
    blade!(E245, 26);
    blade!(E1245, 27);
    blade!(E345, 28);
    blade!(E1345, 29);
    blade!(E2345, 30);
    blade!(E12345, 31);
    blade!(E6, 32);
    blade!(E16, 33);
    blade!(E26, 34);
    blade!(E126, 35);
    blade!(E36, 36);
    blade!(E136, 37);
    blade!(E236, 38);
    blade!(E1236, 39);
    blade!(E46, 40);
    blade!(E146, 41);
    blade!(E246, 42);
    blade!(E1246, 43);
    blade!(E346, 44);
    blade!(E1346, 45);
    blade!(E2346, 46);
    blade!(E12346, 47);
    blade!(E56, 48);
    blade!(E156, 49);
    blade!(E256, 50);
    blade!(E1256, 51);
    blade!(E356, 52);
    blade!(E1356, 53);
    blade!(E2356, 54);
    blade!(E12356, 55);
    blade!(E456, 56);
    blade!(E1456, 57);
    blade!(E2456, 58);
    blade!(E12456, 59);
    blade!(E3456, 60);
    blade!(E13456, 61);
    blade!(E23456, 62);
    blade!(E123456, 63);

    /// The blade with the given bitmask.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is 2¹⁸ or more, which no algebra of up to 18 dimensions contains.
    pub const fn new(bits: u32) -> Self {
        assert!(bits < 1 << MAX_VECTORS, "blade bitmask must be below 2^18");
        Self(bits)
    }

    /// The bitmask: bit k is set when the blade contains e(k+1).
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The number of basis vectors in the blade.
    pub const fn grade(self) -> u32 {
        self.0.count_ones()
    }

    /// Whether the blade contains basis vector `e{vector}`, numbered from 1 to 18.
    pub const fn contains(self, vector: u8) -> bool {
        vector >= 1 && vector <= MAX_VECTORS && self.0 >> (vector - 1) & 1 == 1
    }

    /// The blade's basis vectors in ascending order, numbered from 1.
    pub fn vectors(self) -> impl Iterator<Item = u8> {
        self.positions().map(|k| k + 1)
    }

    /// The blade's bit positions in ascending order: vector e(k+1) yields k.
    pub(crate) fn positions(self) -> Positions {
        Positions(self.0)
    }

    /// The blade e1..en holding the first `n` basis vectors, for `n` up to 18.
    pub(crate) const fn first_vectors(n: u8) -> Self {
        Self((1 << n) - 1)
    }

    /// Whether the blade holds a basis vector numbered above `n`.
    pub(crate) const fn has_vector_above(self, n: u8) -> bool {
        self.0 & !Self::first_vectors(n).0 != 0
    }

    /// Parses what follows `e`: one digit per vector, as in `"124"` for e124, or, when the name
    /// contains `_`, numbers joined by `_` after an optional leading `_`, as in `"1_10_18"` and
    /// `"_12"`. Vectors run from 1 to 18 in ascending order; whether the algebra has them is for
    /// the caller to check.
    pub(crate) fn from_digits(digits: &str) -> Result<Self, ParseError> {
        if digits.is_empty() {
            return Err(ParseError::InvalidBasisBladeIndex);
        }
        if !digits.as_bytes().contains(&b'_') {
            let mut bits = 0;
            let mut last = 0;
            for &c in digits.as_bytes() {
                let vector = match c {
                    b'0' => return Err(ParseError::InvalidBasisVectorZero),
                    b'1'..=b'9' => u32::from(c - b'0'),
                    _ => return Err(ParseError::InvalidBasisVector),
                };
                if vector == last {
                    return Err(ParseError::DuplicateBasisVector);
                }
                if vector < last {
                    return Err(ParseError::InvalidBasisVectorOrdering);
                }
                last = vector;
                bits |= 1 << (vector - 1);
            }
            return Ok(Self(bits));
        }
        let numbers = digits.strip_prefix('_').unwrap_or(digits);
        if numbers.is_empty() {
            return Err(ParseError::InvalidBasisBladeIndex);
        }
        Self::from_vectors(numbers.split('_').map(|number| {
            if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParseError::InvalidBasisVector);
            }
            // Only a number too long for a u32 fails to parse, and it is above 18 too.
            number
                .parse()
                .map_err(|_| ParseError::InvalidBasisVectorOutOfRange)
        }))
    }

    /// The blade of the given vector numbers, which must be ascending and from 1 to 18.
    fn from_vectors(
        vectors: impl Iterator<Item = Result<u32, ParseError>>,
    ) -> Result<Self, ParseError> {
        let mut bits = 0;
        let mut last = 0;
        for vector in vectors {
            let vector = vector?;
            if vector == 0 {
                return Err(ParseError::InvalidBasisVectorZero);
            }
            if vector > u32::from(MAX_VECTORS) {
                return Err(ParseError::InvalidBasisVectorOutOfRange);
            }
            if vector == last {
                return Err(ParseError::DuplicateBasisVector);
            }
            if vector < last {
                return Err(ParseError::InvalidBasisVectorOrdering);
            }
            last = vector;
            bits |= 1 << (vector - 1);
        }
        Ok(Self(bits))
    }
}

impl fmt::Display for BladeIndex {
    /// Writes `1` for the scalar and `e` followed by the vector numbers otherwise: one digit per
    /// vector while every vector is at most 9, and numbers joined by `_` once one is above 9, with
    /// a leading `_` for a lone vector (`e_12`, since `e12` is e1 ∧ e2).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("1");
        }
        f.write_str("e")?;
        if !self.has_vector_above(9) {
            for vector in self.vectors() {
                write!(f, "{vector}")?;
            }
            return Ok(());
        }
        for (k, vector) in self.vectors().enumerate() {
            if k > 0 || self.grade() == 1 {
                f.write_str("_")?;
            }
            write!(f, "{vector}")?;
        }
        Ok(())
    }
}

impl FromStr for BladeIndex {
    type Err = ParseError;

    /// Reads the [`Display`](fmt::Display) form: `1`, or `e` followed by ascending vector numbers,
    /// one digit each or joined by `_`.
    fn from_str(s: &str) -> Result<Self, ParseError> {
        match s {
            "1" => Ok(Self::SCALAR),
            _ => match s.strip_prefix('e') {
                Some(digits) => Self::from_digits(digits),
                None => Err(ParseError::UnexpectedToken { position: 0 }),
            },
        }
    }
}

impl BitXor for BladeIndex {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitOr for BladeIndex {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for BladeIndex {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl Not for BladeIndex {
    type Output = Self;

    /// Flips all 32 bits; only useful masked by another index.
    fn not(self) -> Self {
        Self(!self.0)
    }
}

/// Iterator over the set bit positions of a [`BladeIndex`], lowest first.
#[derive(Debug, Clone)]
pub(crate) struct Positions(u32);

impl Iterator for Positions {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        if self.0 == 0 {
            return None;
        }
        let position = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_digits_and_rejects_malformed_blades() {
        assert_eq!(BladeIndex::from_digits("124"), Ok(BladeIndex::E124));
        assert_eq!(
            BladeIndex::from_digits("17"),
            Ok(BladeIndex::new(0b100_0001))
        );
        let cases = [
            ("", ParseError::InvalidBasisBladeIndex),
            ("102", ParseError::InvalidBasisVectorZero),
            ("1x", ParseError::InvalidBasisVector),
            ("11", ParseError::DuplicateBasisVector),
            ("21", ParseError::InvalidBasisVectorOrdering),
        ];
        for (digits, err) in cases {
            assert_eq!(BladeIndex::from_digits(digits), Err(err), "{digits}");
        }
    }

    #[test]
    fn parses_numbered_blades() {
        let cases = [
            ("1_10_18", 1 | 1 << 9 | 1 << 17),
            ("_12", 1 << 11),
            ("_1_2", 0b11),
            // Never written, since every vector is below 10, but read.
            ("1_2", 0b11),
            ("9_10", 1 << 8 | 1 << 9),
        ];
        for (digits, bits) in cases {
            assert_eq!(
                BladeIndex::from_digits(digits),
                Ok(BladeIndex::new(bits)),
                "{digits}"
            );
        }
    }

    #[test]
    fn rejects_malformed_numbered_blades() {
        let cases = [
            ("_", ParseError::InvalidBasisBladeIndex),
            ("1_", ParseError::InvalidBasisVector),
            ("1__2", ParseError::InvalidBasisVector),
            ("1_x", ParseError::InvalidBasisVector),
            ("2_1", ParseError::InvalidBasisVectorOrdering),
            ("1_1", ParseError::DuplicateBasisVector),
            ("_0", ParseError::InvalidBasisVectorZero),
            ("_19", ParseError::InvalidBasisVectorOutOfRange),
            ("_99999999999", ParseError::InvalidBasisVectorOutOfRange),
        ];
        for (digits, err) in cases {
            assert_eq!(BladeIndex::from_digits(digits), Err(err), "{digits}");
        }
    }

    #[test]
    fn writes_the_numbered_form_only_above_vector_9() {
        let cases = [
            (0, "1"),
            (0b1_1000_0001, "e189"),
            (1 << 9, "e_10"),
            (1 << 17, "e_18"),
            (1 | 1 << 9 | 1 << 17, "e1_10_18"),
            (1 << 10 | 1 << 11, "e11_12"),
        ];
        for (bits, text) in cases {
            assert_eq!(BladeIndex::new(bits).to_string(), text);
        }
    }

    #[test]
    fn round_trips_every_index_through_display() {
        for bits in 0..1 << MAX_VECTORS {
            let blade = BladeIndex::new(bits);
            assert_eq!(blade.to_string().parse::<BladeIndex>(), Ok(blade));
        }
    }

    #[test]
    #[should_panic(expected = "blade bitmask must be below 2^18")]
    fn new_rejects_indices_of_more_than_18_vectors() {
        let _ = BladeIndex::new(1 << MAX_VECTORS);
    }

    #[test]
    fn first_vectors_and_vectors_above() {
        assert_eq!(BladeIndex::first_vectors(3), BladeIndex::E123);
        assert_eq!(BladeIndex::first_vectors(8).bits(), 0xFF);
        assert_eq!(BladeIndex::first_vectors(18).bits(), (1 << 18) - 1);
        assert!(BladeIndex::E14.has_vector_above(3));
        assert!(!BladeIndex::E13.has_vector_above(3));
        assert!(BladeIndex::new(1 << 17).contains(18));
        assert!(!BladeIndex::new(1 << 17).contains(19));
    }
}
