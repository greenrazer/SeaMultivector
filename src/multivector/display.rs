//! The text form of a multivector, which parsing reads back.

use std::fmt::{self, Display, Formatter};

use crate::blade::BladeIndex;
use crate::coefficient::Coefficient;
use crate::metric::Metric;
use crate::multivector::Multivector;

impl<T: Coefficient, M: Metric> Display for Multivector<T, M> {
    /// Writes the syntax [`FromStr`](std::str::FromStr) reads, with the metric prefix:
    /// `3,0,1>1 - 2e12 + e34`. Every stored blade is written, including zeros, so parsing the
    /// output gives back an equal value; zero is written as just the prefix. A precision such as
    /// `{:.3}` applies to every coefficient.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Multivector, Pga3};
    ///
    /// let a = Multivector::<f64, Pga3>::from_str("1 - 2e12 + e34").unwrap();
    /// assert_eq!(a.to_string(), "3,0,1>1 - 2e12 + e34");
    /// assert_eq!(a.to_string().parse::<Multivector<f64, Pga3>>().unwrap(), a);
    /// assert_eq!(format!("{:.1}", a), "3,0,1>1.0 - 2.0e12 + 1.0e34");
    /// ```
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}>", self.metric)?;
        for (n, (index, c)) in self.iter().enumerate() {
            let sign = match (n, c.is_sign_negative()) {
                (0, false) => "",
                (0, true) => "-",
                (_, false) => " + ",
                (_, true) => " - ",
            };
            f.write_str(sign)?;
            let magnitude = c.abs();
            let implicit_one =
                index != BladeIndex::SCALAR && magnitude == T::one() && f.precision().is_none();
            if !implicit_one {
                match f.precision() {
                    Some(precision) => write!(f, "{magnitude:.precision$}")?,
                    None => write!(f, "{magnitude}")?,
                }
            }
            if index != BladeIndex::SCALAR {
                write!(f, "{index}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::Dyn18;

    /// 18D values write their blades in the numbered form above vector 9 and parse back equal.
    #[test]
    fn round_trips_18d_values_through_parsing() {
        let metric = Dyn18::try_new(17, 1, 0).unwrap();
        let mut state = 0x27d4_eb2f_1656_67c5_u64;
        for _ in 0..50 {
            let blades: Vec<_> = (0..30)
                .map(|k| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let bits = (state as u32) & (state >> 32) as u32 & ((1 << 18) - 1);
                    (BladeIndex::new(bits), f64::from(k) * 0.25 - 3.0)
                })
                .collect();
            let value = Multivector::from_blades(metric, blades).unwrap();
            let text = value.to_string();
            assert_eq!(text.parse::<Multivector<f64, Dyn18>>(), Ok(value), "{text}");
        }
        let value = Multivector::from_blades(
            metric,
            [
                (BladeIndex::new(1 << 9), 2.0),
                (BladeIndex::new(1 | 1 << 17), -1.0),
            ],
        )
        .unwrap();
        assert_eq!(value.to_string(), "17,1,0>2e_10 - e1_18");
    }
}
