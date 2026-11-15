//! Multivectors with a known grade parity: motors (even), flectors (odd) and versors (either).

mod kind;
mod ops;
mod typed;

pub use kind::{Any, Even, Kind, KindMul, Odd};
pub use typed::{Flector, Motor, Typed, Versor};
