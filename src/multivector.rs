//! The multivector type and its operations.

mod arithmetic;
mod display;
mod iter;
mod multivector;
mod ops;
mod parse;
mod products;
#[cfg(test)]
mod reference;
mod unary;

pub use iter::{Iter, IterMut};
pub use multivector::{Multivector, MultivectorParts};
