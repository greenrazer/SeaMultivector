//! Basis blades: their indices, sets of them, and the sign tables behind every product.

mod blade_index;
mod blade_set;
mod blade_tree;
mod grades;
mod tables;
mod word_set;

pub use blade_index::BladeIndex;
pub(crate) use blade_index::MAX_VECTORS;
pub use blade_set::BladeSet;
pub(crate) use blade_set::sealed;
pub use blade_tree::{BladeTree, TreeBlades};
pub use grades::Grades;
pub use word_set::{SetBlades, WordSet};
