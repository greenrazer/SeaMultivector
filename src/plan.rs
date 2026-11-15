//! Product plans: the structure of a product, worked out once per pair of operand blade sets.
//!
//! The bitset tricks of [`WordSet`] find, for each output blade, which blade pairs land on it and
//! with which sign; the tree planner runs the same tricks on every level of a [`BladeTree`]. A
//! plan records the result as a list of multiply-adds between coefficient slots, so a product
//! with the same operand blade sets skips the bit work, the popcounts and the mask building, and
//! runs one tight loop. Plans are cached per thread and per blade-set type.
//!
//! [`BladeTree`]: crate::BladeTree
//! [`WordSet`]: crate::WordSet

#[cfg(feature = "simd")]
mod by_sign;
mod cache;
mod lookup;
mod op;
mod product_plan;
mod sandwich_plan;
mod slot;
pub(crate) mod tree;
mod tree_plan;
mod value_matrix;

#[cfg(feature = "simd")]
pub(crate) use by_sign::BySign;
pub(crate) use cache::{Caches, PlanBytes};
#[cfg(any(test, feature = "gpu"))]
pub(crate) use lookup::shared_product_plan;
pub(crate) use lookup::{
    try_with_product_plan, try_with_sandwich_plan, with_product_plan, with_sandwich_plan,
};
pub(crate) use op::Op;
pub(crate) use product_plan::{ENTRY_CAP, ProductPlan};
pub(crate) use sandwich_plan::{Sandwich, SandwichPlan};
pub(crate) use slot::{Entry, EntryOf, PlanEntry, PlanTerm, Slot, TermOf};
pub(crate) use tree_plan::TreePlan;
#[cfg(feature = "gpu")]
pub(crate) use tree_plan::{LeafPlan, LeafPlanKey};
pub(crate) use value_matrix::ValueMatrix;
