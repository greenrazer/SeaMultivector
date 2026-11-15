//! Running products through the per-thread plan caches.

use std::rc::Rc;

use super::{Op, ProductPlan, Sandwich};
use crate::blade::sealed::Sealed;
use crate::blade::{BladeSet, Grades};
use crate::error::PlanError;
use crate::metric::{self, Metric};

/// Raw sandwich triples above which a sandwich runs as two products instead of merged terms: 16
/// MiB of triples to sort while merging. Every 3D to 6D sandwich has at most 64³ = 262,144.
const SANDWICH_TRIPLES: usize = 1 << 20;
/// Runs `run` with the cached plan of `op` for these operand blade sets, keeping the output
/// blades whose grade is in `kept`, building it first if needed.
///
/// # Panics
///
/// Panics with the entry count if the plan would pass the entry cap.
#[inline]
pub(crate) fn with_product_plan<M: Metric, R>(
    op: Op,
    kept: Grades,
    metric: &M,
    lhs: &M::Bits,
    rhs: &M::Bits,
    run: impl FnOnce(&ProductPlan<M::Bits>) -> R,
) -> R {
    let signature = metric::signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.product.borrow_mut();
        // The result is not wrapped in a `Result`: a product of small values is a few dozen
        // nanoseconds, and moving the value through one costs a measurable share of that.
        let plan = cache.get(op, kept, signature, lhs, rhs, || {
            M::Bits::plan_product(op, kept, signature, lhs, rhs)
        });
        run(plan.unwrap_or_else(|err| refuse(&err)))
    })
}

/// Panics with the planner's error, for the operators, which have no way to return it.
#[cold]
#[inline(never)]
fn refuse(err: &PlanError) -> ! {
    panic!("{err}")
}

/// [`with_product_plan`], returning the planner's error instead of panicking.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if the plan would pass the entry cap.
#[inline]
pub(crate) fn try_with_product_plan<M: Metric, R>(
    op: Op,
    kept: Grades,
    metric: &M,
    lhs: &M::Bits,
    rhs: &M::Bits,
    run: impl FnOnce(&ProductPlan<M::Bits>) -> R,
) -> Result<R, PlanError> {
    let signature = metric::signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.product.borrow_mut();
        let plan = cache.get(op, kept, signature, lhs, rhs, || {
            M::Bits::plan_product(op, kept, signature, lhs, rhs)
        })?;
        Ok(run(plan))
    })
}

/// The cached plan of `op`, shared, for callers that hold plans while building others.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if the plan would pass the entry cap.
pub(crate) fn shared_product_plan<B: BladeSet>(
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: &B,
    rhs: &B,
) -> Result<Rc<ProductPlan<B>>, PlanError> {
    B::with_caches(|caches| {
        caches
            .product
            .borrow_mut()
            .get_shared(op, kept, signature, lhs, rhs, || {
                B::plan_product(op, kept, signature, lhs, rhs)
            })
    })
}

/// Runs `run` with the cached sandwich plan for a versor and an operand with these blade sets,
/// keeping the output blades whose grade is in `kept`.
///
/// # Panics
///
/// Panics with the entry count if one of its product plans would pass the entry cap.
#[inline]
pub(crate) fn with_sandwich_plan<M: Metric, R>(
    kept: Grades,
    metric: &M,
    versor: &M::Bits,
    operand: &M::Bits,
    run: impl FnOnce(&Sandwich<M::Bits>) -> R,
) -> R {
    let signature = metric::signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.sandwich.borrow_mut();
        let plan = cache.get(Op::Sandwich, kept, signature, versor, operand, || {
            Sandwich::build(kept, signature, versor, operand, SANDWICH_TRIPLES)
        });
        run(plan.unwrap_or_else(|err| refuse(&err)))
    })
}

/// [`with_sandwich_plan`], returning the planner's error instead of panicking.
///
/// # Errors
///
/// [`PlanError::TooLarge`] if one of the sandwich's product plans would pass the entry cap.
#[inline]
pub(crate) fn try_with_sandwich_plan<M: Metric, R>(
    kept: Grades,
    metric: &M,
    versor: &M::Bits,
    operand: &M::Bits,
    run: impl FnOnce(&Sandwich<M::Bits>) -> R,
) -> Result<R, PlanError> {
    let signature = metric::signature(metric);
    M::Bits::with_caches(|caches| {
        let mut cache = caches.sandwich.borrow_mut();
        let plan = cache.get(Op::Sandwich, kept, signature, versor, operand, || {
            Sandwich::build(kept, signature, versor, operand, SANDWICH_TRIPLES)
        })?;
        Ok(run(plan))
    })
}
