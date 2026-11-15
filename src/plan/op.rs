//! The products that have plans.

/// The products that have plans. The regressive product is the outer product of duals, which
/// are cheap sign flips, and the scalar product touches at most one pair per blade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// The geometric product.
    Geometric,
    /// The outer product.
    Outer,
    /// The inner product: the left plus the right contraction, the scalar pair counted once.
    Inner,
    /// The left contraction.
    LeftContraction,
    /// The right contraction.
    RightContraction,
    /// The sandwich `M X reverse(M)`.
    Sandwich,
}
