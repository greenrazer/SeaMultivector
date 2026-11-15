//! Projective geometric algebra of 3D space, signature (3, 0, 1): points, planes, lines and the
//! motors and flectors that move them.
//!
//! Planes are vectors `x e1 + y e2 + z e3 + w e4` (the plane `xX + yY + zZ + w = 0`), lines are
//! bivectors and points are trivectors. `&` joins and `^` meets.

mod flector;
mod motor;
mod primitives;
#[cfg(feature = "nalgebra")]
mod transformation_matrices;

pub use motor::MotorCreationOrder;
pub use primitives::RawPga3;
#[cfg(feature = "nalgebra")]
pub use transformation_matrices::TransformationMatrices;
