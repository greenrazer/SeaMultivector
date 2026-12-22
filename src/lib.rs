#![doc = include_str!("../readme.md")]

mod backend;
mod batch;
mod blade;
mod coefficient;
mod compat;
mod error;
mod macros;
mod metric;
mod multivector;
mod pga3d;
mod plan;
mod traits;
mod typed;

#[cfg(feature = "simd")]
pub use backend::SimdBackend;
pub use backend::{Backend, CpuBackend};
#[cfg(feature = "gpu")]
pub use backend::{GpuBackend, GpuBatch, GpuOptions, ShaderMode};
pub use batch::{Batch, Product};
pub use blade::{BladeIndex, BladeSet, BladeTree, Grades, SetBlades, TreeBlades, WordSet};
pub use coefficient::Coefficient;
#[allow(
    deprecated,
    reason = "the 0.1 names stay importable, warning at the use site"
)]
pub use compat::{
    ParseMetricError, ParseMultivectorError, SeaBasisBladeIndexLow, SeaFlectorPGA3D, SeaMotorPGA3D,
    SeaMultivector3D, SeaMultivector4D, SeaMultivector5D, SeaMultivector6D, SeaMultivectorPGA3D,
    SeaVersorPGA3D,
};
#[cfg(feature = "gpu")]
pub use error::GpuError;
pub use error::{BladeError, KindError, MetricError, ParseError, PlanError};
pub use metric::{
    Cga2, Cga3, Cga4, Cga5, Cga6, Cga7, Cga8, Cga9, Cga10, Cga11, Cga12, Cga13, Cga14, Cga15,
    Cga16, Dyn3, Dyn4, Dyn5, Dyn6, Dyn7, Dyn8, Dyn9, Dyn10, Dyn11, Dyn12, Dyn13, Dyn14, Dyn15,
    Dyn16, Dyn17, Dyn18, Dynamic, Euclid3, Euclid4, Euclid5, Euclid6, Euclid7, Euclid8, Euclid9,
    Euclid10, Euclid11, Euclid12, Euclid13, Euclid14, Euclid15, Euclid16, Euclid17, Euclid18,
    Metric, Pga2, Pga3, Pga4, Pga5, Pga6, Pga7, Pga8, Pga9, Pga10, Pga11, Pga12, Pga13, Pga14,
    Pga15, Pga16, Pga17, Qcga, Signature, Sta,
};
pub use multivector::{Iter, IterMut, Multivector, MultivectorParts};
#[cfg(feature = "nalgebra")]
pub use pga3d::TransformationMatrices;
pub use pga3d::{MotorCreationOrder, RawPga3};
pub use traits::{
    GeometricProduct, InnerProduct, LeftContraction, OuterProduct, RegressiveProduct,
    RightContraction, SandwichProduct, ScalarProduct,
};
pub use typed::{Any, Even, Flector, Kind, KindMul, Motor, Odd, Typed, Versor};

/// Runs the code in `ARCHITECTURE.md` as doctests, as the crate docs do for the readme.
#[cfg(doctest)]
#[doc = include_str!("../ARCHITECTURE.md")]
pub struct ArchitectureDoctests;
