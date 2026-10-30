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
pub use backend::{GpuBackend, GpuBatch, GpuError, GpuOptions, ShaderMode};
pub use batch::{Batch, Product};
pub use blade::{BladeIndex, BladeSet, BladeTree, Grades, SetBlades, TreeBlades, WordSet};
pub use coefficient::Coefficient;
// Re-exported so 0.1 code keeps compiling, with a warning at the use site.
#[allow(deprecated)]
pub use compat::{
    ParseMetricError, ParseMultivectorError, SeaBasisBladeIndexLow, SeaFlectorPGA3D, SeaMotorPGA3D,
    SeaMultivector3D, SeaMultivector4D, SeaMultivector5D, SeaMultivector6D, SeaMultivectorPGA3D,
    SeaVersorPGA3D,
};
pub use error::{BladeError, KindError, MetricError, ParseError, PlanError};
pub use metric::{
    Cga2, Cga3, Cga4, Cga5, Cga6, Cga7, Cga8, Cga9, Cga10, Cga11, Cga12, Cga13, Cga14, Cga15,
    Cga16, Dyn3, Dyn4, Dyn5, Dyn6, Dyn7, Dyn8, Dyn9, Dyn10, Dyn11, Dyn12, Dyn13, Dyn14, Dyn15,
    Dyn16, Dyn17, Dyn18, Dynamic, Euclid3, Euclid4, Euclid5, Euclid6, Euclid7, Euclid8, Euclid9,
    Euclid10, Euclid11, Euclid12, Euclid13, Euclid14, Euclid15, Euclid16, Euclid17, Euclid18,
    Metric, Pga2, Pga3, Pga4, Pga5, Pga6, Pga7, Pga8, Pga9, Pga10, Pga11, Pga12, Pga13, Pga14,
    Pga15, Pga16, Pga17, Qcga, Signature, Sta,
};
pub use multivector::{Iter, IterMut, Multivector};
pub use pga3d::MotorCreationOrder;
pub use traits::{
    GeometricProduct, InnerProduct, LeftContraction, OuterProduct, RegressiveProduct,
    RightContraction, SandwichProduct, ScalarProduct,
};
pub use typed::{Any, Even, Flector, Kind, KindMul, Motor, Odd, Typed, Versor};

/// Runs the code in `ARCHITECTURE.md` as doctests, as the crate docs do for the readme.
#[cfg(doctest)]
#[doc = include_str!("../ARCHITECTURE.md")]
pub struct ArchitectureDoctests;

/// The types and traits a typical program needs, plus [`FromStr`](std::str::FromStr) and the
/// nalgebra types used by the PGA3D conversions.
pub mod prelude {
    pub use std::str::FromStr;

    #[cfg(feature = "nalgebra")]
    pub use nalgebra::{Matrix4, Vector3};

    #[cfg(feature = "gpu")]
    pub use crate::{GpuBackend, GpuOptions, ShaderMode};

    #[cfg(feature = "simd")]
    pub use crate::SimdBackend;

    pub use crate::{
        Any, Backend, Batch, BladeError, BladeIndex, Cga2, Cga3, Cga4, Cga5, Cga6, Cga7, Cga8,
        Cga9, Cga10, Cga11, Cga12, Cga13, Cga14, Cga15, Cga16, Coefficient, CpuBackend, Dyn3, Dyn4,
        Dyn5, Dyn6, Dyn7, Dyn8, Dyn9, Dyn10, Dyn11, Dyn12, Dyn13, Dyn14, Dyn15, Dyn16, Dyn17,
        Dyn18, Dynamic, Euclid3, Euclid4, Euclid5, Euclid6, Euclid7, Euclid8, Euclid9, Euclid10,
        Euclid11, Euclid12, Euclid13, Euclid14, Euclid15, Euclid16, Euclid17, Euclid18, Even,
        Flector, GeometricProduct, Grades, InnerProduct, Kind, KindError, LeftContraction, Metric,
        MetricError, Motor, MotorCreationOrder, Multivector, Odd, OuterProduct, ParseError, Pga2,
        Pga3, Pga4, Pga5, Pga6, Pga7, Pga8, Pga9, Pga10, Pga11, Pga12, Pga13, Pga14, Pga15, Pga16,
        Pga17, PlanError, Product, Qcga, RegressiveProduct, RightContraction, SandwichProduct,
        ScalarProduct, Signature, Sta, Typed, Versor,
    };
    // Re-exported so 0.1 code keeps compiling, with a warning at the use site.
    #[allow(deprecated)]
    pub use crate::{
        ParseMetricError, ParseMultivectorError, SeaBasisBladeIndexLow, SeaFlectorPGA3D,
        SeaMotorPGA3D, SeaMultivector3D, SeaMultivector4D, SeaMultivector5D, SeaMultivector6D,
        SeaMultivectorPGA3D, SeaVersorPGA3D,
    };
}
