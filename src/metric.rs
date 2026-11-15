//! Metric signatures: how many basis vectors square to +1, -1 and 0.

mod dynamic;
mod metric;
mod signature;
mod tree_signatures;

pub use dynamic::{
    Dyn3, Dyn4, Dyn5, Dyn6, Dyn7, Dyn8, Dyn9, Dyn10, Dyn11, Dyn12, Dyn13, Dyn14, Dyn15, Dyn16,
    Dyn17, Dyn18, Dynamic,
};
pub use metric::Metric;
pub(crate) use metric::{Chunks, ProductConstants, pseudoscalar_inverse_negative, signature};
pub use signature::{
    Cga2, Cga3, Cga4, Cga5, Cga6, Cga7, Cga8, Cga9, Cga10, Cga11, Cga12, Cga13, Cga14, Cga15,
    Cga16, Euclid3, Euclid4, Euclid5, Euclid6, Euclid7, Euclid8, Euclid9, Euclid10, Euclid11,
    Euclid12, Euclid13, Euclid14, Euclid15, Euclid16, Euclid17, Euclid18, Pga2, Pga3, Pga4, Pga5,
    Pga6, Pga7, Pga8, Pga9, Pga10, Pga11, Pga12, Pga13, Pga14, Pga15, Pga16, Pga17, Qcga,
    Signature, Sta,
};
