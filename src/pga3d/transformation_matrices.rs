//! The homogeneous matrices of a PGA3D motor or flector.

use nalgebra::Matrix4;

/// The homogeneous 4×4 matrix of a motor or flector, and the matrix of its inverse, from
/// [`Motor::to_homogeneous_transformation_matrices`](crate::Motor) and its flector counterpart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformationMatrices<T> {
    /// The matrix that applies the transformation to homogeneous points.
    pub forward: Matrix4<T>,
    /// The matrix that undoes it.
    pub inverse: Matrix4<T>,
}
