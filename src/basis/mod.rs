//! Gaussian basis sets for molecular quantum chemistry.
//!
//! Supported basis sets:
//! - **STO-3G**: minimal basis for `Z = 1..=54` (H to Xe), see [`sto3g`].
//!
//! Every basis function is a Cartesian Gaussian: a d shell has the six
//! components `xx, xy, xz, yy, yz, zz`, not the five spherical ones.

mod builders;
mod gaussian;
pub mod sto3g;

pub use gaussian::{ContractedGaussian, GaussianPrimitive};
pub use sto3g::build_basis;
