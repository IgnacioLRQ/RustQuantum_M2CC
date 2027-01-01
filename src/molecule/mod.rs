//! Molecular model: atoms, molecules, electron counts, nuclear repulsion.
//!
//! Positions are stored internally in **Bohr** (atomic units). Use
//! [`crate::constants::codata2022::angstrom_to_bohr`] to convert from
//! Ångström.

pub mod atom;
pub mod electrons;
#[allow(clippy::module_inception)]
pub mod molecule;
pub mod nuclear;

pub use atom::{Atom, Z_MAX, symbol_from_z, z_from_symbol};
pub use molecule::{Molecule, hydrogen_molecule};
