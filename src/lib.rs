//! Molecule-to-circuit pipeline in pure Rust.
//!
//! The crate is being assembled module by module: each module is added only
//! after its code, tests and provenance have been reviewed.

#![forbid(unsafe_code)]

pub mod basis;
pub mod constants;
pub mod error;
pub mod integrals;
pub mod math;
pub mod molecule;
pub mod types;

pub use error::QuantumError;
