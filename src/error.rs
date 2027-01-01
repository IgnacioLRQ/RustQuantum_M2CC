//! Error type shared by the whole crate.
//!
//! Variants are added together with the module that raises them. The enum
//! is `#[non_exhaustive]`, so adding a variant is not a breaking change.

use thiserror::Error;

/// Unified error for every operation in the pipeline.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum QuantumError {
    /// Invalid user input (geometry, basis, parameters, ...).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A basis set has no data for the requested element.
    #[error("element Z = {atomic_number} is not available in the {basis} basis set")]
    UnsupportedElement {
        /// Atomic number that was requested.
        atomic_number: u8,
        /// Name of the basis set.
        basis: &'static str,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_input_displays_message() {
        let e = QuantumError::InvalidInput("foo".into());
        assert_eq!(e.to_string(), "invalid input: foo");
    }

    #[test]
    fn unsupported_element_displays_element_and_basis() {
        let e = QuantumError::UnsupportedElement {
            atomic_number: 55,
            basis: "STO-3G",
        };
        assert_eq!(
            e.to_string(),
            "element Z = 55 is not available in the STO-3G basis set"
        );
    }
}
