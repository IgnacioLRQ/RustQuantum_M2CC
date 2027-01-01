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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_input_displays_message() {
        let e = QuantumError::InvalidInput("foo".into());
        assert_eq!(e.to_string(), "invalid input: foo");
    }
}
