//! Error function `erf(x)`, Cody 1969 backend (rational Chebyshev).
//!
//! The module exposes a single public entry point, [`erf`], which delegates
//! to the implementation in [`cody_1969`]. The submodule stays public so
//! that `cody_1969::erf` can be called directly.

pub mod cody_1969;

/// Error function `erf(x)` via Cody 1969 (rational Chebyshev).
#[must_use]
#[inline]
pub fn erf(x: f64) -> f64 {
    cody_1969::erf(x)
}

#[cfg(test)]
mod tests {
    use super::cody_1969;

    /// `erf(x)` forwards exactly to `cody_1969::erf(x)`.
    #[test]
    fn test_erf_forwards_to_cody() {
        for &x in &[-2.5_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 5.0] {
            assert_eq!(super::erf(x), cody_1969::erf(x));
        }
    }

    /// In the saturation limit, `erf(20) = 1`.
    #[test]
    fn test_saturation_consistency() {
        assert!((cody_1969::erf(20.0) - 1.0).abs() < 1e-15);
    }
}
