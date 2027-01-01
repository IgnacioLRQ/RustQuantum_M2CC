//! Gaussian basis functions: primitives and contracted functions.
//!
//! Fields are private. `new` validates its arguments and returns an error;
//! `new_unchecked` only checks them with `debug_assert!` and is meant for
//! callers that already hold valid data.

use crate::QuantumError;
use crate::types::{AngMom, Vec3};

/// One term `coefficient · exp(−alpha · r²)` of a contracted Gaussian.
///
/// The angular factor `x^lx · y^ly · z^lz` and the centre belong to the
/// [`ContractedGaussian`] that owns the primitive.
///
/// Invariants, enforced by [`GaussianPrimitive::new`]:
///
/// - `alpha` is finite and strictly positive.
/// - `coefficient` is finite. It may be negative: contraction coefficients
///   can alternate in sign.
#[derive(Debug, Clone)]
pub struct GaussianPrimitive {
    /// Gaussian exponent in bohr⁻².
    alpha: f64,
    /// Prefactor of the primitive. The basis sets built by this crate store
    /// the contraction coefficient already multiplied by the normalisation
    /// constant of the primitive.
    coefficient: f64,
}

impl GaussianPrimitive {
    /// Builds a validated primitive.
    ///
    /// # Errors
    /// [`QuantumError::InvalidInput`] if `alpha` is not finite and strictly
    /// positive, or if `coefficient` is not finite.
    pub fn new(alpha: f64, coefficient: f64) -> Result<Self, QuantumError> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(QuantumError::InvalidInput(format!(
                "GaussianPrimitive::new: exponent {alpha} must be finite and positive"
            )));
        }
        if !coefficient.is_finite() {
            return Err(QuantumError::InvalidInput(format!(
                "GaussianPrimitive::new: coefficient {coefficient} must be finite"
            )));
        }
        Ok(Self { alpha, coefficient })
    }

    /// Builds a primitive without validation.
    ///
    /// # Panics
    /// In debug builds, if the invariants of [`Self::new`] do not hold.
    /// Release builds do not check them.
    #[must_use]
    pub fn new_unchecked(alpha: f64, coefficient: f64) -> Self {
        debug_assert!(
            alpha.is_finite() && alpha > 0.0,
            "GaussianPrimitive::new_unchecked: exponent {alpha} must be finite and positive"
        );
        debug_assert!(
            coefficient.is_finite(),
            "GaussianPrimitive::new_unchecked: coefficient {coefficient} must be finite"
        );
        Self { alpha, coefficient }
    }

    /// Gaussian exponent `alpha` in bohr⁻².
    #[must_use]
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Prefactor of the primitive (see the field documentation of the
    /// type: for the basis sets of this crate it includes the normalisation
    /// constant).
    #[must_use]
    #[inline]
    pub fn coefficient(&self) -> f64 {
        self.coefficient
    }
}

/// Contracted Cartesian Gaussian
/// `x^lx · y^ly · z^lz · Σ_i coefficient_i · exp(−alpha_i · r²)`, with
/// `x, y, z` and `r` measured from `center`.
///
/// Invariants, enforced by [`ContractedGaussian::new`]:
///
/// - `primitives` is not empty.
/// - every component of `center` is finite.
#[derive(Debug, Clone)]
pub struct ContractedGaussian {
    primitives: Vec<GaussianPrimitive>,
    /// Centre in Bohr.
    center: Vec3,
    /// Cartesian exponents `[lx, ly, lz]` (`s = [0, 0, 0]`,
    /// `px = [1, 0, 0]`, ...).
    angular_momentum: AngMom,
}

impl ContractedGaussian {
    /// Builds a validated contracted Gaussian.
    ///
    /// # Errors
    /// [`QuantumError::InvalidInput`] if `primitives` is empty or if any
    /// component of `center` is not finite.
    pub fn new(
        primitives: Vec<GaussianPrimitive>,
        center: Vec3,
        angular_momentum: AngMom,
    ) -> Result<Self, QuantumError> {
        if primitives.is_empty() {
            return Err(QuantumError::InvalidInput(
                "ContractedGaussian::new: a contraction needs at least one primitive".into(),
            ));
        }
        if center.iter().any(|c| !c.is_finite()) {
            return Err(QuantumError::InvalidInput(format!(
                "ContractedGaussian::new: non-finite centre {center:?}"
            )));
        }
        Ok(Self {
            primitives,
            center,
            angular_momentum,
        })
    }

    /// Builds a contracted Gaussian without validation.
    ///
    /// # Panics
    /// In debug builds, if the invariants of [`Self::new`] do not hold.
    /// Release builds do not check them.
    #[must_use]
    pub fn new_unchecked(
        primitives: Vec<GaussianPrimitive>,
        center: Vec3,
        angular_momentum: AngMom,
    ) -> Self {
        debug_assert!(
            !primitives.is_empty(),
            "ContractedGaussian::new_unchecked: a contraction needs at least one primitive"
        );
        debug_assert!(
            center.iter().all(|c| c.is_finite()),
            "ContractedGaussian::new_unchecked: non-finite centre {center:?}"
        );
        Self {
            primitives,
            center,
            angular_momentum,
        }
    }

    /// Primitives of the contraction.
    #[must_use]
    #[inline]
    pub fn primitives(&self) -> &[GaussianPrimitive] {
        &self.primitives
    }

    /// Centre in Bohr.
    #[must_use]
    #[inline]
    pub fn center(&self) -> Vec3 {
        self.center
    }

    /// Cartesian exponents `[lx, ly, lz]`.
    #[must_use]
    #[inline]
    pub fn angular_momentum(&self) -> AngMom {
        self.angular_momentum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_invalid_input<T>(result: &Result<T, QuantumError>) -> bool {
        matches!(result, Err(QuantumError::InvalidInput(_)))
    }

    #[test]
    fn primitive_stores_exponent_and_coefficient() {
        let p = GaussianPrimitive::new(1.5, -0.3).unwrap();
        assert_eq!(p.alpha(), 1.5);
        assert_eq!(p.coefficient(), -0.3);

        let q = GaussianPrimitive::new_unchecked(1.5, 0.8);
        assert_eq!(q.alpha(), 1.5);
        assert_eq!(q.coefficient(), 0.8);
    }

    #[test]
    fn primitive_rejects_invalid_exponent() {
        for alpha in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                is_invalid_input(&GaussianPrimitive::new(alpha, 1.0)),
                "alpha = {alpha} was accepted"
            );
        }
    }

    #[test]
    fn primitive_rejects_non_finite_coefficient() {
        for coefficient in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                is_invalid_input(&GaussianPrimitive::new(1.0, coefficient)),
                "coefficient = {coefficient} was accepted"
            );
        }
    }

    #[test]
    fn contraction_stores_primitives_centre_and_angular_momentum() {
        let primitives = vec![
            GaussianPrimitive::new(1.0, 0.5).unwrap(),
            GaussianPrimitive::new(2.0, 0.3).unwrap(),
        ];
        let f = ContractedGaussian::new(primitives, [1.0, 2.0, 3.0], [1, 0, 0]).unwrap();
        assert_eq!(f.primitives().len(), 2);
        assert_eq!(f.primitives()[1].alpha(), 2.0);
        assert_eq!(f.center(), [1.0, 2.0, 3.0]);
        assert_eq!(f.angular_momentum(), [1, 0, 0]);
    }

    #[test]
    fn contraction_rejects_empty_primitive_list() {
        let result = ContractedGaussian::new(vec![], [0.0; 3], [0, 0, 0]);
        assert!(is_invalid_input(&result));
    }

    #[test]
    fn contraction_rejects_non_finite_centre() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let primitives = vec![GaussianPrimitive::new(1.0, 1.0).unwrap()];
            let result = ContractedGaussian::new(primitives, [0.0, bad, 0.0], [0, 0, 0]);
            assert!(
                is_invalid_input(&result),
                "centre component {bad} was accepted"
            );
        }
    }
}
