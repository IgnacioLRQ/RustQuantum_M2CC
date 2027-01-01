//! Construction and normalisation of Cartesian Gaussian basis functions.
//!
//! A primitive `x^lx · y^ly · z^lz · exp(−α r²)` is normalised by
//!
//! `N = (2α/π)^(3/4) · (4α)^(L/2) / √((2lx−1)!! · (2ly−1)!! · (2lz−1)!!)`
//!
//! with `L = lx + ly + lz`. The constant follows from the one-dimensional
//! integral `∫ x^(2l) · exp(−2α x²) dx = (2l−1)!! / (4α)^l · √(π / 2α)`.
//!
//! Each Cartesian component is normalised on its own, so `dxx` and `dxy`
//! carry different constants (they differ by a factor `√3`).

use super::gaussian::{ContractedGaussian, GaussianPrimitive};
use crate::types::{AngMom, Vec3};
use std::f64::consts::PI;

/// Cartesian components `[lx, ly, lz]` with `lx + ly + lz = l`, ordered by
/// decreasing `lx` and then by decreasing `ly`: `x, y, z` for a p shell and
/// `xx, xy, xz, yy, yz, zz` for a d shell. There are `(l+1)(l+2)/2` of them.
fn cartesian_components(l: u32) -> Vec<AngMom> {
    let mut components = Vec::with_capacity(((l + 1) * (l + 2) / 2) as usize);
    for lx in (0..=l).rev() {
        for ly in (0..=(l - lx)).rev() {
            components.push([lx, ly, l - lx - ly]);
        }
    }
    components
}

/// Builds the `(l+1)(l+2)/2` Cartesian functions of angular momentum `l`
/// that share one set of exponents and contraction coefficients.
///
/// The contraction coefficients refer to normalised primitives, as basis-set
/// libraries tabulate them. Each primitive stores the product of its
/// contraction coefficient and its normalisation constant; the contracted
/// function is not renormalised afterwards.
pub(super) fn make_functions<const N: usize>(
    center: Vec3,
    exponents: &[f64; N],
    coefficients: &[f64; N],
    l: u32,
) -> Vec<ContractedGaussian> {
    cartesian_components(l)
        .into_iter()
        .map(|ang_mom| {
            let primitives = exponents
                .iter()
                .zip(coefficients)
                .map(|(&alpha, &c)| {
                    GaussianPrimitive::new_unchecked(alpha, c * normalization(alpha, ang_mom))
                })
                .collect();
            ContractedGaussian::new_unchecked(primitives, center, ang_mom)
        })
        .collect()
}

/// Normalisation constant of the primitive Cartesian Gaussian with exponent
/// `alpha` and Cartesian exponents `ang_mom` (see the module documentation).
fn normalization(alpha: f64, ang_mom: AngMom) -> f64 {
    let l_total = ang_mom[0] + ang_mom[1] + ang_mom[2];
    let radial = (2.0 * alpha / PI).powf(0.75) * (4.0 * alpha).powf(f64::from(l_total) * 0.5);
    let angular: f64 = ang_mom.iter().map(|&l| odd_double_factorial(l)).product();
    radial / angular.sqrt()
}

/// `(2n − 1)!! = 1 · 3 · 5 ··· (2n − 1)`; the empty product `1` for `n = 0`.
fn odd_double_factorial(n: u32) -> f64 {
    (1..=n).map(|k| f64::from(2 * k - 1)).product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn cartesian_components_follow_the_documented_order() {
        assert_eq!(cartesian_components(0), vec![[0, 0, 0]]);
        assert_eq!(
            cartesian_components(1),
            vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        );
        assert_eq!(
            cartesian_components(2),
            vec![
                [2, 0, 0],
                [1, 1, 0],
                [1, 0, 1],
                [0, 2, 0],
                [0, 1, 1],
                [0, 0, 2]
            ]
        );
    }

    #[test]
    fn cartesian_components_count_and_sum() {
        for l in 0..=4u32 {
            let components = cartesian_components(l);
            assert_eq!(components.len() as u32, (l + 1) * (l + 2) / 2);
            assert!(components.iter().all(|c| c[0] + c[1] + c[2] == l));
        }
    }

    #[test]
    fn odd_double_factorial_values() {
        let expected = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0];
        for (n, &value) in expected.iter().enumerate() {
            assert_eq!(odd_double_factorial(n as u32), value);
        }
    }

    /// Closed forms for s, p and d primitives, written out independently of
    /// the general formula: `N_s = (2α/π)^(3/4)`, `N_p = (128 α⁵/π³)^(1/4)`,
    /// `N_dxy = (2048 α⁷/π³)^(1/4)` and `N_dxx = N_dxy / √3`.
    #[test]
    fn normalization_matches_closed_forms() {
        for alpha in [0.05, 0.38, 1.0, 7.3, 130.7, 6_264.6] {
            let n_s = (2.0 * alpha / PI).powf(0.75);
            let n_p = (128.0 * alpha.powi(5) / PI.powi(3)).powf(0.25);
            let n_dxy = (2048.0 * alpha.powi(7) / PI.powi(3)).powf(0.25);

            assert_relative_eq!(normalization(alpha, [0, 0, 0]), n_s, max_relative = 1e-14);
            for p in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
                assert_relative_eq!(normalization(alpha, p), n_p, max_relative = 1e-14);
            }
            for d in [[1, 1, 0], [1, 0, 1], [0, 1, 1]] {
                assert_relative_eq!(normalization(alpha, d), n_dxy, max_relative = 1e-14);
            }
            for d in [[2, 0, 0], [0, 2, 0], [0, 0, 2]] {
                assert_relative_eq!(
                    normalization(alpha, d),
                    n_dxy / 3.0_f64.sqrt(),
                    max_relative = 1e-14
                );
            }
        }
    }

    #[test]
    fn make_functions_multiplies_coefficient_and_normalisation() {
        let center = [0.5, -1.0, 2.0];
        let exponents = [3.0, 0.7];
        let coefficients = [0.4, -0.6];

        let functions = make_functions(center, &exponents, &coefficients, 1);
        assert_eq!(functions.len(), 3);
        for (f, ang_mom) in functions.iter().zip(cartesian_components(1)) {
            assert_eq!(f.center(), center);
            assert_eq!(f.angular_momentum(), ang_mom);
            assert_eq!(f.primitives().len(), 2);
            for (k, p) in f.primitives().iter().enumerate() {
                assert_eq!(p.alpha(), exponents[k]);
                assert_eq!(
                    p.coefficient(),
                    coefficients[k] * normalization(exponents[k], ang_mom)
                );
            }
        }
    }
}
