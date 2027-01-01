//! Overlap integrals `⟨a|b⟩` by the Obara–Saika recurrence.
//!
//! # Reference
//!
//! S. Obara and A. Saika, *J. Chem. Phys.* **84**, 3963 (1986).

use std::f64::consts::PI;

use crate::basis::ContractedGaussian;

use super::product::GaussianProduct;

/// Overlap integral `⟨a|b⟩ = ∫ a(r) b(r) d³r` of two contracted Gaussians.
///
/// For each pair of primitives the integral factorises into one factor per
/// Cartesian direction,
/// `(π/p)^(3/2) exp(−μ|A−B|²) · s_x · s_y · s_z`, and each factor comes from
/// the Obara–Saika recurrence in that direction.
#[must_use]
pub fn overlap(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
    let la = a.angular_momentum().map(|l| l as usize);
    let lb = b.angular_momentum().map(|l| l as usize);

    let mut total = 0.0;
    for primitive_a in a.primitives() {
        for primitive_b in b.primitives() {
            let product = GaussianProduct::new(
                primitive_a.alpha(),
                a.center(),
                primitive_b.alpha(),
                b.center(),
            );
            let half_inv_p = 1.0 / (2.0 * product.p);
            let factors: f64 = (0..3)
                .map(|axis| {
                    overlap_1d(
                        la[axis],
                        lb[axis],
                        half_inv_p,
                        product.pa[axis],
                        product.pb[axis],
                    )
                })
                .product();
            total += primitive_a.coefficient()
                * primitive_b.coefficient()
                * (PI / product.p).powf(1.5)
                * product.prefactor()
                * factors;
        }
    }
    total
}

/// One-dimensional overlap of `(x − A)^i` and `(x − B)^j` over the product
/// Gaussian, divided by `√(π/p) exp(−μ (A − B)²)`.
///
/// `half_inv_p` is `1/(2p)`, `pa = P − A` and `pb = P − B`. With
/// `s_{00} = 1`, the recurrence is
///
/// ```text
/// s_{i+1,j} = (P − A) s_{ij} + (i s_{i−1,j} + j s_{i,j−1}) / (2p),
/// s_{i,j+1} = (P − B) s_{ij} + (i s_{i−1,j} + j s_{i,j−1}) / (2p).
/// ```
pub(super) fn overlap_1d(i_max: usize, j_max: usize, half_inv_p: f64, pa: f64, pb: f64) -> f64 {
    // s[i][j]
    let mut s = vec![vec![0.0; j_max + 1]; i_max + 1];
    s[0][0] = 1.0;

    for i in 0..i_max {
        let lower = if i > 0 { i as f64 * s[i - 1][0] } else { 0.0 };
        s[i + 1][0] = pa * s[i][0] + half_inv_p * lower;
    }
    for j in 0..j_max {
        for i in 0..=i_max {
            let lower_i = if i > 0 { i as f64 * s[i - 1][j] } else { 0.0 };
            let lower_j = if j > 0 { j as f64 * s[i][j - 1] } else { 0.0 };
            s[i][j + 1] = pb * s[i][j] + half_inv_p * (lower_i + lower_j);
        }
    }
    s[i_max][j_max]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::build_basis;
    use crate::integrals::reference::{self, primitive, sample_functions};
    use crate::molecule::Atom;
    use crate::types::{AngMom, Vec3, dist_squared};

    const ORIGIN: Vec3 = [0.0, 0.0, 0.0];

    #[test]
    fn recurrence_matches_low_order_closed_forms() {
        let (p, pa, pb) = (1.5, 0.3, -0.4);
        let q = 1.0 / (2.0 * p);
        let s = |i, j| overlap_1d(i, j, q, pa, pb);
        assert_eq!(s(0, 0), 1.0);
        approx::assert_relative_eq!(s(1, 0), pa, max_relative = 1e-15);
        approx::assert_relative_eq!(s(0, 1), pb, max_relative = 1e-15);
        approx::assert_relative_eq!(s(1, 1), pa * pb + q, max_relative = 1e-15);
        approx::assert_relative_eq!(s(2, 0), pa * pa + q, max_relative = 1e-15);
        approx::assert_relative_eq!(s(0, 2), pb * pb + q, max_relative = 1e-15);
        approx::assert_relative_eq!(
            s(2, 1),
            (pa * pa + q) * pb + 2.0 * pa * q,
            max_relative = 1e-15
        );
        // At the product centre only the even moments survive: (2k − 1)!! / (2p)^k.
        approx::assert_relative_eq!(
            overlap_1d(2, 2, q, 0.0, 0.0),
            3.0 * q * q,
            max_relative = 1e-15
        );
        approx::assert_relative_eq!(
            overlap_1d(3, 3, q, 0.0, 0.0),
            15.0 * q * q * q,
            max_relative = 1e-15
        );
        assert_eq!(overlap_1d(3, 2, q, 0.0, 0.0), 0.0);
    }

    #[test]
    fn two_s_primitives_give_the_closed_form() {
        // (π/p)^(3/2) exp(−μ R²)
        let cases: [(f64, Vec3, f64, Vec3); 3] = [
            (1.0, ORIGIN, 1.0, [1.0, 0.5, 0.3]),
            (0.4, [0.0, 1.0, 0.0], 2.5, ORIGIN),
            (3.0, [1.0, 2.0, 3.0], 0.7, [1.5, 1.0, 2.0]),
        ];
        for (alpha, a, beta, b) in cases {
            let p = alpha + beta;
            let expected = (PI / p).powf(1.5) * (-alpha * beta / p * dist_squared(&a, &b)).exp();
            let computed = overlap(
                &primitive(alpha, a, [0, 0, 0]),
                &primitive(beta, b, [0, 0, 0]),
            );
            approx::assert_relative_eq!(computed, expected, max_relative = 1e-15);
        }
    }

    /// Self-overlap of `x^l y^m z^n exp(−α r²)`:
    /// `(π/2α)^(3/2) (2l−1)!! (2m−1)!! (2n−1)!! / (4α)^(l+m+n)`.
    #[test]
    fn self_overlap_matches_the_closed_form_up_to_g_functions() {
        let alpha = 0.83;
        let shells: [(AngMom, f64); 8] = [
            ([0, 0, 0], 1.0),
            ([1, 0, 0], 1.0),
            ([1, 1, 0], 1.0),
            ([0, 2, 0], 3.0),
            ([1, 1, 1], 1.0),
            ([2, 0, 1], 3.0),
            ([0, 0, 3], 15.0),
            ([4, 0, 0], 105.0),
        ];
        for (l, double_factorials) in shells {
            let order = i32::try_from(l[0] + l[1] + l[2]).expect("small");
            let expected =
                (PI / (2.0 * alpha)).powf(1.5) * double_factorials / (4.0 * alpha).powi(order);
            let g = primitive(alpha, [0.4, -0.2, 0.9], l);
            approx::assert_relative_eq!(overlap(&g, &g), expected, max_relative = 1e-14);
        }
    }

    #[test]
    fn functions_of_different_parity_on_one_centre_are_orthogonal() {
        let center = [0.3, 0.1, -0.5];
        let shells: [AngMom; 6] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [0, 1, 1],
        ];
        for (i, &la) in shells.iter().enumerate() {
            for &lb in &shells[i + 1..] {
                let value = overlap(&primitive(1.2, center, la), &primitive(0.7, center, lb));
                assert_eq!(value, 0.0, "{la:?} and {lb:?}");
            }
        }
    }

    /// Every pair of the sample functions (s to f, different centres and
    /// exponents) against direct quadrature of `∫ a(r) b(r) d³r`.
    #[test]
    fn agrees_with_quadrature_of_the_definition() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let expected = reference::overlap(a, b);
                approx::assert_abs_diff_eq!(
                    overlap(a, b),
                    expected,
                    epsilon = 1e-13 * (1.0 + expected.abs())
                );
            }
        }
    }

    #[test]
    fn contraction_is_the_weighted_sum_over_primitives() {
        let a = reference::contracted(&[(1.4, 0.3), (0.35, -0.8)], [0.2, 0.0, -0.1], [1, 0, 1]);
        let b = reference::contracted(
            &[(2.2, 0.5), (0.6, 0.9), (0.15, 0.4)],
            [-0.3, 0.6, 0.4],
            [0, 2, 0],
        );
        let expected = reference::overlap(&a, &b);
        approx::assert_relative_eq!(overlap(&a, &b), expected, max_relative = 1e-12);
    }

    #[test]
    fn is_symmetric() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                approx::assert_relative_eq!(overlap(a, b), overlap(b, a), max_relative = 1e-13);
            }
        }
    }

    #[test]
    fn does_not_change_when_the_molecule_is_moved() {
        let shift = [1.5, -2.3, 0.7];
        let moved = |g: &ContractedGaussian| {
            let c = g.center();
            ContractedGaussian::new_unchecked(
                g.primitives().to_vec(),
                [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]],
                g.angular_momentum(),
            )
        };
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let here = overlap(a, b);
                let there = overlap(&moved(a), &moved(b));
                approx::assert_abs_diff_eq!(here, there, epsilon = 1e-14 * (1.0 + here.abs()));
            }
        }
    }

    #[test]
    fn decays_with_the_distance() {
        let near = primitive(1.0, ORIGIN, [0, 0, 0]);
        let mut previous = f64::INFINITY;
        for distance in [1.0, 5.0, 10.0, 20.0] {
            let value = overlap(&near, &primitive(1.0, [distance, 0.0, 0.0], [0, 0, 0]));
            assert!(value > 0.0 && value < previous, "distance {distance}");
            previous = value;
        }
        // exp(−200) for the last one.
        assert!(previous < 1e-80);
    }

    /// The STO-3G functions are normalised to the precision of the published
    /// expansions (see `basis::sto3g`).
    #[test]
    fn sto3g_functions_have_unit_self_overlap() {
        let atoms = [
            Atom::new_unchecked(1, ORIGIN),
            Atom::new_unchecked(8, [0.0, 0.0, 2.0]),
            Atom::new_unchecked(26, [3.0, 0.0, 0.0]),
        ];
        let basis = build_basis(&atoms).expect("H, O and Fe are in the table");
        // Iron: 1s, 2sp, 3sp, 4sp and the six Cartesian components of 3d.
        assert_eq!(basis.len(), 1 + 5 + 19);
        for function in &basis {
            approx::assert_abs_diff_eq!(overlap(function, function), 1.0, epsilon = 1e-8);
        }
    }
}
