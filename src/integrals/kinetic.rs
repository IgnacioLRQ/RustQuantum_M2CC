//! Kinetic-energy integrals `⟨a|−½∇²|b⟩`.
//!
//! The Laplacian acts on the ket. On one Cartesian factor,
//!
//! ```text
//! −½ d²/dx² [x^j exp(−β x²)] = [−½ j(j−1) x^(j−2) + β(2j+1) x^j − 2β² x^(j+2)] exp(−β x²),
//! ```
//!
//! so every kinetic integral is a combination of overlaps whose ket has its
//! angular momentum shifted by −2, 0 and +2. Those overlaps come from the
//! Obara–Saika recurrence in [`super::overlap`].

use std::f64::consts::PI;

use crate::basis::ContractedGaussian;

use super::overlap::overlap_1d;
use super::product::GaussianProduct;

/// Kinetic-energy integral `⟨a|−½∇²|b⟩` of two contracted Gaussians, in
/// hartree.
#[must_use]
pub fn kinetic(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
    let la = a.angular_momentum().map(|l| l as usize);
    let lb = b.angular_momentum().map(|l| l as usize);

    let mut total = 0.0;
    for primitive_a in a.primitives() {
        for primitive_b in b.primitives() {
            let beta = primitive_b.alpha();
            let product = GaussianProduct::new(primitive_a.alpha(), a.center(), beta, b.center());
            let half_inv_p = 1.0 / (2.0 * product.p);

            // Overlap and kinetic factor along each direction.
            let mut s = [0.0; 3];
            let mut t = [0.0; 3];
            for axis in 0..3 {
                let (pa, pb) = (product.pa[axis], product.pb[axis]);
                let (i, j) = (la[axis], lb[axis]);
                s[axis] = overlap_1d(i, j, half_inv_p, pa, pb);
                t[axis] = beta * (2 * j + 1) as f64 * s[axis]
                    - 2.0 * beta * beta * overlap_1d(i, j + 2, half_inv_p, pa, pb);
                if j >= 2 {
                    t[axis] -=
                        0.5 * (j * (j - 1)) as f64 * overlap_1d(i, j - 2, half_inv_p, pa, pb);
                }
            }

            total += primitive_a.coefficient()
                * primitive_b.coefficient()
                * (PI / product.p).powf(1.5)
                * product.prefactor()
                * (t[0] * s[1] * s[2] + s[0] * t[1] * s[2] + s[0] * s[1] * t[2]);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::overlap;
    use crate::integrals::reference::{self, primitive, sample_functions};
    use crate::types::{AngMom, Vec3, dist_squared};

    const ORIGIN: Vec3 = [0.0, 0.0, 0.0];

    #[test]
    fn two_s_primitives_give_the_closed_form() {
        // μ (3 − 2μR²) times the overlap.
        let cases: [(f64, Vec3, f64, Vec3); 3] = [
            (1.0, ORIGIN, 1.0, [1.0, 0.5, 0.3]),
            (0.4, [0.0, 1.0, 0.0], 2.5, ORIGIN),
            (3.0, [1.0, 2.0, 3.0], 0.7, [1.5, 1.0, 2.0]),
        ];
        for (alpha, a, beta, b) in cases {
            let (ga, gb) = (
                primitive(alpha, a, [0, 0, 0]),
                primitive(beta, b, [0, 0, 0]),
            );
            let mu = alpha * beta / (alpha + beta);
            let expected = mu * (3.0 - 2.0 * mu * dist_squared(&a, &b)) * overlap(&ga, &gb);
            approx::assert_relative_eq!(kinetic(&ga, &gb), expected, max_relative = 1e-14);
        }
    }

    /// For `x^l y^m z^n exp(−α r²)` the expectation value of the kinetic
    /// energy is `α Σ (4k − 1) / (2 (2k − 1))` over `k = l, m, n`: α/2 for an
    /// s factor, 3α/2 for p, 7α/6 for d, 11α/10 for f.
    #[test]
    fn expectation_values_match_the_closed_form_up_to_f_functions() {
        let alpha = 1.37;
        let per_factor = |k: u32| {
            let k = f64::from(k);
            (4.0 * k - 1.0) / (2.0 * (2.0 * k - 1.0))
        };
        let shells: [AngMom; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 1],
            [2, 0, 0],
            [1, 1, 1],
            [0, 2, 1],
            [0, 0, 3],
            [2, 2, 0],
        ];
        for l in shells {
            let g = primitive(alpha, [0.2, -0.6, 0.1], l);
            let expected = alpha * l.iter().map(|&k| per_factor(k)).sum::<f64>();
            approx::assert_relative_eq!(
                kinetic(&g, &g) / overlap(&g, &g),
                expected,
                max_relative = 1e-13
            );
        }
        // The values quoted above, written out.
        let ratio = |l: AngMom| {
            let g = primitive(alpha, ORIGIN, l);
            kinetic(&g, &g) / overlap(&g, &g) / alpha
        };
        approx::assert_relative_eq!(ratio([0, 0, 0]), 1.5, max_relative = 1e-14);
        approx::assert_relative_eq!(ratio([1, 0, 0]), 2.5, max_relative = 1e-14);
        approx::assert_relative_eq!(ratio([1, 1, 0]), 3.5, max_relative = 1e-14);
        approx::assert_relative_eq!(ratio([2, 0, 0]), 13.0 / 6.0, max_relative = 1e-14);
    }

    /// Every pair of the sample functions against quadrature of the
    /// symmetric form `½ ∫ ∇a · ∇b d³r`, which never applies a second
    /// derivative.
    #[test]
    fn agrees_with_quadrature_of_the_gradient_form() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let expected = reference::kinetic(a, b);
                approx::assert_abs_diff_eq!(
                    kinetic(a, b),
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
        let expected = reference::kinetic(&a, &b);
        approx::assert_relative_eq!(kinetic(&a, &b), expected, max_relative = 1e-12);
    }

    /// The operator is Hermitian although the code applies it to the ket only.
    #[test]
    fn is_symmetric() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let (ab, ba) = (kinetic(a, b), kinetic(b, a));
                approx::assert_abs_diff_eq!(ab, ba, epsilon = 1e-13 * (1.0 + ab.abs()));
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
                let here = kinetic(a, b);
                let there = kinetic(&moved(a), &moved(b));
                approx::assert_abs_diff_eq!(here, there, epsilon = 1e-13 * (1.0 + here.abs()));
            }
        }
    }

    #[test]
    fn diagonal_elements_are_positive() {
        for g in &sample_functions() {
            assert!(kinetic(g, g) > 0.0);
        }
    }
}
