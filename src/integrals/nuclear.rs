//! Nuclear-attraction integrals `⟨a|−Z/|r−C||b⟩` by the McMurchie–Davidson
//! scheme.
//!
//! # Reference
//!
//! L. E. McMurchie and E. R. Davidson, *J. Comput. Phys.* **26**, 218 (1978).

use std::f64::consts::PI;

use crate::basis::ContractedGaussian;
use crate::types::Vec3;

use super::hermite::{CoulombIntegrals, hermite_pairs};

/// Attraction between the charge distribution `a(r) b(r)` and a point charge
/// `charge` at `nucleus`, in hartree:
/// `⟨a| −charge / |r − nucleus| |b⟩`.
///
/// The sign convention is that of an electron: the result is negative for a
/// positive nuclear charge. For each pair of primitives,
///
/// ```text
/// −charge · (2π/p) · Σ_{tuv} E_t E_u E_v R_{tuv}(p, P − C),
/// ```
///
/// with the Hermite expansion coefficients `E` and the Hermite Coulomb
/// integrals `R` built on the Boys function.
#[must_use]
pub fn nuclear_attraction(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    nucleus: &Vec3,
    charge: f64,
) -> f64 {
    let la = a.angular_momentum();
    let lb = b.angular_momentum();
    let max: [usize; 3] = std::array::from_fn(|axis| (la[axis] + lb[axis]) as usize);

    let mut total = 0.0;
    for pair in hermite_pairs(a, b) {
        let pc = [
            pair.center[0] - nucleus[0],
            pair.center[1] - nucleus[1],
            pair.center[2] - nucleus[2],
        ];
        let r = CoulombIntegrals::new(max, pair.p, pc);

        let mut sum = 0.0;
        for (t, ex) in pair.e[0].iter().enumerate() {
            for (u, ey) in pair.e[1].iter().enumerate() {
                for (v, ez) in pair.e[2].iter().enumerate() {
                    sum += ex * ey * ez * r.get(t, u, v);
                }
            }
        }
        total += pair.coefficient * (-charge * 2.0 * PI / pair.p) * sum;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::overlap;
    use crate::integrals::reference::{self, primitive, sample_functions};

    const ORIGIN: Vec3 = [0.0, 0.0, 0.0];

    /// Nuclei close to the functions, in between them and far away, so that
    /// the Boys function is evaluated on both of its branches.
    const NUCLEI: [Vec3; 4] = [
        [0.1, -0.3, 0.4],
        [0.25, 0.15, -0.05],
        [1.9, -1.4, 2.2],
        [-4.5, 3.0, 2.5],
    ];

    #[test]
    fn s_functions_on_the_nucleus_give_the_closed_form() {
        // −Z · 2π / p for two s primitives centred on the nucleus.
        let (alpha, beta, charge) = (1.3, 0.45, 3.0);
        let a = primitive(alpha, [0.2, 0.4, -0.1], [0, 0, 0]);
        let b = primitive(beta, [0.2, 0.4, -0.1], [0, 0, 0]);
        let expected = -charge * 2.0 * PI / (alpha + beta);
        approx::assert_relative_eq!(
            nuclear_attraction(&a, &b, &[0.2, 0.4, -0.1], charge),
            expected,
            max_relative = 1e-15
        );
    }

    #[test]
    fn two_s_primitives_give_the_closed_form() {
        // −Z (2π/p) exp(−μ|A−B|²) F_0(p |P−C|²)
        let (alpha, a) = (0.8, [0.0, 0.3, -0.2]);
        let (beta, b) = (1.9, [0.7, -0.4, 0.5]);
        let p = alpha + beta;
        let center: Vec3 = std::array::from_fn(|i| (alpha * a[i] + beta * b[i]) / p);
        let k = (-alpha * beta / p * crate::types::dist_squared(&a, &b)).exp();
        for nucleus in NUCLEI {
            let t = p * crate::types::dist_squared(&center, &nucleus);
            let expected = -2.0 * (2.0 * PI / p) * k * reference::f0(t);
            let computed = nuclear_attraction(
                &primitive(alpha, a, [0, 0, 0]),
                &primitive(beta, b, [0, 0, 0]),
                &nucleus,
                2.0,
            );
            approx::assert_relative_eq!(computed, expected, max_relative = 1e-14);
        }
    }

    /// Expectation values of `1/r` for functions centred on the nucleus,
    /// relative to the self-overlap: `2 √(2α/π)` times 1 for s, 2/3 for p.
    #[test]
    fn expectation_values_on_the_nucleus_match_the_closed_form() {
        let alpha = 0.9;
        let unit = 2.0 * (2.0 * alpha / PI).sqrt();
        let cases = [
            ([0, 0, 0], 1.0),
            ([1, 0, 0], 2.0 / 3.0),
            ([0, 0, 1], 2.0 / 3.0),
        ];
        for (l, factor) in cases {
            let g = primitive(alpha, ORIGIN, l);
            let ratio = nuclear_attraction(&g, &g, &ORIGIN, 1.0) / overlap(&g, &g);
            approx::assert_relative_eq!(ratio, -unit * factor, max_relative = 1e-14);
        }
    }

    /// Every pair of the sample functions (s to f) and four positions of the
    /// nucleus against quadrature of the definition.
    #[test]
    fn agrees_with_quadrature_of_the_definition() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                for nucleus in &NUCLEI {
                    let expected = reference::nuclear_attraction(a, b, nucleus, 1.0);
                    approx::assert_abs_diff_eq!(
                        nuclear_attraction(a, b, nucleus, 1.0),
                        expected,
                        epsilon = 1e-13 * (1.0 + expected.abs())
                    );
                }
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
        let nucleus = [0.4, 0.3, -0.6];
        let expected = reference::nuclear_attraction(&a, &b, &nucleus, 6.0);
        approx::assert_relative_eq!(
            nuclear_attraction(&a, &b, &nucleus, 6.0),
            expected,
            max_relative = 1e-11
        );
    }

    #[test]
    fn is_symmetric() {
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let ab = nuclear_attraction(a, b, &NUCLEI[1], 1.0);
                let ba = nuclear_attraction(b, a, &NUCLEI[1], 1.0);
                approx::assert_abs_diff_eq!(ab, ba, epsilon = 1e-13 * (1.0 + ab.abs()));
            }
        }
    }

    #[test]
    fn is_proportional_to_the_charge() {
        let functions = sample_functions();
        let (a, b) = (&functions[1], &functions[3]);
        let unit = nuclear_attraction(a, b, &NUCLEI[0], 1.0);
        assert_eq!(nuclear_attraction(a, b, &NUCLEI[0], 8.0), 8.0 * unit);
        assert_eq!(nuclear_attraction(a, b, &NUCLEI[0], -1.0), -unit);
        assert_eq!(nuclear_attraction(a, b, &NUCLEI[0], 0.0), 0.0);
    }

    #[test]
    fn does_not_change_when_everything_is_moved() {
        let shift = [1.5, -2.3, 0.7];
        let moved_point = |c: Vec3| [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]];
        let moved = |g: &ContractedGaussian| {
            ContractedGaussian::new_unchecked(
                g.primitives().to_vec(),
                moved_point(g.center()),
                g.angular_momentum(),
            )
        };
        let functions = sample_functions();
        for a in &functions {
            for b in &functions {
                let here = nuclear_attraction(a, b, &NUCLEI[0], 1.0);
                let there = nuclear_attraction(&moved(a), &moved(b), &moved_point(NUCLEI[0]), 1.0);
                approx::assert_abs_diff_eq!(here, there, epsilon = 1e-12 * (1.0 + here.abs()));
            }
        }
    }

    /// Far from the charge distribution the nucleus sees a point charge:
    /// `−Z ⟨a|b⟩ / R` for two s functions, whose product has no multipoles
    /// beyond the charge about its own centre.
    #[test]
    fn a_distant_nucleus_sees_a_point_charge() {
        let (alpha, a) = (1.1, [0.0, 0.2, 0.0]);
        let (beta, b) = (0.6, [0.3, -0.1, 0.4]);
        let (ga, gb) = (
            primitive(alpha, a, [0, 0, 0]),
            primitive(beta, b, [0, 0, 0]),
        );
        let p = alpha + beta;
        let center: Vec3 = std::array::from_fn(|i| (alpha * a[i] + beta * b[i]) / p);
        let nucleus = [center[0] + 12.0, center[1] - 9.0, center[2] + 20.0];
        let expected = -overlap(&ga, &gb) / 25.0;
        approx::assert_relative_eq!(
            nuclear_attraction(&ga, &gb, &nucleus, 1.0),
            expected,
            max_relative = 1e-14
        );
    }
}
