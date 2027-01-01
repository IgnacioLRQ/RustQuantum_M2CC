//! Two-electron repulsion integrals `(ab|cd)` by the McMurchie–Davidson
//! scheme.
//!
//! # Reference
//!
//! L. E. McMurchie and E. R. Davidson, *J. Comput. Phys.* **26**, 218 (1978).

use std::f64::consts::PI;

use crate::basis::ContractedGaussian;

use super::hermite::{CoulombIntegrals, hermite_pairs};

/// Electron-repulsion integral in chemists' (Mulliken) notation, in hartree:
///
/// ```text
/// (ab|cd) = ∫∫ a(r₁) b(r₁) · 1/|r₁ − r₂| · c(r₂) d(r₂) d³r₁ d³r₂.
/// ```
///
/// `a` and `b` belong to the first electron, `c` and `d` to the second. For
/// each quartet of primitives, with `p` and `q` the total exponents of the
/// two pairs and `P`, `Q` their centres,
///
/// ```text
/// 2π^(5/2) / (p q √(p+q)) · Σ_{tuv} E^{ab}_{tuv} Σ_{τνφ} (−1)^(τ+ν+φ) E^{cd}_{τνφ}
///                                           · R_{t+τ, u+ν, v+φ}(pq/(p+q), P − Q).
/// ```
#[must_use]
pub fn electron_repulsion(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    c: &ContractedGaussian,
    d: &ContractedGaussian,
) -> f64 {
    let bra = hermite_pairs(a, b);
    let mut ket = hermite_pairs(c, d);
    // The sign (−1)^(τ+ν+φ) is the product of one sign per direction: fold
    // it into the coefficients of the second pair once and for all.
    for pair in &mut ket {
        for coefficients in &mut pair.e {
            for value in coefficients.iter_mut().skip(1).step_by(2) {
                *value = -*value;
            }
        }
    }

    let angular_momenta = [a, b, c, d].map(ContractedGaussian::angular_momentum);
    let max: [usize; 3] =
        std::array::from_fn(|axis| angular_momenta.iter().map(|l| l[axis] as usize).sum());

    let mut total = 0.0;
    for bra_pair in &bra {
        for ket_pair in &ket {
            let (p, q) = (bra_pair.p, ket_pair.p);
            let pq = [
                bra_pair.center[0] - ket_pair.center[0],
                bra_pair.center[1] - ket_pair.center[1],
                bra_pair.center[2] - ket_pair.center[2],
            ];
            let r = CoulombIntegrals::new(max, p * q / (p + q), pq);

            let mut sum = 0.0;
            for (t, ex) in bra_pair.e[0].iter().enumerate() {
                for (u, ey) in bra_pair.e[1].iter().enumerate() {
                    for (v, ez) in bra_pair.e[2].iter().enumerate() {
                        let e_bra = ex * ey * ez;
                        // Exact zeros are common (odd orders vanish when the
                        // two functions share a centre) and cost nothing to
                        // skip; nothing else is screened here.
                        if e_bra == 0.0 {
                            continue;
                        }
                        for (tau, fx) in ket_pair.e[0].iter().enumerate() {
                            for (nu, fy) in ket_pair.e[1].iter().enumerate() {
                                for (phi, fz) in ket_pair.e[2].iter().enumerate() {
                                    sum += e_bra * (fx * fy * fz) * r.get(t + tau, u + nu, v + phi);
                                }
                            }
                        }
                    }
                }
            }

            let prefactor = 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt());
            total += bra_pair.coefficient * ket_pair.coefficient * prefactor * sum;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::reference::{self, primitive, sample_functions};
    use crate::types::{Vec3, dist_squared};

    const ORIGIN: Vec3 = [0.0, 0.0, 0.0];

    /// Quartets of the sample functions, by index: every angular momentum
    /// from s to f, three and four different centres, repeated functions.
    const QUARTETS: [[usize; 4]; 14] = [
        [0, 0, 0, 0],
        [0, 4, 0, 4],
        [1, 0, 0, 0],
        [1, 0, 4, 0],
        [1, 1, 4, 4],
        [1, 4, 0, 2],
        [2, 0, 0, 0],
        [3, 0, 4, 1],
        [3, 2, 0, 0],
        [2, 3, 3, 2],
        [3, 3, 2, 2],
        [5, 0, 1, 4],
        [6, 1, 2, 0],
        [5, 6, 3, 2],
    ];

    #[test]
    fn four_s_primitives_on_one_centre_give_the_closed_form() {
        // 2π^(5/2) / (p q √(p+q))
        let exponents = [0.7, 1.9, 0.4, 2.6];
        let [a, b, c, d] = exponents.map(|alpha| primitive(alpha, [0.3, -0.2, 0.5], [0, 0, 0]));
        let (p, q): (f64, f64) = (0.7 + 1.9, 0.4 + 2.6);
        let expected = 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt());
        approx::assert_relative_eq!(
            electron_repulsion(&a, &b, &c, &d),
            expected,
            max_relative = 1e-15
        );
    }

    #[test]
    fn four_s_primitives_give_the_closed_form() {
        // 2π^(5/2) / (p q √(p+q)) · K_ab K_cd · F_0(pq/(p+q) |P−Q|²)
        let functions: [(f64, Vec3); 4] = [
            (0.7, [0.0, 0.3, -0.2]),
            (1.9, [0.7, -0.4, 0.5]),
            (0.4, [-0.6, 0.1, 0.9]),
            (2.6, [0.2, 1.1, -0.3]),
        ];
        let pair = |(alpha, a): (f64, Vec3), (beta, b): (f64, Vec3)| {
            let p = alpha + beta;
            let center: Vec3 = std::array::from_fn(|i| (alpha * a[i] + beta * b[i]) / p);
            (p, center, (-alpha * beta / p * dist_squared(&a, &b)).exp())
        };
        let (p, center_p, k_ab) = pair(functions[0], functions[1]);
        let (q, center_q, k_cd) = pair(functions[2], functions[3]);
        let t = p * q / (p + q) * dist_squared(&center_p, &center_q);
        let expected =
            2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()) * k_ab * k_cd * reference::f0(t);

        let [a, b, c, d] = functions.map(|(alpha, center)| primitive(alpha, center, [0, 0, 0]));
        approx::assert_relative_eq!(
            electron_repulsion(&a, &b, &c, &d),
            expected,
            max_relative = 1e-14
        );
    }

    /// Fourteen quartets, from `(ss|ss)` to quartets of d and f functions on
    /// four centres, against quadrature of the definition.
    #[test]
    fn agrees_with_quadrature_of_the_definition() {
        let f = sample_functions();
        for [i, j, k, l] in QUARTETS {
            let expected = reference::electron_repulsion(&f[i], &f[j], &f[k], &f[l]);
            assert!(expected.abs() > 1e-5, "the sample quartets do not vanish");
            approx::assert_relative_eq!(
                electron_repulsion(&f[i], &f[j], &f[k], &f[l]),
                expected,
                max_relative = 1e-12
            );
        }
    }

    /// Regression test for the Boys function at the distances where the
    /// first version of this module lost accuracy: `(dd|dd)` between two
    /// centres, with the argument of the Boys function between 15 and 30.
    #[test]
    fn d_quartets_at_intermediate_distances_agree_with_quadrature() {
        for distance in [2.9, 3.3, 3.7, 4.1] {
            let a = primitive(1.8, ORIGIN, [2, 0, 0]);
            let b = primitive(1.8, ORIGIN, [1, 1, 0]);
            let c = primitive(1.8, [distance, 0.0, 0.0], [2, 0, 0]);
            let d = primitive(1.8, [distance, 0.0, 0.0], [0, 0, 2]);
            for (first, second) in [(&a, &c), (&b, &d), (&a, &d)] {
                let expected = reference::electron_repulsion(first, first, second, second);
                approx::assert_relative_eq!(
                    electron_repulsion(first, first, second, second),
                    expected,
                    max_relative = 1e-12
                );
            }
        }
    }

    #[test]
    fn has_the_eightfold_permutation_symmetry() {
        let f = sample_functions();
        for [i, j, k, l] in QUARTETS {
            let (a, b, c, d) = (&f[i], &f[j], &f[k], &f[l]);
            let value = electron_repulsion(a, b, c, d);
            let permuted = [
                electron_repulsion(b, a, c, d),
                electron_repulsion(a, b, d, c),
                electron_repulsion(b, a, d, c),
                electron_repulsion(c, d, a, b),
                electron_repulsion(d, c, a, b),
                electron_repulsion(c, d, b, a),
                electron_repulsion(d, c, b, a),
            ];
            for other in permuted {
                approx::assert_abs_diff_eq!(value, other, epsilon = 1e-13 * (1.0 + value.abs()));
            }
        }
    }

    #[test]
    fn contraction_is_the_weighted_sum_over_primitives() {
        let a = reference::contracted(&[(1.4, 0.3), (0.35, -0.8)], [0.2, 0.0, -0.1], [1, 0, 0]);
        let b = reference::contracted(&[(2.2, 0.5), (0.6, 0.9)], [-0.3, 0.6, 0.4], [0, 0, 0]);
        let c = primitive(0.9, [0.5, 0.5, -0.5], [0, 1, 0]);
        let mut expected = 0.0;
        for (alpha, ca) in [(1.4, 0.3), (0.35, -0.8)] {
            for (beta, cb) in [(2.2, 0.5), (0.6, 0.9)] {
                let pa = primitive(alpha, a.center(), a.angular_momentum());
                let pb = primitive(beta, b.center(), b.angular_momentum());
                expected += ca * cb * electron_repulsion(&pa, &pb, &c, &c);
            }
        }
        approx::assert_relative_eq!(
            electron_repulsion(&a, &b, &c, &c),
            expected,
            max_relative = 1e-13
        );
        approx::assert_relative_eq!(
            electron_repulsion(&c, &c, &b, &a),
            expected,
            max_relative = 1e-13
        );
    }

    /// `(ab|ab)` is the self-repulsion of the distribution `a·b`: positive,
    /// and an upper bound through the Cauchy–Schwarz inequality
    /// `(ab|cd)² ≤ (ab|ab)(cd|cd)`.
    #[test]
    fn satisfies_the_schwarz_inequality() {
        let f = sample_functions();
        for [i, j, k, l] in QUARTETS {
            let (a, b, c, d) = (&f[i], &f[j], &f[k], &f[l]);
            let abab = electron_repulsion(a, b, a, b);
            let cdcd = electron_repulsion(c, d, c, d);
            let abcd = electron_repulsion(a, b, c, d);
            assert!(abab > 0.0 && cdcd > 0.0);
            assert!(abcd * abcd <= abab * cdcd * (1.0 + 1e-12));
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
        let f = sample_functions();
        for [i, j, k, l] in QUARTETS {
            let here = electron_repulsion(&f[i], &f[j], &f[k], &f[l]);
            let there =
                electron_repulsion(&moved(&f[i]), &moved(&f[j]), &moved(&f[k]), &moved(&f[l]));
            approx::assert_abs_diff_eq!(here, there, epsilon = 1e-12 * (1.0 + here.abs()));
        }
    }

    /// Two spherical charge distributions far apart repel like point
    /// charges: `(aa|cc) → ⟨a|a⟩⟨c|c⟩ / R`.
    #[test]
    fn distant_spherical_distributions_repel_like_point_charges() {
        let a = primitive(1.1, ORIGIN, [0, 0, 0]);
        let c = primitive(0.6, [12.0, -9.0, 20.0], [0, 0, 0]);
        let charges = crate::integrals::overlap(&a, &a) * crate::integrals::overlap(&c, &c);
        approx::assert_relative_eq!(
            electron_repulsion(&a, &a, &c, &c),
            charges / 25.0,
            max_relative = 1e-14
        );
    }
}
