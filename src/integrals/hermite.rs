//! Hermite Gaussians: the two building blocks of the McMurchie–Davidson
//! scheme for Coulomb integrals.
//!
//! A product of two Cartesian Gaussians is first rewritten, one Cartesian
//! direction at a time, as a combination of Hermite Gaussians
//! `Λ_t(x) = (∂/∂P)^t exp(−p (x − P)²)` centred on the product centre `P`:
//!
//! ```text
//! (x − A)^i exp(−α (x − A)²) · (x − B)^j exp(−β (x − B)²) = Σ_{t=0}^{i+j} E_t^{ij} Λ_t(x).
//! ```
//!
//! The Coulomb interaction of Hermite Gaussians is then a derivative of the
//! interaction of spherical ones, which gives the integrals `R_{tuv}` built
//! on the Boys function.
//!
//! # References
//!
//! - L. E. McMurchie and E. R. Davidson, *J. Comput. Phys.* **26**, 218 (1978).
//! - T. Helgaker, P. Jørgensen and J. Olsen, *Molecular Electronic-Structure
//!   Theory* (Wiley, 2000), sections 9.5 and 9.9.

use crate::basis::ContractedGaussian;
use crate::types::Vec3;

use super::boys::boys;
use super::product::GaussianProduct;

/// Expansion coefficients `E_0^{ij}, …, E_{i+j}^{ij}` along one direction.
///
/// `p` is the total exponent, `k_ab = exp(−μ (A − B)²)` the factor of the
/// product theorem for this direction, and `pa = P − A`, `pb = P − B`.
///
/// Starting from `E_0^{00} = k_ab`, the angular momentum is raised one unit
/// at a time with
///
/// ```text
/// E_t^{i+1,j} = E_{t−1}^{ij} / (2p) + (P − A) E_t^{ij} + (t + 1) E_{t+1}^{ij},
/// ```
///
/// and the same relation with `P − B` for `j`. Each step needs only the
/// coefficients of the step before, so a single row is updated in place.
pub(super) fn expansion_coefficients(
    i: usize,
    j: usize,
    p: f64,
    k_ab: f64,
    pa: f64,
    pb: f64,
) -> Vec<f64> {
    let mut e = vec![0.0; i + j + 1];
    e[0] = k_ab;
    let half_inv_p = 1.0 / (2.0 * p);

    for order in 0..(i + j) {
        let shift = if order < i { pa } else { pb };
        // Entries above `order` are still zero; `previous` holds E_{t−1}
        // from before this step.
        let mut previous = 0.0;
        for t in 0..=(order + 1) {
            let current = e[t];
            let next = if t < order { e[t + 1] } else { 0.0 };
            e[t] = half_inv_p * previous + shift * current + (t + 1) as f64 * next;
            previous = current;
        }
    }
    e
}

/// One pair of primitives of two contracted functions, expanded in Hermite
/// Gaussians.
#[derive(Debug, Clone)]
pub(super) struct HermitePair {
    /// Total exponent `p`.
    pub(super) p: f64,
    /// Centre `P` of the product.
    pub(super) center: Vec3,
    /// Product of the two contraction coefficients.
    pub(super) coefficient: f64,
    /// Expansion coefficients along x, y and z.
    pub(super) e: [Vec<f64>; 3],
}

/// Expands every primitive pair of `a` and `b` in Hermite Gaussians.
pub(super) fn hermite_pairs(a: &ContractedGaussian, b: &ContractedGaussian) -> Vec<HermitePair> {
    let la = a.angular_momentum().map(|l| l as usize);
    let lb = b.angular_momentum().map(|l| l as usize);

    let mut pairs = Vec::with_capacity(a.primitives().len() * b.primitives().len());
    for primitive_a in a.primitives() {
        for primitive_b in b.primitives() {
            let product = GaussianProduct::new(
                primitive_a.alpha(),
                a.center(),
                primitive_b.alpha(),
                b.center(),
            );
            let e = std::array::from_fn(|axis| {
                let k_ab = (-product.mu * product.ab[axis] * product.ab[axis]).exp();
                expansion_coefficients(
                    la[axis],
                    lb[axis],
                    product.p,
                    k_ab,
                    product.pa[axis],
                    product.pb[axis],
                )
            });
            pairs.push(HermitePair {
                p: product.p,
                center: product.center,
                coefficient: primitive_a.coefficient() * primitive_b.coefficient(),
                e,
            });
        }
    }
    pairs
}

/// Hermite Coulomb integrals `R_{tuv}`.
///
/// `R_{tuv} = (∂/∂P_x)^t (∂/∂P_y)^u (∂/∂P_z)^v F_0(α |PC|²)`, the Coulomb
/// interaction between a Hermite Gaussian of exponent `α` centred on `P` and
/// a point (or a second Hermite Gaussian) at `C`, up to a constant factor.
#[derive(Debug, Clone)]
pub(super) struct CoulombIntegrals {
    /// `R_{tuv}^{(n)}`, flattened as `((t · u_len + u) · v_len + v) · n_len + n`.
    values: Vec<f64>,
    u_len: usize,
    v_len: usize,
    n_len: usize,
}

impl CoulombIntegrals {
    /// Builds `R_{tuv}` for `t ≤ max[0]`, `u ≤ max[1]`, `v ≤ max[2]`.
    ///
    /// The auxiliary integrals `R_{tuv}^{(n)}` start from
    /// `R_{000}^{(n)} = (−2α)^n F_n(α |PC|²)` and each index is raised with
    ///
    /// ```text
    /// R_{t+1,u,v}^{(n)} = t R_{t−1,u,v}^{(n+1)} + (P − C)_x R_{t,u,v}^{(n+1)},
    /// ```
    ///
    /// and likewise for `u` and `v`. Only `n = 0` is handed to the caller.
    pub(super) fn new(max: [usize; 3], alpha: f64, pc: Vec3) -> Self {
        let [t_max, u_max, v_max] = max;
        let n_max = t_max + u_max + v_max;
        let (u_len, v_len, n_len) = (u_max + 1, v_max + 1, n_max + 1);
        let index =
            |t: usize, u: usize, v: usize, n: usize| ((t * u_len + u) * v_len + v) * n_len + n;
        let mut r = vec![0.0; (t_max + 1) * u_len * v_len * n_len];

        let distance_squared = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
        let mut power = 1.0;
        for (n, f) in boys(n_max, alpha * distance_squared)
            .into_iter()
            .enumerate()
        {
            r[index(0, 0, 0, n)] = power * f;
            power *= -2.0 * alpha;
        }

        // An entry `R_{tuv}^{(n)}` is needed, and filled, for `n ≤ n_max − t − u − v`.
        for t in 0..t_max {
            for n in 0..(n_max - t) {
                let lower = if t > 0 {
                    t as f64 * r[index(t - 1, 0, 0, n + 1)]
                } else {
                    0.0
                };
                r[index(t + 1, 0, 0, n)] = lower + pc[0] * r[index(t, 0, 0, n + 1)];
            }
        }
        for t in 0..=t_max {
            for u in 0..u_max {
                for n in 0..(n_max - t - u) {
                    let lower = if u > 0 {
                        u as f64 * r[index(t, u - 1, 0, n + 1)]
                    } else {
                        0.0
                    };
                    r[index(t, u + 1, 0, n)] = lower + pc[1] * r[index(t, u, 0, n + 1)];
                }
            }
        }
        for t in 0..=t_max {
            for u in 0..=u_max {
                for v in 0..v_max {
                    for n in 0..(n_max - t - u - v) {
                        let lower = if v > 0 {
                            v as f64 * r[index(t, u, v - 1, n + 1)]
                        } else {
                            0.0
                        };
                        r[index(t, u, v + 1, n)] = lower + pc[2] * r[index(t, u, v, n + 1)];
                    }
                }
            }
        }

        Self {
            values: r,
            u_len,
            v_len,
            n_len,
        }
    }

    /// `R_{tuv}`.
    pub(super) fn get(&self, t: usize, u: usize, v: usize) -> f64 {
        debug_assert!(u < self.u_len && v < self.v_len);
        self.values[((t * self.u_len + u) * self.v_len + v) * self.n_len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::reference::primitive;

    /// Physicists' Hermite polynomial `H_t(y)`.
    fn hermite_polynomial(t: usize, y: f64) -> f64 {
        let (mut lower, mut value) = (0.0, 1.0);
        for k in 0..t {
            let next = 2.0 * y * value - 2.0 * k as f64 * lower;
            lower = value;
            value = next;
        }
        value
    }

    /// `Λ_t(x) = (∂/∂P)^t exp(−p (x − P)²) = p^(t/2) H_t(√p (x − P)) exp(−p (x − P)²)`.
    fn hermite_gaussian(t: usize, p: f64, center: f64, x: f64) -> f64 {
        let y = p.sqrt() * (x - center);
        p.sqrt().powi(i32::try_from(t).expect("small")) * hermite_polynomial(t, y) * (-y * y).exp()
    }

    #[test]
    fn two_s_functions_give_the_product_theorem_factor() {
        assert_eq!(
            expansion_coefficients(0, 0, 2.3, 0.37, 0.4, -0.9),
            vec![0.37]
        );
    }

    #[test]
    fn low_orders_match_their_closed_forms() {
        let (p, k, pa, pb) = (1.7, 0.6, 0.35, -0.8);
        let q = 1.0 / (2.0 * p);
        let close = |computed: Vec<f64>, expected: &[f64]| {
            assert_eq!(computed.len(), expected.len());
            for (c, e) in computed.iter().zip(expected) {
                approx::assert_relative_eq!(*c, *e, max_relative = 1e-14);
            }
        };
        close(expansion_coefficients(1, 0, p, k, pa, pb), &[pa * k, q * k]);
        close(expansion_coefficients(0, 1, p, k, pa, pb), &[pb * k, q * k]);
        close(
            expansion_coefficients(1, 1, p, k, pa, pb),
            &[(pa * pb + q) * k, (pa + pb) * q * k, q * q * k],
        );
        close(
            expansion_coefficients(2, 0, p, k, pa, pb),
            &[(pa * pa + q) * k, 2.0 * pa * q * k, q * q * k],
        );
    }

    /// The defining property, point by point: the expansion reproduces the
    /// product of the two Cartesian Gaussians.
    #[test]
    fn the_expansion_reproduces_the_product_of_two_gaussians() {
        let (alpha, a, beta, b) = (0.9, 0.3, 1.6, -0.7);
        let product = GaussianProduct::new(alpha, [a, 0.0, 0.0], beta, [b, 0.0, 0.0]);
        let k_ab = (-product.mu * (a - b) * (a - b)).exp();

        for i in 0..=4_usize {
            for j in 0..=4_usize {
                let e = expansion_coefficients(i, j, product.p, k_ab, product.pa[0], product.pb[0]);
                assert_eq!(e.len(), i + j + 1);
                for x in [-2.1, -0.8, -0.1, 0.25, 0.9, 1.7] {
                    let direct = (x - a).powi(i as i32)
                        * (-alpha * (x - a) * (x - a)).exp()
                        * (x - b).powi(j as i32)
                        * (-beta * (x - b) * (x - b)).exp();
                    let expanded: f64 = e
                        .iter()
                        .enumerate()
                        .map(|(t, e_t)| e_t * hermite_gaussian(t, product.p, product.center[0], x))
                        .sum();
                    // Absolute, because the terms of the expansion cancel where
                    // the product is small.
                    approx::assert_abs_diff_eq!(direct, expanded, epsilon = 1e-13);
                }
            }
        }
    }

    #[test]
    fn hermite_pairs_cover_every_primitive_pair() {
        let a = ContractedGaussian::new_unchecked(
            vec![
                crate::basis::GaussianPrimitive::new_unchecked(1.1, 0.4),
                crate::basis::GaussianPrimitive::new_unchecked(0.3, 0.7),
            ],
            [0.0, 0.1, 0.2],
            [1, 0, 2],
        );
        let b = primitive(0.8, [0.5, -0.4, 0.0], [0, 1, 0]);
        let pairs = hermite_pairs(&a, &b);
        assert_eq!(pairs.len(), 2);
        approx::assert_relative_eq!(pairs[0].p, 1.9);
        approx::assert_relative_eq!(pairs[1].p, 1.1);
        assert_eq!(pairs[0].coefficient, 0.4);
        assert_eq!(pairs[1].coefficient, 0.7);
        for pair in &pairs {
            assert_eq!(pair.e[0].len(), 2);
            assert_eq!(pair.e[1].len(), 2);
            assert_eq!(pair.e[2].len(), 3);
        }
    }

    #[test]
    fn coulomb_integrals_start_from_the_boys_function() {
        let (alpha, pc) = (1.3, [0.4, -0.7, 0.2]);
        let t = alpha * (0.4 * 0.4 + 0.7 * 0.7 + 0.2 * 0.2);
        let f = boys(3, t);
        let r = CoulombIntegrals::new([1, 1, 1], alpha, pc);
        let m = -2.0 * alpha;

        approx::assert_relative_eq!(r.get(0, 0, 0), f[0], max_relative = 1e-15);
        // First derivatives: ∂/∂P_x F_0(α|PC|²) = −2α (P − C)_x F_1.
        approx::assert_relative_eq!(r.get(1, 0, 0), pc[0] * m * f[1], max_relative = 1e-14);
        approx::assert_relative_eq!(r.get(0, 1, 0), pc[1] * m * f[1], max_relative = 1e-14);
        approx::assert_relative_eq!(r.get(0, 0, 1), pc[2] * m * f[1], max_relative = 1e-14);
        // Mixed derivatives.
        approx::assert_relative_eq!(
            r.get(1, 1, 0),
            pc[0] * pc[1] * m * m * f[2],
            max_relative = 1e-14
        );
        approx::assert_relative_eq!(
            r.get(1, 1, 1),
            pc[0] * pc[1] * pc[2] * m * m * m * f[3],
            max_relative = 1e-14
        );
    }

    #[test]
    fn second_derivatives_match_their_closed_form() {
        let (alpha, pc) = (0.9, [0.6, 0.1, -0.5]);
        let t = alpha * (0.6 * 0.6 + 0.1 * 0.1 + 0.5 * 0.5);
        let f = boys(2, t);
        let m = -2.0 * alpha;
        for axis in 0..3 {
            let mut max = [0, 0, 0];
            max[axis] = 2;
            let r = CoulombIntegrals::new(max, alpha, pc);
            // ∂²/∂P_x² F_0 = −2α F_1 + (2α)² (P − C)_x² F_2.
            let expected = m * f[1] + pc[axis] * pc[axis] * m * m * f[2];
            approx::assert_relative_eq!(
                r.get(max[0], max[1], max[2]),
                expected,
                max_relative = 1e-14
            );
        }
    }

    /// The integrals are derivatives of `F_0(α|PC|²)`: compare with central
    /// differences of the lower order, for every index up to `[2, 2, 2]`.
    #[test]
    fn raising_an_index_is_a_derivative_with_respect_to_the_centre() {
        let alpha = 1.1;
        let pc = [0.45, -0.3, 0.7];
        let h = 1.0e-4;
        let max = [3, 3, 3];
        let here = CoulombIntegrals::new(max, alpha, pc);
        for axis in 0..3 {
            let mut forward = pc;
            let mut backward = pc;
            forward[axis] += h;
            backward[axis] -= h;
            let plus = CoulombIntegrals::new(max, alpha, forward);
            let minus = CoulombIntegrals::new(max, alpha, backward);
            for t in 0..=2 {
                for u in 0..=2 {
                    for v in 0..=2 {
                        let mut raised = [t, u, v];
                        raised[axis] += 1;
                        let difference = (plus.get(t, u, v) - minus.get(t, u, v)) / (2.0 * h);
                        approx::assert_abs_diff_eq!(
                            here.get(raised[0], raised[1], raised[2]),
                            difference,
                            epsilon = 2e-6
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exchanging_two_axes_exchanges_the_indices() {
        let alpha = 0.8;
        let r = CoulombIntegrals::new([2, 1, 3], alpha, [0.3, -0.2, 0.9]);
        let swapped = CoulombIntegrals::new([1, 2, 3], alpha, [-0.2, 0.3, 0.9]);
        for t in 0..=2 {
            for u in 0..=1 {
                for v in 0..=3 {
                    approx::assert_relative_eq!(
                        r.get(t, u, v),
                        swapped.get(u, t, v),
                        max_relative = 1e-12
                    );
                }
            }
        }
    }
}
