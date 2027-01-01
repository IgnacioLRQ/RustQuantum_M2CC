//! Brute-force reference integrals, compiled only for the tests.
//!
//! Nothing here shares code with the routines under test: there is no
//! recurrence, no Hermite expansion and no Boys function. Every integral is
//! the numerical quadrature of its definition, with the basis functions
//! evaluated point by point.
//!
//! * Integrals over the whole real line use the trapezoid rule on a uniform
//!   grid. For a polynomial times a Gaussian its error decreases like
//!   `exp(−π²/h²)` with the step `h` measured in units of the Gaussian width,
//!   so a few dozen points reach rounding error.
//! * The Coulomb operator is replaced by its Gaussian transform,
//!   `1/r = (2/√π) ∫₀^∞ exp(−u² r²) du`, which makes the integrand a product
//!   of one factor per Cartesian direction. The integral over `u` is mapped
//!   to `t ∈ (0, 1)` with `u = √s · t / √(1 − t²)` and done with a
//!   Gauss–Legendre rule.
//!
//! The Gaussian product theorem is used for one purpose only: to place each
//! grid where the integrand is.

use std::f64::consts::PI;

use crate::basis::{ContractedGaussian, GaussianPrimitive};
use crate::types::{AngMom, Vec3};

/// Step of the trapezoid rule in units of the width `1/√γ` of the integrand.
const STEP: f64 = 0.375;

/// Number of steps on each side of the centre (8.25 widths).
const HALF_POINTS: i32 = 22;

/// Number of Gauss–Legendre nodes for the Gaussian-transform variable.
const TRANSFORM_NODES: usize = 64;

// ------------------------------------------------------------------ test functions

/// A single primitive `(x−A_x)^l (y−A_y)^m (z−A_z)^n exp(−α|r−A|²)` with unit
/// coefficient, that is, not normalised.
pub(super) fn primitive(alpha: f64, center: Vec3, l: AngMom) -> ContractedGaussian {
    contracted(&[(alpha, 1.0)], center, l)
}

/// A contracted function from `(exponent, coefficient)` pairs.
pub(super) fn contracted(primitives: &[(f64, f64)], center: Vec3, l: AngMom) -> ContractedGaussian {
    let primitives = primitives
        .iter()
        .map(|&(alpha, coefficient)| GaussianPrimitive::new_unchecked(alpha, coefficient))
        .collect();
    ContractedGaussian::new_unchecked(primitives, center, l)
}

/// Seven primitives on seven centres, from s to f, with unrelated exponents.
///
/// Index: 0 s, 1 p_x, 2 d_yz, 3 d_xx, 4 p_z, 5 f_xyz, 6 f_yyy.
pub(super) fn sample_functions() -> Vec<ContractedGaussian> {
    vec![
        primitive(0.9, [0.1, -0.3, 0.4], [0, 0, 0]),
        primitive(1.3, [-0.5, 0.2, 0.7], [1, 0, 0]),
        primitive(0.7, [0.6, 0.8, -0.2], [0, 1, 1]),
        primitive(1.6, [-0.3, -0.6, -0.1], [2, 0, 0]),
        primitive(0.5, [0.9, -0.4, 0.3], [0, 0, 1]),
        primitive(1.1, [0.2, 0.5, -0.8], [1, 1, 1]),
        primitive(2.1, [-0.7, 0.1, 0.2], [0, 3, 0]),
    ]
}

/// `F_0(t) = ½ √(π/t) erf(√t)`, with the error function of `libm` rather
/// than the crate's own.
pub(super) fn f0(t: f64) -> f64 {
    if t < 1e-12 {
        1.0 - t / 3.0
    } else {
        0.5 * (PI / t).sqrt() * libm::erf(t.sqrt())
    }
}

// ------------------------------------------------------------------ quadrature rules

/// Nodes and weights of the `n`-point Gauss–Legendre rule on `[0, 1]`.
pub(super) fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    /// `P_n(x)` and its derivative, from the three-term recurrence.
    fn legendre(n: usize, x: f64) -> (f64, f64) {
        let (mut lower, mut value) = (1.0, x);
        for k in 1..n {
            let k = k as f64;
            let next = ((2.0 * k + 1.0) * x * value - k * lower) / (k + 1.0);
            lower = value;
            value = next;
        }
        (value, n as f64 * (x * value - lower) / (x * x - 1.0))
    }

    (0..n)
        .map(|i| {
            // Newton's method from the usual cosine estimate of the i-th root.
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            for _ in 0..8 {
                let (value, derivative) = legendre(n, x);
                x -= value / derivative;
            }
            let (_, derivative) = legendre(n, x);
            let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
            // From [−1, 1] to [0, 1].
            (0.5 * (x + 1.0), 0.5 * weight)
        })
        .collect()
}

/// `∫ f(x) dx` over the real line, for an integrand that is a polynomial
/// times a Gaussian of exponent `gamma` centred on `x0`.
fn integrate_line(gamma: f64, x0: f64, f: impl Fn(f64) -> f64) -> f64 {
    let h = STEP / gamma.sqrt();
    let sum: f64 = (-HALF_POINTS..=HALF_POINTS)
        .map(|k| f(x0 + f64::from(k) * h))
        .sum();
    sum * h
}

/// `u²` and `du/dt` for the substitution `u = √scale · t / √(1 − t²)`.
fn gaussian_transform(scale: f64, t: f64) -> (f64, f64) {
    let one_minus_t2 = (1.0 - t) * (1.0 + t);
    (
        scale * t * t / one_minus_t2,
        scale.sqrt() / one_minus_t2.powf(1.5),
    )
}

// ------------------------------------------------------------------ basis functions

/// One Cartesian factor of a primitive: `(x − a)^l exp(−α (x − a)²)`.
#[derive(Clone, Copy)]
struct Factor {
    alpha: f64,
    center: f64,
    l: i32,
}

impl Factor {
    fn new(function: &ContractedGaussian, alpha: f64, axis: usize) -> Self {
        Self {
            alpha,
            center: function.center()[axis],
            l: i32::try_from(function.angular_momentum()[axis]).expect("small"),
        }
    }

    /// `(x − a)^l`.
    fn polynomial(self, x: f64) -> f64 {
        (x - self.center).powi(self.l)
    }

    /// `α (x − a)²`.
    fn exponent(self, x: f64) -> f64 {
        self.alpha * (x - self.center).powi(2)
    }

    fn value(self, x: f64) -> f64 {
        self.polynomial(x) * (-self.exponent(x)).exp()
    }

    /// `d/dx` of [`Self::value`].
    fn derivative(self, x: f64) -> f64 {
        let d = x - self.center;
        let lowered = if self.l > 0 {
            f64::from(self.l) * d.powi(self.l - 1)
        } else {
            0.0
        };
        (lowered - 2.0 * self.alpha * d.powi(self.l + 1)) * (-self.exponent(x)).exp()
    }
}

/// `Σ c_a c_b · f(α, β)` over the primitives of two contracted functions.
fn contract(a: &ContractedGaussian, b: &ContractedGaussian, f: impl Fn(f64, f64) -> f64) -> f64 {
    let mut total = 0.0;
    for pa in a.primitives() {
        for pb in b.primitives() {
            total += pa.coefficient() * pb.coefficient() * f(pa.alpha(), pb.alpha());
        }
    }
    total
}

// ------------------------------------------------------------------ integrals

/// `∫ a(r) b(r) d³r`.
pub(super) fn overlap(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
    contract(a, b, |alpha, beta| {
        (0..3)
            .map(|axis| {
                let (fa, fb) = (Factor::new(a, alpha, axis), Factor::new(b, beta, axis));
                let x0 = (alpha * fa.center + beta * fb.center) / (alpha + beta);
                integrate_line(alpha + beta, x0, |x| fa.value(x) * fb.value(x))
            })
            .product()
    })
}

/// `½ ∫ ∇a(r) · ∇b(r) d³r`, which equals `⟨a|−½∇²|b⟩` after an integration
/// by parts.
pub(super) fn kinetic(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
    contract(a, b, |alpha, beta| {
        let mut s = [0.0; 3];
        let mut g = [0.0; 3];
        for axis in 0..3 {
            let (fa, fb) = (Factor::new(a, alpha, axis), Factor::new(b, beta, axis));
            let x0 = (alpha * fa.center + beta * fb.center) / (alpha + beta);
            s[axis] = integrate_line(alpha + beta, x0, |x| fa.value(x) * fb.value(x));
            g[axis] = integrate_line(alpha + beta, x0, |x| fa.derivative(x) * fb.derivative(x));
        }
        0.5 * (g[0] * s[1] * s[2] + s[0] * g[1] * s[2] + s[0] * s[1] * g[2])
    })
}

/// `∫ a(r) b(r) · (−charge / |r − nucleus|) d³r`.
pub(super) fn nuclear_attraction(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    nucleus: &Vec3,
    charge: f64,
) -> f64 {
    let nodes = gauss_legendre(TRANSFORM_NODES);
    contract(a, b, |alpha, beta| {
        let p = alpha + beta;
        let integral: f64 = nodes
            .iter()
            .map(|&(t, weight)| {
                let (u2, jacobian) = gaussian_transform(p, t);
                let factors: f64 = (0..3)
                    .map(|axis| {
                        let (fa, fb) = (Factor::new(a, alpha, axis), Factor::new(b, beta, axis));
                        let c = nucleus[axis];
                        let gamma = p + u2;
                        let x0 = (alpha * fa.center + beta * fb.center + u2 * c) / gamma;
                        integrate_line(gamma, x0, |x| {
                            fa.polynomial(x)
                                * fb.polynomial(x)
                                * (-(fa.exponent(x) + fb.exponent(x) + u2 * (x - c).powi(2))).exp()
                        })
                    })
                    .product();
                weight * jacobian * factors
            })
            .sum();
        -charge * 2.0 / PI.sqrt() * integral
    })
}

/// `∫∫ a(r₁) b(r₁) c(r₂) d(r₂) / |r₁ − r₂| d³r₁ d³r₂`.
///
/// For each value of the transform variable the integrand factorises into
/// three two-dimensional integrals over `(x₁, x₂)`, `(y₁, y₂)` and
/// `(z₁, z₂)`. Their exponent is a quadratic form `(x − x₀)ᵀ M (x − x₀)`
/// plus a constant; the grid is uniform in the coordinates `y = Lᵀ(x − x₀)`
/// with `M = L Lᵀ`, in which the Gaussian is round and of unit width however
/// strongly the two electrons are coupled.
pub(super) fn electron_repulsion(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    c: &ContractedGaussian,
    d: &ContractedGaussian,
) -> f64 {
    let nodes = gauss_legendre(TRANSFORM_NODES);
    contract(a, b, |alpha, beta| {
        contract(c, d, |gamma, delta| {
            let (p, q) = (alpha + beta, gamma + delta);
            let integral: f64 = nodes
                .iter()
                .map(|&(t, weight)| {
                    let (u2, jacobian) = gaussian_transform(p * q / (p + q), t);
                    let factors: f64 = (0..3)
                        .map(|axis| {
                            let fa = Factor::new(a, alpha, axis);
                            let fb = Factor::new(b, beta, axis);
                            let fc = Factor::new(c, gamma, axis);
                            let fd = Factor::new(d, delta, axis);

                            // M = [[p + u², −u²], [−u², q + u²]] and the
                            // minimum x₀ of the exponent, M x₀ = (pP, qQ).
                            let p_times_center = alpha * fa.center + beta * fb.center;
                            let q_times_center = gamma * fc.center + delta * fd.center;
                            let determinant = p * q + u2 * (p + q);
                            let x1_0 =
                                ((q + u2) * p_times_center + u2 * q_times_center) / determinant;
                            let x2_0 =
                                (u2 * p_times_center + (p + u2) * q_times_center) / determinant;

                            // Cholesky factor of M.
                            let l11 = (p + u2).sqrt();
                            let l21 = -u2 / l11;
                            let l22 = (q + u2 * p / (p + u2)).sqrt();

                            let mut sum = 0.0;
                            for k2 in -HALF_POINTS..=HALF_POINTS {
                                let shift2 = f64::from(k2) * STEP / l22;
                                let x2 = x2_0 + shift2;
                                for k1 in -HALF_POINTS..=HALF_POINTS {
                                    let x1 = x1_0 + (f64::from(k1) * STEP - l21 * shift2) / l11;
                                    let exponent = fa.exponent(x1)
                                        + fb.exponent(x1)
                                        + fc.exponent(x2)
                                        + fd.exponent(x2)
                                        + u2 * (x1 - x2).powi(2);
                                    sum += fa.polynomial(x1)
                                        * fb.polynomial(x1)
                                        * fc.polynomial(x2)
                                        * fd.polynomial(x2)
                                        * (-exponent).exp();
                                }
                            }
                            sum * STEP * STEP / (l11 * l22)
                        })
                        .product();
                    weight * jacobian * factors
                })
                .sum();
            2.0 / PI.sqrt() * integral
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Gauss rule with `n` nodes integrates every polynomial of degree
    /// below `2n` exactly, and that property determines it.
    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        for n in [1_usize, 2, 5, 16, 64, 128] {
            let rule = gauss_legendre(n);
            assert_eq!(rule.len(), n);
            assert!(rule.iter().all(|&(x, w)| x > 0.0 && x < 1.0 && w > 0.0));
            for degree in 0..(2 * n) {
                let power = i32::try_from(degree).expect("small");
                let integral: f64 = rule.iter().map(|&(x, w)| w * x.powi(power)).sum();
                approx::assert_relative_eq!(
                    integral,
                    1.0 / (degree as f64 + 1.0),
                    max_relative = 1e-12
                );
            }
        }
    }

    /// Moments of a Gaussian: `∫ x^(2k) exp(−γ x²) dx = √(π/γ) (2k−1)!! / (2γ)^k`.
    #[test]
    fn the_trapezoid_rule_reproduces_gaussian_moments() {
        for gamma in [0.05, 1.0, 37.0] {
            let mut expected = (PI / gamma).sqrt();
            for k in 0..=8 {
                let moment = integrate_line(gamma, 0.3, |x| {
                    (x - 0.3).powi(2 * k) * (-gamma * (x - 0.3).powi(2)).exp()
                });
                approx::assert_relative_eq!(moment, expected, max_relative = 1e-14);
                let odd = integrate_line(gamma, 0.3, |x| {
                    (x - 0.3).powi(2 * k + 1) * (-gamma * (x - 0.3).powi(2)).exp()
                });
                approx::assert_abs_diff_eq!(odd, 0.0, epsilon = 1e-14 * expected);
                expected *= f64::from(2 * k + 1) / (2.0 * gamma);
            }
        }
    }

    /// The Coulomb quadrature against closed forms that involve neither the
    /// Boys function nor the error function: all centres coincide.
    #[test]
    fn coulomb_quadrature_reproduces_the_one_centre_closed_forms() {
        let center = [0.3, -0.2, 0.5];
        let [a, b, c, d] = [0.7, 1.9, 0.4, 2.6].map(|alpha| primitive(alpha, center, [0, 0, 0]));
        let (p, q) = (0.7 + 1.9, 0.4 + 2.6);

        approx::assert_relative_eq!(
            nuclear_attraction(&a, &b, &center, 1.0),
            -2.0 * PI / p,
            max_relative = 1e-13
        );
        approx::assert_relative_eq!(
            electron_repulsion(&a, &b, &c, &d),
            2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()),
            max_relative = 1e-13
        );
    }

    /// The same with separated centres, where the closed forms need `F_0`.
    #[test]
    fn coulomb_quadrature_reproduces_the_s_type_closed_forms() {
        let (alpha, a) = (0.8, [0.0, 0.3, -0.2]);
        let (beta, b) = (1.9, [0.7, -0.4, 0.5]);
        let p = alpha + beta;
        let center: Vec3 = std::array::from_fn(|i| (alpha * a[i] + beta * b[i]) / p);
        let k = (-alpha * beta / p * crate::types::dist_squared(&a, &b)).exp();
        let (ga, gb) = (
            primitive(alpha, a, [0, 0, 0]),
            primitive(beta, b, [0, 0, 0]),
        );

        for nucleus in [[0.2, 0.1, 0.0], [2.5, -1.0, 3.0], [-6.0, 4.0, 5.0]] {
            let t = p * crate::types::dist_squared(&center, &nucleus);
            approx::assert_relative_eq!(
                nuclear_attraction(&ga, &gb, &nucleus, 1.0),
                -(2.0 * PI / p) * k * f0(t),
                max_relative = 1e-13
            );
        }

        // (aa|bb) with the two distributions 1.3, 4 and 9 bohr apart.
        for distance in [1.3, 4.0, 9.0] {
            let far = primitive(beta, [a[0] + distance, a[1], a[2]], [0, 0, 0]);
            let (p, q) = (2.0 * alpha, 2.0 * beta);
            let t = p * q / (p + q) * distance * distance;
            approx::assert_relative_eq!(
                electron_repulsion(&ga, &ga, &far, &far),
                2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()) * f0(t),
                max_relative = 1e-13
            );
        }
    }
}
