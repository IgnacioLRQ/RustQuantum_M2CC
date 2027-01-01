//! Gaussian product theorem for a pair of primitives.

use crate::types::{Vec3, dot};

/// The product of two primitive Gaussians, `exp(−α|r−A|²) · exp(−β|r−B|²)`.
///
/// The product is again a Gaussian, `exp(−μ|A−B|²) · exp(−p|r−P|²)`, and
/// every integral in this module starts from the quantities stored here.
#[derive(Debug, Clone, Copy)]
pub(super) struct GaussianProduct {
    /// Total exponent `p = α + β`.
    pub(super) p: f64,
    /// Reduced exponent `μ = αβ / p`.
    pub(super) mu: f64,
    /// Centre `P = (αA + βB) / p`.
    pub(super) center: Vec3,
    /// `A − B`.
    pub(super) ab: Vec3,
    /// `P − A`.
    pub(super) pa: Vec3,
    /// `P − B`.
    pub(super) pb: Vec3,
}

impl GaussianProduct {
    /// Combines `exp(−α|r−A|²)` and `exp(−β|r−B|²)`.
    ///
    /// `P − A` and `P − B` are taken from `A − B` (`P − A = −(β/p)(A − B)`,
    /// `P − B = (α/p)(A − B)`) instead of subtracting `A` or `B` from `P`:
    /// the results then depend only on the separation of the two centres,
    /// not on how far the molecule sits from the origin.
    pub(super) fn new(alpha: f64, a: Vec3, beta: f64, b: Vec3) -> Self {
        let p = alpha + beta;
        let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        Self {
            p,
            mu: alpha * beta / p,
            center: std::array::from_fn(|axis| (alpha * a[axis] + beta * b[axis]) / p),
            ab,
            pa: ab.map(|x| -(beta / p) * x),
            pb: ab.map(|x| (alpha / p) * x),
        }
    }

    /// The constant factor `exp(−μ|A−B|²)` of the product.
    pub(super) fn prefactor(&self) -> f64 {
        (-self.mu * dot(&self.ab, &self.ab)).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALPHA: f64 = 1.7;
    const BETA: f64 = 0.4;
    const A: Vec3 = [0.3, -1.1, 0.8];
    const B: Vec3 = [-0.9, 0.5, 2.0];

    #[test]
    fn exponents_and_centre_follow_the_product_theorem() {
        let product = GaussianProduct::new(ALPHA, A, BETA, B);
        assert_eq!(product.p, ALPHA + BETA);
        approx::assert_relative_eq!(product.mu, ALPHA * BETA / (ALPHA + BETA), epsilon = 1e-16);
        for axis in 0..3 {
            let expected = (ALPHA * A[axis] + BETA * B[axis]) / (ALPHA + BETA);
            approx::assert_relative_eq!(product.center[axis], expected, epsilon = 1e-15);
            approx::assert_relative_eq!(
                product.pa[axis],
                product.center[axis] - A[axis],
                epsilon = 1e-15
            );
            approx::assert_relative_eq!(
                product.pb[axis],
                product.center[axis] - B[axis],
                epsilon = 1e-15
            );
            assert_eq!(product.ab[axis], A[axis] - B[axis]);
        }
    }

    /// The defining identity, checked point by point.
    #[test]
    fn the_product_of_two_gaussians_is_the_stored_gaussian() {
        let product = GaussianProduct::new(ALPHA, A, BETA, B);
        let points: [Vec3; 4] = [
            [0.0, 0.0, 0.0],
            [0.2, -0.7, 1.1],
            [-1.5, 0.9, 0.1],
            [1.0, 1.0, 1.0],
        ];
        for r in points {
            let square = |c: &Vec3| (0..3).map(|i| (r[i] - c[i]).powi(2)).sum::<f64>();
            let direct = (-ALPHA * square(&A)).exp() * (-BETA * square(&B)).exp();
            let combined = product.prefactor() * (-product.p * square(&product.center)).exp();
            approx::assert_relative_eq!(direct, combined, max_relative = 1e-14);
        }
    }

    /// `α(P − A) + β(P − B) = 0` exactly. Far from the origin this survives
    /// to rounding error only because the displacements are taken from
    /// `A − B`: subtracting the centres from `P`, which is rounded to about
    /// 1e-10 at this distance, would leave a residual of that size.
    #[test]
    fn displacements_stay_accurate_far_from_the_origin() {
        let shift = [1.0e6, -2.0e6, 3.0e6];
        let moved = |c: Vec3| [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]];
        let product = GaussianProduct::new(ALPHA, moved(A), BETA, moved(B));
        for axis in 0..3 {
            let residual = ALPHA * product.pa[axis] + BETA * product.pb[axis];
            approx::assert_abs_diff_eq!(residual, 0.0, epsilon = 1e-14);
        }
    }

    #[test]
    fn coincident_centres_give_a_unit_prefactor() {
        let product = GaussianProduct::new(ALPHA, A, BETA, A);
        assert_eq!(product.prefactor(), 1.0);
        assert_eq!(product.pa, [0.0; 3]);
        assert_eq!(product.pb, [0.0; 3]);
    }
}
