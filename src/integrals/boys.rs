//! Boys function `F_n(t)`.
//!
//! Every Coulomb integral over Gaussians, nuclear attraction or electron
//! repulsion, ends in the function
//!
//! ```text
//! F_n(t) = ∫₀¹ u^(2n) exp(−t u²) du,      n = 0, 1, 2, …,   t ≥ 0.        (1)
//! ```
//!
//! An error here spreads silently to all of them, so the evaluation below
//! avoids every subtraction of nearly equal numbers and is tested against
//! two independent references.
//!
//! # Method
//!
//! Two exact relations are used:
//!
//! * the series with positive terms
//!
//!   ```text
//!   F_n(t) = exp(−t) · Σ_{k≥0} (2t)^k / [(2n+1)(2n+3)···(2n+2k+1)],        (2)
//!   ```
//!
//! * the recurrence obtained by integrating (1) by parts,
//!
//!   ```text
//!   (2n+1) F_n(t) = 2t F_{n+1}(t) + exp(−t).                                (3)
//!   ```
//!
//! For `t ≤ n_max + 5` the highest order comes from (2) and the lower ones
//! from (3) run downwards, where it only adds positive numbers. For larger
//! `t` the lowest order is `F_0(t) = ½ √(π/t) erf(√t)` and (3) is run
//! upwards. Upwards it subtracts `exp(−t)` from `(2n+1) F_n(t)`, which is
//! harmless only while the first is small against the second, that is,
//! while `t` is larger than `n`; hence the switch.
//!
//! The alternating Maclaurin series `Σ (−t)^k / (k! (2n+2k+1))` is not used
//! at all: its terms grow to about `exp(t)` before they cancel.
//!
//! # Accuracy
//!
//! Against a double-double evaluation of (2), the largest relative error
//! found for the orders up to 32 and `0 ≤ t ≤ 200` is about 7 ε (1.6e-15);
//! the tests assert 16 ε.
//!
//! # References
//!
//! - S. F. Boys, *Proc. R. Soc. London A* **200**, 542 (1950).
//! - T. Helgaker, P. Jørgensen and J. Olsen, *Molecular Electronic-Structure
//!   Theory* (Wiley, 2000), section 9.8.

use std::f64::consts::PI;

use crate::math::erf;

/// The upward recurrence is used when `t` exceeds the highest order by more
/// than this.
///
/// Both branches are accurate over a wide band around the switch (the tests
/// compare them from `t = n_max + 1.5` up to `t = 100`), so the value is not
/// critical; 5 keeps the series short.
const UPWARD_MARGIN: f64 = 5.0;

/// Bound on the neglected tail of the series (2), relative to its sum.
const SERIES_TAIL: f64 = 1e-17;

/// Returns `[F_0(t), F_1(t), …, F_{n_max}(t)]`.
///
/// `t` must not be negative. A negative or NaN argument gives NaN in every
/// entry, so that a mistake upstream cannot pass for a number.
pub(super) fn boys(n_max: usize, t: f64) -> Vec<f64> {
    let mut values = vec![f64::NAN; n_max + 1];
    if t.is_nan() || t < 0.0 {
        return values;
    }
    if t > n_max as f64 + UPWARD_MARGIN {
        upward(t, &mut values);
    } else {
        downward(t, &mut values);
    }
    values
}

/// `F_0` from the error function, higher orders from (3) run upwards.
fn upward(t: f64, values: &mut [f64]) {
    let exp_neg_t = (-t).exp();
    values[0] = 0.5 * (PI / t).sqrt() * erf(t.sqrt());
    for m in 1..values.len() {
        values[m] = (odd(m - 1) * values[m - 1] - exp_neg_t) / (2.0 * t);
    }
}

/// Highest order from the series (2), lower orders from (3) run downwards.
fn downward(t: f64, values: &mut [f64]) {
    let exp_neg_t = (-t).exp();
    let top = values.len() - 1;
    values[top] = exp_neg_t * series_sum(top, t);
    for m in (0..top).rev() {
        values[m] = (2.0 * t * values[m + 1] + exp_neg_t) / odd(m);
    }
}

/// The sum in (2), without the factor `exp(−t)`.
fn series_sum(n: usize, t: f64) -> f64 {
    let two_t = 2.0 * t;
    let mut denominator = odd(n);
    let mut term = 1.0 / denominator;
    let mut sum = term;
    // The loop ends for every finite `t ≥ 0`: the ratio of consecutive terms,
    // `2t / (2n + 2k + 1)`, decreases towards zero as `k` grows.
    loop {
        denominator += 2.0;
        term *= two_t / denominator;
        sum += term;
        // Each later term is smaller than the one before it times `ratio`,
        // so the tail is bounded by the geometric series `term·ratio/(1−ratio)`.
        let ratio = two_t / (denominator + 2.0);
        if ratio < 1.0 && term * ratio <= (1.0 - ratio) * SERIES_TAIL * sum {
            return sum;
        }
    }
}

/// `2n + 1` as a float.
fn odd(n: usize) -> f64 {
    (2 * n + 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::reference::gauss_legendre;
    use crate::math::double_factorial;

    const EPS: f64 = f64::EPSILON;

    /// Highest order covered by the tests; `(gg|gg)` integrals need 16.
    const N_MAX: usize = 32;

    /// Double-double arithmetic (about 31 significant digits), with just the
    /// operations needed to evaluate the series (2) as a reference.
    ///
    /// The error-free transformations are the classical ones of Dekker and
    /// Knuth; `two_prod` relies on the fused multiply-add.
    mod double_double {
        use std::ops::{Add, Div, Mul, Sub};

        /// The unevaluated sum `hi + lo`, with `|lo| ≤ ulp(hi) / 2`.
        #[derive(Clone, Copy, Debug)]
        pub struct Dd {
            pub hi: f64,
            pub lo: f64,
        }

        /// `a + b = s + e` exactly.
        fn two_sum(a: f64, b: f64) -> (f64, f64) {
            let s = a + b;
            let bb = s - a;
            (s, (a - (s - bb)) + (b - bb))
        }

        /// `a + b = s + e` exactly, provided `|a| ≥ |b|`.
        fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
            let s = a + b;
            (s, b - (s - a))
        }

        /// `a · b = p + e` exactly.
        fn two_prod(a: f64, b: f64) -> (f64, f64) {
            let p = a * b;
            (p, a.mul_add(b, -p))
        }

        impl From<f64> for Dd {
            fn from(x: f64) -> Self {
                Self { hi: x, lo: 0.0 }
            }
        }

        impl Add for Dd {
            type Output = Self;
            fn add(self, other: Self) -> Self {
                let (s, e) = two_sum(self.hi, other.hi);
                let (t, f) = two_sum(self.lo, other.lo);
                let (s, e) = quick_two_sum(s, e + t);
                let (hi, lo) = quick_two_sum(s, e + f);
                Self { hi, lo }
            }
        }

        impl Sub for Dd {
            type Output = Self;
            fn sub(self, other: Self) -> Self {
                self + Self {
                    hi: -other.hi,
                    lo: -other.lo,
                }
            }
        }

        impl Mul for Dd {
            type Output = Self;
            fn mul(self, other: Self) -> Self {
                let (p, e) = two_prod(self.hi, other.hi);
                let (hi, lo) = quick_two_sum(p, e + (self.hi * other.lo + self.lo * other.hi));
                Self { hi, lo }
            }
        }

        impl Div for Dd {
            type Output = Self;
            fn div(self, other: Self) -> Self {
                // Long division, three quotient digits.
                let q1 = self.hi / other.hi;
                let r = self - other * Self::from(q1);
                let q2 = r.hi / other.hi;
                let r = r - other * Self::from(q2);
                let q3 = r.hi / other.hi;
                let (hi, lo) = quick_two_sum(q1, q2);
                Self { hi, lo } + Self::from(q3)
            }
        }

        /// `exp(t)` for `t ≥ 0`: Taylor series of a scaled argument, then
        /// repeated squaring.
        pub fn exp(t: f64) -> Dd {
            let mut squarings = 0;
            let mut reduced = t;
            while reduced > 1.0 / 64.0 {
                reduced *= 0.5;
                squarings += 1;
            }
            let reduced = Dd::from(reduced);
            let mut term = Dd::from(1.0);
            let mut sum = Dd::from(1.0);
            for k in 1..=24 {
                term = term * reduced / Dd::from(f64::from(k));
                sum = sum + term;
            }
            for _ in 0..squarings {
                sum = sum * sum;
            }
            sum
        }
    }

    use double_double::Dd;

    /// `F_0(t), …, F_{n_max}(t)` in double-double: the series (2) for the
    /// highest order and the recurrence (3) downwards, where it is stable.
    fn reference(n_max: usize, t: f64) -> Vec<Dd> {
        let two_t = Dd::from(2.0 * t);
        let exp_neg_t = Dd::from(1.0) / double_double::exp(t);

        let mut denominator = odd(n_max);
        let mut term = Dd::from(1.0) / Dd::from(denominator);
        let mut sum = term;
        loop {
            denominator += 2.0;
            term = term * two_t / Dd::from(denominator);
            sum = sum + term;
            if 2.0 * t / (denominator + 2.0) < 0.5 && term.hi < 1e-40 * sum.hi {
                break;
            }
        }

        let mut values = vec![exp_neg_t * sum; n_max + 1];
        for m in (0..n_max).rev() {
            values[m] = (two_t * values[m + 1] + exp_neg_t) / Dd::from(odd(m));
        }
        values
    }

    /// Relative error of `value`, in units of ε.
    fn error_in_eps(value: f64, exact: Dd) -> f64 {
        (((value - exact.hi) - exact.lo) / exact.hi).abs() / EPS
    }

    /// Arguments from 0 to 200 on an irregular grid, plus very small ones.
    fn arguments() -> Vec<f64> {
        let mut arguments: Vec<f64> = (0..1160).map(|i| 0.173 * f64::from(i)).collect();
        arguments.extend((1..=12).map(|e| 10f64.powi(-e)));
        arguments
    }

    #[test]
    fn zero_argument_gives_one_over_two_n_plus_one() {
        for (n, value) in boys(N_MAX, 0.0).into_iter().enumerate() {
            assert_eq!(value, 1.0 / odd(n));
        }
    }

    /// The main accuracy test: every order up to 32, whatever the highest
    /// order requested, over the whole grid of arguments.
    #[test]
    fn agrees_with_the_double_double_reference() {
        let mut worst = 0.0_f64;
        for t in arguments() {
            let exact = reference(N_MAX, t);
            for n_max in 0..=N_MAX {
                for (n, value) in boys(n_max, t).into_iter().enumerate() {
                    let error = error_in_eps(value, exact[n]);
                    assert!(
                        error <= 16.0,
                        "F_{n}({t}) with n_max = {n_max}: {value:e} is off by {error:.1} eps"
                    );
                    worst = worst.max(error);
                }
            }
        }
        // The bound above is not slack left by a broken comparison.
        assert!(worst > 1.0, "suspiciously perfect agreement: {worst} eps");
    }

    /// Independent of everything above: the defining integral (1) by
    /// Gauss–Legendre quadrature in plain double precision.
    #[test]
    fn agrees_with_quadrature_of_the_definition() {
        let rule = gauss_legendre(128);
        for t in [
            0.0, 0.3, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 24.9, 25.0, 30.0, 45.0, 70.0, 120.0,
        ] {
            let values = boys(16, t);
            for (n, &value) in values.iter().enumerate() {
                let power = i32::try_from(2 * n).expect("small");
                let quadrature: f64 = rule
                    .iter()
                    .map(|&(u, weight)| weight * u.powi(power) * (-t * u * u).exp())
                    .sum();
                approx::assert_relative_eq!(value, quadrature, max_relative = 2e-13);
            }
        }
    }

    /// The two branches share nothing but the recurrence, so their agreement
    /// where both are legitimate checks the series against the error function.
    #[test]
    fn the_two_branches_agree_where_both_apply() {
        for n_max in [0, 1, 2, 4, 8, 12, 16, 24, 32] {
            let mut t = n_max as f64 + 1.5;
            while t <= 100.0 {
                let mut from_erf = vec![0.0; n_max + 1];
                let mut from_series = vec![0.0; n_max + 1];
                upward(t, &mut from_erf);
                downward(t, &mut from_series);
                for n in 0..=n_max {
                    approx::assert_relative_eq!(
                        from_erf[n],
                        from_series[n],
                        max_relative = 48.0 * EPS
                    );
                }
                t += 0.61;
            }
        }
    }

    #[test]
    fn large_arguments_reach_the_asymptotic_form() {
        // F_n(t) → (2n − 1)!! / 2^(n+1) · √(π / t^(2n+1)) once exp(−t) is negligible.
        for t in [200.0_f64, 1.0e3, 1.0e5, 1.0e8] {
            for (n, value) in boys(16, t).into_iter().enumerate() {
                let n_i32 = i32::try_from(n).expect("small");
                let expected = double_factorial(2 * n_i32 - 1) / 2f64.powi(n_i32 + 1)
                    * (PI / t.powi(2 * n_i32 + 1)).sqrt();
                approx::assert_relative_eq!(value, expected, max_relative = 64.0 * EPS);
            }
        }
    }

    #[test]
    fn values_decrease_with_the_order_and_with_the_argument() {
        let arguments = [0.0, 0.1, 1.0, 4.9, 5.1, 12.0, 20.9, 21.1, 35.0, 80.0];
        let mut previous: Option<Vec<f64>> = None;
        for t in arguments {
            let values = boys(16, t);
            assert!(values.iter().all(|&f| f > 0.0), "t = {t}");
            assert!(values.windows(2).all(|w| w[1] < w[0]), "t = {t}");
            if let Some(previous) = previous {
                assert!(
                    values
                        .iter()
                        .zip(&previous)
                        .all(|(now, before)| now < before),
                    "t = {t}"
                );
            }
            previous = Some(values);
        }
    }

    /// Regression test for the defect that motivated the rewrite.
    ///
    /// The first version of this module summed the alternating Maclaurin
    /// series for every `t < 25`. Near that limit its terms reach about 1e9
    /// and cancel to 1e-8, so the high orders were rounding noise: for
    /// `F_8(24.9)` it returned −9.6e-9. The reference value below comes from
    /// the double-double evaluation used above.
    #[test]
    fn high_orders_are_right_just_below_t_25() {
        let exact = 9.515_901_246_983_537e-9;
        let value = boys(8, 24.9)[8];
        approx::assert_relative_eq!(value, exact, max_relative = 16.0 * EPS);

        let same_order_above_25 = boys(8, 25.0)[8];
        approx::assert_relative_eq!(
            same_order_above_25,
            9.197_200_654_982_595e-9,
            max_relative = 16.0 * EPS
        );
    }

    #[test]
    fn invalid_arguments_give_nan() {
        for t in [-1.0e-3, -5.0, f64::NEG_INFINITY, f64::NAN] {
            assert!(boys(3, t).iter().all(|f| f.is_nan()), "t = {t}");
        }
    }

    #[test]
    fn an_infinite_argument_gives_zero() {
        assert_eq!(boys(4, f64::INFINITY), vec![0.0; 5]);
    }
}
