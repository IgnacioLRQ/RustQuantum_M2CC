//! Error function `erf(x)`: Cody 1969 rational Chebyshev approximation on
//! split intervals.
//!
//! Branches on `|x|`:
//!
//! - `|x| < 2⁻²⁸`: leading-order Taylor term `erf(x) ≈ 2/√π · x`, which
//!   avoids the underflow of `x²`.
//! - `|x| < 0.84375`: rational approximation in `x²`,
//!   `erf(x) = x + x · R(x²)/S(x²)`.
//! - `|x| < 1.25`: rational approximation in `(|x|−1)`,
//!   `erf(x) = erx + P(s)/Q(s)`.
//! - `|x| < 6.0`: erfc via
//!   `exp(−z²−9/16) · exp((z−x)(z+x) + R(1/x²)/S(1/x²)) / |x|`,
//!   where `z` is `|x|` with the low 32 bits of the mantissa cleared (so
//!   that `z·z` is exact), and `R/S` switches between two rational
//!   approximations at `|x| = 1/0.35 ≈ 2.857`.
//! - `|x| ≥ 6.0`: `erf(x) = ±1` in `f64` (`erfc(6) ≈ 2 × 10⁻¹⁷`).
//!
//! Accuracy: checked against the `libm` crate (an independent port of the
//! same source) in the test `erf_matches_libm_reference`.
//!
//! **References**:
//! - Cody, W. J., *"Rational Chebyshev Approximations for the Error
//!   Function"*, *Math. Comp.* **23** (107), 631–637 (1969).
//!   DOI: <https://doi.org/10.1090/S0025-5718-1969-0247736-4>.
//! - Coefficients and algorithm ported from `s_erf.c` in fdlibm, using its
//!   decimal literals.
//!
//! # Third-party notice
//!
//! This file is a Rust port of `s_erf.c` from fdlibm, which carries the
//! following notice:
//!
//! ```text
//! ====================================================
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunPro, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this
//! software is freely granted, provided that this notice
//! is preserved.
//! ====================================================
//! ```

// The coefficients below keep all 21 significant digits printed in fdlibm
// (more than the ~17 an f64 can hold), so that they can be compared
// character by character against the upstream `s_erf.c`. Rust rounds each
// literal to the nearest f64.
#![allow(clippy::excessive_precision)]

use std::f64::consts::FRAC_2_SQRT_PI;

// Constant of the second interval: erf(x) = ERX + P(s)/Q(s), s = |x| − 1.
const ERX: f64 = 8.450_629_115_104_675_292_97e-01;

// ── Interval 1: |x| ≤ 0.84375 ──────────────────────────────
const PP0: f64 = 1.283_791_670_955_125_585_61e-01;
const PP1: f64 = -3.250_421_072_470_014_993_70e-01;
const PP2: f64 = -2.848_174_957_559_851_047_66e-02;
const PP3: f64 = -5.770_270_296_489_441_591_57e-03;
const PP4: f64 = -2.376_301_665_665_016_260_84e-05;
const QQ1: f64 = 3.979_172_239_591_553_528_19e-01;
const QQ2: f64 = 6.502_224_998_876_729_444_85e-02;
const QQ3: f64 = 5.081_306_281_875_765_627_76e-03;
const QQ4: f64 = 1.324_947_380_043_216_445_26e-04;
const QQ5: f64 = -3.960_228_278_775_368_123_20e-06;

// ── Interval 2: 0.84375 < |x| ≤ 1.25 ───────────────────────
const PA0: f64 = -2.362_118_560_752_659_440_77e-03;
const PA1: f64 = 4.148_561_186_837_483_316_66e-01;
const PA2: f64 = -3.722_078_760_357_013_238_47e-01;
const PA3: f64 = 3.183_466_199_011_617_536_74e-01;
const PA4: f64 = -1.108_946_942_823_966_774_76e-01;
const PA5: f64 = 3.547_830_432_561_823_593_71e-02;
const PA6: f64 = -2.166_375_594_868_790_843_00e-03;
const QA1: f64 = 1.064_208_804_008_442_282_86e-01;
const QA2: f64 = 5.403_979_177_021_710_489_37e-01;
const QA3: f64 = 7.182_865_441_419_626_628_68e-02;
const QA4: f64 = 1.261_712_198_087_616_421_12e-01;
const QA5: f64 = 1.363_708_391_202_905_073_62e-02;
const QA6: f64 = 1.198_449_984_679_910_741_70e-02;

// ── Interval 3: 1.25 < |x| ≤ 1/0.35 ≈ 2.857 ────────────────
const RA0: f64 = -9.864_944_034_847_148_227_05e-03;
const RA1: f64 = -6.938_585_727_071_817_643_72e-01;
const RA2: f64 = -1.055_862_622_532_329_098_14e+01;
const RA3: f64 = -6.237_533_245_032_600_603_96e+01;
const RA4: f64 = -1.623_966_694_625_734_703_55e+02;
const RA5: f64 = -1.846_050_929_067_110_359_94e+02;
const RA6: f64 = -8.128_743_550_630_659_342_46e+01;
const RA7: f64 = -9.814_329_344_169_145_485_92e+00;
const SA1: f64 = 1.965_127_166_743_925_712_92e+01;
const SA2: f64 = 1.376_577_541_435_190_426_00e+02;
const SA3: f64 = 4.345_658_774_752_292_288_21e+02;
const SA4: f64 = 6.453_872_717_332_678_803_36e+02;
const SA5: f64 = 4.290_081_400_275_678_333_86e+02;
const SA6: f64 = 1.086_350_055_417_794_351_34e+02;
const SA7: f64 = 6.570_249_770_319_281_701_35e+00;
const SA8: f64 = -6.042_441_521_485_809_874_38e-02;

// ── Interval 4: 1/0.35 < |x| ≤ 6.0 ─────────────────────────
const RB0: f64 = -9.864_942_924_700_099_285_97e-03;
const RB1: f64 = -7.992_832_376_805_230_065_74e-01;
const RB2: f64 = -1.775_795_491_775_475_198_89e+01;
const RB3: f64 = -1.606_363_848_558_219_160_62e+02;
const RB4: f64 = -6.375_664_433_683_896_277_22e+02;
const RB5: f64 = -1.025_095_131_611_077_249_54e+03;
const RB6: f64 = -4.835_191_916_086_513_970_19e+02;
const SB1: f64 = 3.033_806_074_348_245_829_24e+01;
const SB2: f64 = 3.257_925_129_965_739_188_26e+02;
const SB3: f64 = 1.536_729_586_084_436_959_94e+03;
const SB4: f64 = 3.199_858_219_508_595_539_08e+03;
const SB5: f64 = 2.553_050_406_433_164_425_83e+03;
const SB6: f64 = 4.745_285_412_069_553_672_15e+02;
const SB7: f64 = -2.244_095_244_658_581_833_62e+01;

const TINY_X: f64 = 3.725_290_298_461_914_1e-09; // 2⁻²⁸
const BOUNDARY_LOW_MID: f64 = 0.84375;
const BOUNDARY_MID_HIGH: f64 = 1.25;
const SPLIT_HIGH: f64 = 1.0 / 0.35; // ≈ 2.857
const SATURATION: f64 = 6.0;

/// Error function `erf(x)` via the Cody 1969 rational Chebyshev approximation.
///
/// Returns `NaN` for a NaN input and `±1.0` for `±∞`.
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }

    let abs_x = x.abs();
    let sign = if x < 0.0 { -1.0 } else { 1.0 };

    // Branch 0: tiny x, leading-order Taylor term.
    if abs_x < TINY_X {
        return FRAC_2_SQRT_PI * x;
    }

    // Branch 1: |x| < 0.84375
    if abs_x < BOUNDARY_LOW_MID {
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        return x + x * (r / s);
    }

    // Branch 2: 0.84375 ≤ |x| < 1.25
    if abs_x < BOUNDARY_MID_HIGH {
        let s = abs_x - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        return sign * (ERX + p / q);
    }

    // Saturation: |x| ≥ 6 ⇒ erf = ±1 in f64.
    if abs_x >= SATURATION {
        return sign;
    }

    // Branches 3/4: erfc via a rational approximation.
    // fdlibm factors the exponential in two. `exp(−z²−9/16)` is evaluated
    // on an argument whose low 32 mantissa bits are zero, so that `z*z` is
    // exact, and the separate `exp((z−x)(z+x) + R/S)` carries the small
    // correction.
    let s = 1.0 / (abs_x * abs_x);
    let (r, big_s) = if abs_x < SPLIT_HIGH {
        let r =
            RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        let ss = 1.0
            + s * (SA1
                + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
        (r, ss)
    } else {
        let r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        let ss =
            1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
        (r, ss)
    };

    let z = f64::from_bits(abs_x.to_bits() & 0xFFFF_FFFF_0000_0000);
    let exp_a = (-z * z - 0.5625).exp();
    let exp_b = ((z - abs_x) * (z + abs_x) + r / big_s).exp();
    let r_value = exp_a * exp_b;
    let erfc_scaled = r_value / abs_x;

    sign * (1.0 - erfc_scaled)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ───────────────────────────────────────────────────────────
    // Unit tests
    // ───────────────────────────────────────────────────────────

    /// erf(0) = 0 exactly.
    #[test]
    fn test_erf_zero() {
        assert_eq!(erf(0.0), 0.0);
    }

    /// Reference values of erf(0.5), erf(1), erf(2), erf(3).
    #[test]
    fn test_erf_known_values() {
        approx::assert_abs_diff_eq!(erf(0.5), 0.520_499_877_813_046_5, epsilon = 1e-15);
        approx::assert_abs_diff_eq!(erf(1.0), 0.842_700_792_949_714_9, epsilon = 1e-15);
        approx::assert_abs_diff_eq!(erf(2.0), 0.995_322_265_018_952_7, epsilon = 1e-15);
        approx::assert_abs_diff_eq!(erf(3.0), 0.999_977_909_503_001_4, epsilon = 1e-15);
    }

    /// erf(−x) = −erf(x), bit for bit.
    #[test]
    fn test_erf_oddness() {
        for &x in &[0.1_f64, 0.5, 1.0, 2.5, 4.0, 5.5] {
            assert_eq!(erf(-x), -erf(x));
        }
    }

    /// erf(5) ≈ 1, erf(6) = 1 (saturation).
    #[test]
    fn test_erf_asymptotic() {
        let r5 = erf(5.0);
        assert!(r5 > 1.0 - 1e-11, "erf(5) = {r5}, expected close to 1");
        assert!(r5 <= 1.0);
        assert_eq!(erf(6.0), 1.0);
        assert_eq!(erf(100.0), 1.0);
    }

    /// erf(tiny x) ≈ 2/√π · x (leading-order Taylor term).
    #[test]
    fn test_erf_tiny_x() {
        let x = 1e-10;
        let expected = FRAC_2_SQRT_PI * x;
        approx::assert_abs_diff_eq!(erf(x), expected, epsilon = 1e-25);
    }

    /// NaN in, NaN out.
    #[test]
    fn test_erf_nan() {
        assert!(erf(f64::NAN).is_nan());
    }

    /// ±∞ in, ±1 out.
    #[test]
    fn test_erf_infinity() {
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
    }

    /// erf is strictly increasing across all branches. The sample points
    /// straddle every boundary of the split-interval algorithm.
    #[test]
    fn test_erf_monotonic() {
        let xs = [
            -6.0_f64, -5.0, -2.857, -1.5, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 1.25, 1.5, 2.857,
            3.0, 5.0, 6.0,
        ];
        let mut prev = erf(xs[0]);
        for &x in &xs[1..] {
            let curr = erf(x);
            assert!(
                curr > prev,
                "monotonicity violated at x={x}: erf({x}) = {curr}, prev = {prev}"
            );
            prev = curr;
        }
    }

    /// erf is continuous across the three inner boundaries (0.84375, 1.25,
    /// 1/0.35). Over `±ε` the step must match the derivative estimate
    /// `2ε · erf'(x) = 2ε · (2/√π) · exp(−x²)`; a wrong coefficient or
    /// branch would produce a much larger jump.
    #[test]
    fn test_erf_branch_continuity() {
        let eps = 1e-10;
        for &b in &[0.843_75_f64, 1.25, 1.0 / 0.35] {
            let below = erf(b - eps);
            let above = erf(b + eps);
            let expected_gap = 2.0 * eps * FRAC_2_SQRT_PI * (-b * b).exp();
            let actual_gap = above - below;
            approx::assert_abs_diff_eq!(actual_gap, expected_gap, epsilon = 1e-13);
        }
    }

    // ───────────────────────────────────────────────────────────
    // Validation against an independent implementation
    // ───────────────────────────────────────────────────────────

    /// Distance in units in the last place between two finite doubles of
    /// the same sign.
    fn ulp_distance(a: f64, b: f64) -> u64 {
        a.to_bits().abs_diff(b.to_bits())
    }

    /// `erf` agrees with the `libm` crate to within 1 ULP on a dense grid
    /// covering every branch, on both signs, plus points just either side
    /// of each branch boundary.
    #[test]
    fn erf_matches_libm_reference() {
        let mut xs: Vec<f64> = (0..=70_000).map(|i| f64::from(i) * 1.0e-4).collect();
        for b in [TINY_X, 0.843_75, 1.25, 1.0 / 0.35, 6.0] {
            for k in -4_i32..=4 {
                xs.push(b * (1.0 + f64::from(k) * f64::EPSILON));
            }
        }
        xs.extend([1.0e-300, 1.0e-20, 1.0e-9, 10.0, 27.0, 1.0e10]);

        let mut worst = 0_u64;
        for &x in &xs {
            for x in [x, -x] {
                let ours = erf(x);
                let reference = libm::erf(x);
                let d = ulp_distance(ours, reference);
                assert!(
                    d <= 1,
                    "erf({x:e}) = {ours:e}, libm gives {reference:e} ({d} ULP apart)"
                );
                worst = worst.max(d);
            }
        }
        assert!(worst <= 1);
    }
}
