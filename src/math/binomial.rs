//! Binomial coefficients `C(n, k) = n! / (k! · (n-k)!)`.
//!
//! Multiplicative implementation that never forms large factorials. It
//! supports large `n` as long as the result fits in `u64`.

/// Binomial coefficient `C(n, k)`. Returns `0` if `k > n`.
///
/// # Panics
/// If the result does not fit in `u64`, in every build profile.
#[must_use]
pub fn binomial(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    if k == 0 {
        return 1;
    }
    // The running product is `C(n, i + 1)` after each step, so the division
    // is always exact. It is carried in `u128` because the intermediate
    // `result * (n - i)` can exceed `u64` even when the final value fits.
    let mut result: u128 = 1;
    for i in 0..k {
        result = result
            .checked_mul((n - i) as u128)
            .expect("binomial: intermediate product overflows u128")
            / (i as u128 + 1);
    }
    u64::try_from(result).expect("binomial: result does not fit in u64")
}

/// Binomial coefficient as `f64`, for `n` large enough that `u64` would
/// overflow. The result is rounded, not exact.
#[must_use]
pub fn binomial_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    if k == 0 {
        return 1.0;
    }
    let mut result = 1.0_f64;
    for i in 0..k {
        result *= (n - i) as f64 / (i + 1) as f64;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pascal_triangle_first_rows() {
        // C(0,0) = 1
        assert_eq!(binomial(0, 0), 1);
        // C(n, 0) = C(n, n) = 1
        for n in 0..10 {
            assert_eq!(binomial(n, 0), 1);
            assert_eq!(binomial(n, n), 1);
        }
        // C(5, k) row
        let row5 = [1, 5, 10, 10, 5, 1];
        for (k, &expected) in row5.iter().enumerate() {
            assert_eq!(binomial(5, k), expected);
        }
    }

    #[test]
    fn pascal_recursion_holds() {
        // C(n, k) = C(n-1, k-1) + C(n-1, k)
        for n in 1..15 {
            for k in 1..n {
                assert_eq!(
                    binomial(n, k),
                    binomial(n - 1, k - 1) + binomial(n - 1, k),
                    "failed at C({n}, {k})"
                );
            }
        }
    }

    #[test]
    fn k_greater_than_n_is_zero() {
        assert_eq!(binomial(3, 5), 0);
        assert_eq!(binomial(0, 1), 0);
    }

    #[test]
    fn fci_dimensions() {
        // C(7, 4) = 35: restricted FCI sector for frozen-core H₂O.
        assert_eq!(binomial(7, 4), 35);
        // C(7, 5) = 21: H₂O without frozen core (5 alpha in 7 orbitals).
        assert_eq!(binomial(7, 5), 21);
        // C(8, 4) = 70: NH₃ without frozen core.
        assert_eq!(binomial(8, 4), 70);
    }

    #[test]
    fn large_value_no_overflow_u64() {
        // C(30, 15) = 155_117_520
        assert_eq!(binomial(30, 15), 155_117_520);
        // C(50, 25) ≈ 1.26e14, fits in u64.
        assert_eq!(binomial(50, 25), 126_410_606_437_752);
    }

    #[test]
    fn largest_central_binomial_in_u64() {
        // C(67, 33) is the largest central coefficient below 2^64; the
        // intermediate products on the way exceed u64.
        assert_eq!(binomial(67, 33), 14_226_520_737_620_288_370);
    }

    #[test]
    #[should_panic(expected = "does not fit in u64")]
    fn overflow_panics_instead_of_wrapping() {
        let _ = binomial(68, 34);
    }

    #[test]
    fn binomial_f64_matches_u64_for_small() {
        for n in 0..15 {
            for k in 0..=n {
                approx::assert_abs_diff_eq!(
                    binomial_f64(n, k),
                    binomial(n, k) as f64,
                    epsilon = 1e-9,
                );
            }
        }
    }
}
