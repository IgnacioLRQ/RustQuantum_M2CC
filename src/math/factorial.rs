//! Factorials and double factorials.
//!
//! Tabulated as `f64` for small arguments (up to `22!`, `33!!` and `34!!`)
//! and extended by repeated multiplication in `f64` beyond the tables.

/// Factorial `n!` as `f64`.
///
/// For `n ≤ 22` the value comes from a precomputed table and is exact in
/// `f64`; for `n > 22` it is the product in `f64`, which may be rounded.
#[must_use]
pub fn factorial(n: u32) -> f64 {
    const TABLE: [f64; 23] = [
        1.0,                             // 0!
        1.0,                             // 1!
        2.0,                             // 2!
        6.0,                             // 3!
        24.0,                            // 4!
        120.0,                           // 5!
        720.0,                           // 6!
        5040.0,                          // 7!
        40_320.0,                        // 8!
        362_880.0,                       // 9!
        3_628_800.0,                     // 10!
        39_916_800.0,                    // 11!
        479_001_600.0,                   // 12!
        6_227_020_800.0,                 // 13!
        87_178_291_200.0,                // 14!
        1_307_674_368_000.0,             // 15!
        20_922_789_888_000.0,            // 16!
        355_687_428_096_000.0,           // 17!
        6_402_373_705_728_000.0,         // 18!
        121_645_100_408_832_000.0,       // 19!
        2_432_902_008_176_640_000.0,     // 20!
        51_090_942_171_709_440_000.0,    // 21!
        1_124_000_727_777_607_680_000.0, // 22!
    ];
    if (n as usize) < TABLE.len() {
        TABLE[n as usize]
    } else {
        let mut acc = TABLE[TABLE.len() - 1];
        for k in (TABLE.len() as u32)..=n {
            acc *= f64::from(k);
        }
        acc
    }
}

/// Double factorial `n!! = n · (n-2) · (n-4) · ...` with the standard
/// convention `(-1)!! = 1` and `0!! = 1`. Any `n ≤ 0` returns `1`.
///
/// Used in Gaussian integrals (normalisation factor of Cartesian
/// functions: `(2l-1)!!`).
#[must_use]
pub fn double_factorial(n: i32) -> f64 {
    if n <= 0 {
        // (-1)!! = 0!! = 1 by convention
        return 1.0;
    }
    const TABLE_ODD: [f64; 17] = [
        1.0,                         // 1!!
        3.0,                         // 3!!
        15.0,                        // 5!!
        105.0,                       // 7!!
        945.0,                       // 9!!
        10_395.0,                    // 11!!
        135_135.0,                   // 13!!
        2_027_025.0,                 // 15!!
        34_459_425.0,                // 17!!
        654_729_075.0,               // 19!!
        13_749_310_575.0,            // 21!!
        316_234_143_225.0,           // 23!!
        7_905_853_580_625.0,         // 25!!
        213_458_046_676_875.0,       // 27!!
        6_190_283_353_629_375.0,     // 29!!
        191_898_783_962_510_625.0,   // 31!!
        6_332_659_870_762_850_625.0, // 33!!
    ];
    const TABLE_EVEN: [f64; 17] = [
        2.0,                          // 2!!
        8.0,                          // 4!!
        48.0,                         // 6!!
        384.0,                        // 8!!
        3_840.0,                      // 10!!
        46_080.0,                     // 12!!
        645_120.0,                    // 14!!
        10_321_920.0,                 // 16!!
        185_794_560.0,                // 18!!
        3_715_891_200.0,              // 20!!
        81_749_606_400.0,             // 22!!
        1_961_990_553_600.0,          // 24!!
        51_011_754_393_600.0,         // 26!!
        1_428_329_123_020_800.0,      // 28!!
        42_849_873_690_624_000.0,     // 30!!
        1_371_195_958_099_968_000.0,  // 32!!
        46_620_662_575_398_912_000.0, // 34!!
    ];
    let n_usize = n as usize;
    if n & 1 == 1 {
        // n odd: n = 2k+1, k = (n-1)/2
        let k = (n_usize - 1) / 2;
        if k < TABLE_ODD.len() {
            return TABLE_ODD[k];
        }
        let mut acc = TABLE_ODD[TABLE_ODD.len() - 1];
        let last_n = 2 * (TABLE_ODD.len() as i32) - 1; // 33
        let mut m = last_n + 2;
        while m <= n {
            acc *= f64::from(m);
            m += 2;
        }
        acc
    } else {
        // n even: n = 2k, k = n/2
        let k = n_usize / 2 - 1;
        if k < TABLE_EVEN.len() {
            return TABLE_EVEN[k];
        }
        let mut acc = TABLE_EVEN[TABLE_EVEN.len() - 1];
        let last_n = 2 * (TABLE_EVEN.len() as i32); // 34
        let mut m = last_n + 2;
        while m <= n {
            acc *= f64::from(m);
            m += 2;
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorial_small_values() {
        assert_eq!(factorial(0), 1.0);
        assert_eq!(factorial(1), 1.0);
        assert_eq!(factorial(5), 120.0);
        assert_eq!(factorial(10), 3_628_800.0);
        assert_eq!(factorial(20), 2_432_902_008_176_640_000.0);
    }

    #[test]
    fn factorial_above_table() {
        // 23! = 25_852_016_738_884_976_640_000; not exactly representable in f64, hence the tolerance.
        approx::assert_abs_diff_eq!(
            factorial(23),
            25_852_016_738_884_976_640_000.0,
            epsilon = 1e7,
        );
    }

    #[test]
    fn double_factorial_special_values() {
        assert_eq!(double_factorial(-1), 1.0);
        assert_eq!(double_factorial(0), 1.0);
        assert_eq!(double_factorial(1), 1.0);
        assert_eq!(double_factorial(2), 2.0);
        assert_eq!(double_factorial(3), 3.0);
        assert_eq!(double_factorial(5), 15.0);
        assert_eq!(double_factorial(8), 384.0);
        assert_eq!(double_factorial(11), 10_395.0);
    }

    #[test]
    fn double_factorial_above_table() {
        // 35!! = 35 · 33!! = 35 · 6_332_659_870_762_850_625 ≈ 2.216...e20
        approx::assert_abs_diff_eq!(
            double_factorial(35),
            221_643_095_476_699_771_875.0,
            epsilon = 1e7,
        );
    }

    #[test]
    fn factorial_recursion_matches_table_for_n_leq_22() {
        let mut acc = 1.0_f64;
        for n in 0..=22u32 {
            assert_eq!(factorial(n), acc);
            acc *= f64::from(n + 1);
        }
    }
}
