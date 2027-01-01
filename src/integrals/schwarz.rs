//! Cauchy–Schwarz bounds for screening electron-repulsion integrals.
//!
//! The integral `(ij|kl)` is an inner product of the two charge
//! distributions `i·j` and `k·l`, so
//!
//! ```text
//! |(ij|kl)| ≤ Q_ij · Q_kl,        Q_ij = √(ij|ij).
//! ```
//!
//! Computing the `N²` numbers `Q_ij` first lets a caller skip every quartet
//! whose bound is negligible without evaluating it.
//!
//! # Reference
//!
//! M. Häser and R. Ahlrichs, *J. Comput. Chem.* **10**, 104 (1989).

use crate::basis::ContractedGaussian;

use super::electron_repulsion;

/// Default screening threshold, in hartree.
///
/// A quartet may be skipped when `Q_ij · Q_kl` is below this value; the
/// integral left out is then smaller than the threshold in absolute value.
pub const SCHWARZ_DEFAULT_THRESHOLD: f64 = 1e-12;

/// The bounds `Q_ij = √(ij|ij)` for every pair of basis functions.
#[derive(Debug, Clone)]
pub struct SchwarzCache {
    /// Row-major `n × n` matrix.
    q: Vec<f64>,
    n: usize,
}

impl SchwarzCache {
    /// Computes the bounds for `basis`, at the cost of `N(N+1)/2` integrals.
    #[must_use]
    pub fn new(basis: &[ContractedGaussian]) -> Self {
        let n = basis.len();
        let mut q = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                // `(ij|ij)` cannot be negative, but a value that is zero to
                // rounding error can come out as −1e-30: take the magnitude
                // so that the bound is never NaN.
                let bound = electron_repulsion(&basis[i], &basis[j], &basis[i], &basis[j])
                    .abs()
                    .sqrt();
                q[i * n + j] = bound;
                q[j * n + i] = bound;
            }
        }
        Self { q, n }
    }

    /// Number of basis functions the bounds were computed for.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Whether the basis was empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The bound `Q_ij`.
    ///
    /// # Panics
    ///
    /// If `i` or `j` is not smaller than [`len`](Self::len).
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        assert!(
            i < self.n && j < self.n,
            "SchwarzCache index ({i}, {j}) out of bounds for {} basis functions",
            self.n
        );
        self.q[i * self.n + j]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::build_basis;
    use crate::molecule::Atom;

    /// Water in STO-3G: seven functions, s and p, on three centres.
    fn water() -> Vec<ContractedGaussian> {
        build_basis(&[
            Atom::new_unchecked(8, [0.0, -0.143_225_816_552, 0.0]),
            Atom::new_unchecked(1, [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            Atom::new_unchecked(1, [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ])
        .expect("H and O are in the table")
    }

    #[test]
    fn stores_the_square_root_of_the_diagonal_integrals() {
        let basis = water();
        let cache = SchwarzCache::new(&basis);
        assert_eq!(cache.len(), 7);
        assert!(!cache.is_empty());
        for i in 0..7 {
            for j in 0..7 {
                let expected =
                    electron_repulsion(&basis[i], &basis[j], &basis[i], &basis[j]).sqrt();
                approx::assert_relative_eq!(cache.get(i, j), expected, max_relative = 1e-12);
                assert_eq!(cache.get(i, j), cache.get(j, i));
            }
        }
    }

    /// The property the cache exists for, over every quartet of the basis.
    #[test]
    fn bounds_every_integral() {
        let basis = water();
        let cache = SchwarzCache::new(&basis);
        for i in 0..7 {
            for j in 0..7 {
                for k in 0..7 {
                    for l in 0..7 {
                        let value = electron_repulsion(&basis[i], &basis[j], &basis[k], &basis[l]);
                        let bound = cache.get(i, j) * cache.get(k, l);
                        assert!(
                            value.abs() <= bound * (1.0 + 1e-10) + 1e-14,
                            "({i}{j}|{k}{l}) = {value} exceeds its bound {bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn an_empty_basis_gives_an_empty_cache() {
        let cache = SchwarzCache::new(&[]);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn an_index_outside_the_basis_panics() {
        let basis = water();
        let cache = SchwarzCache::new(&basis[..2]);
        // Row 0, column 2 would alias row 1, column 0 in the flat storage.
        let _ = cache.get(0, 2);
    }
}
