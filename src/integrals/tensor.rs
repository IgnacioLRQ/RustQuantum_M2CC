//! Dense storage for the four-index array of electron-repulsion integrals.

/// The integrals `(ij|kl)` of a basis of `n` functions, as a dense
/// `n × n × n × n` array.
///
/// The storage is one contiguous, row-major vector with `n⁴` entries; the
/// permutation symmetry of the integrals is not exploited. At eight bytes per
/// entry that is 19 kB for 7 functions and 800 MB for 100.
#[derive(Debug, Clone, PartialEq)]
pub struct EriTensor {
    data: Vec<f64>,
    n: usize,
}

impl EriTensor {
    /// An `n × n × n × n` array of zeros.
    ///
    /// # Panics
    ///
    /// If `n⁴` does not fit in a `usize`.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        let len = n
            .checked_pow(4)
            .expect("the number of integrals, n^4, overflows usize");
        Self {
            data: vec![0.0; len],
            n,
        }
    }

    /// Number of basis functions `n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Position of `(i, j, k, l)` in the flat storage.
    fn offset(&self, i: usize, j: usize, k: usize, l: usize) -> usize {
        let n = self.n;
        assert!(
            i < n && j < n && k < n && l < n,
            "EriTensor index ({i}, {j}, {k}, {l}) out of bounds for n = {n}"
        );
        ((i * n + j) * n + k) * n + l
    }

    /// The entry `(i, j, k, l)`.
    ///
    /// # Panics
    ///
    /// If any index is not smaller than [`n`](Self::n).
    #[must_use]
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        self.data[self.offset(i, j, k, l)]
    }

    /// Stores `value` at `(i, j, k, l)`.
    ///
    /// Only that entry is written: the entries related to it by the
    /// permutation symmetry of the integrals are the caller's business.
    ///
    /// # Panics
    ///
    /// If any index is not smaller than [`n`](Self::n).
    pub fn set(&mut self, i: usize, j: usize, k: usize, l: usize, value: f64) {
        let offset = self.offset(i, j, k, l);
        self.data[offset] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_filled_with_zeros() {
        let tensor = EriTensor::zeros(3);
        assert_eq!(tensor.n(), 3);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        assert_eq!(tensor.get(i, j, k, l), 0.0);
                    }
                }
            }
        }
    }

    /// Every index combination has its own entry: write a different value
    /// everywhere, then read everything back.
    #[test]
    fn every_index_combination_has_its_own_entry() {
        let n = 4;
        let label =
            |i: usize, j: usize, k: usize, l: usize| (1000 * i + 100 * j + 10 * k + l) as f64;
        let mut tensor = EriTensor::zeros(n);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        tensor.set(i, j, k, l, label(i, j, k, l));
                    }
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        assert_eq!(tensor.get(i, j, k, l), label(i, j, k, l));
                    }
                }
            }
        }
    }

    #[test]
    fn set_writes_a_single_entry() {
        let mut tensor = EriTensor::zeros(2);
        tensor.set(1, 0, 1, 1, -2.5);
        assert_eq!(tensor.get(1, 0, 1, 1), -2.5);
        assert_eq!(tensor.get(0, 1, 1, 1), 0.0);
        assert_eq!(tensor.get(1, 1, 1, 0), 0.0);
        let mut expected = EriTensor::zeros(2);
        expected.set(1, 0, 1, 1, -2.5);
        assert_eq!(tensor, expected);
    }

    #[test]
    fn an_empty_basis_gives_an_empty_tensor() {
        assert_eq!(EriTensor::zeros(0).n(), 0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn an_index_outside_the_basis_panics() {
        // (0, 0, 0, 2) would alias (0, 0, 1, 0) in the flat storage.
        let _ = EriTensor::zeros(2).get(0, 0, 0, 2);
    }

    #[test]
    #[should_panic(expected = "overflows")]
    fn an_impossible_size_is_refused() {
        let _ = EriTensor::zeros(usize::MAX);
    }
}
