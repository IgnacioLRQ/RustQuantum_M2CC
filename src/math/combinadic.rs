//! Combinadic indexing of fixed-size subsets.
//!
//! Establishes a bijection between `[0, C(norb, nelec))` and the bitstrings
//! of `norb` bits with exactly `nelec` ones. Used by restricted FCI and by
//! determinant iterators.

use super::binomial::binomial;
use crate::QuantumError;

/// Precomputed table for fast `rank ↔ bitstring` conversion.
#[derive(Debug, Clone)]
pub struct CombinadicTable {
    /// Number of orbitals (bits of the bitstring).
    pub norb: usize,
    /// Number of electrons (bits set to 1).
    pub nelec: usize,
    /// Dimension `C(norb, nelec)`.
    pub dim: usize,
    /// `binom[i][j] = C(i, j)` for `0 ≤ i ≤ norb`, `0 ≤ j ≤ nelec`.
    binom: Vec<Vec<u64>>,
}

impl CombinadicTable {
    /// Builds the table.
    ///
    /// # Errors
    /// - `InvalidInput` if `nelec > norb` or if `norb > 32` (internal bound
    ///   that keeps `dim` and the bitstrings comfortably inside `u64`).
    pub fn new(norb: usize, nelec: usize) -> Result<Self, QuantumError> {
        if nelec > norb {
            return Err(QuantumError::InvalidInput(format!(
                "CombinadicTable::new: nelec ({nelec}) > norb ({norb})"
            )));
        }
        if norb > 32 {
            return Err(QuantumError::InvalidInput(format!(
                "CombinadicTable::new: norb ({norb}) > 32 is not supported"
            )));
        }
        let mut binom = vec![vec![0_u64; nelec + 1]; norb + 1];
        for (i, row) in binom.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate().take(nelec.min(i) + 1) {
                *entry = binomial(i, j);
            }
        }
        let dim = binomial(norb, nelec) as usize;
        Ok(Self {
            norb,
            nelec,
            dim,
            binom,
        })
    }

    /// `unrank(idx) → bitstring`: given an index in `[0, dim)`, returns the
    /// corresponding bitstring with `nelec` ones.
    ///
    /// Classic combinadic construction: for each bit from the highest to
    /// the lowest, decide whether it is set from the remaining value of
    /// `idx`.
    #[must_use]
    pub fn unrank(&self, mut idx: usize) -> u64 {
        debug_assert!(idx < self.dim);
        let mut bits: u64 = 0;
        let mut k = self.nelec;
        // Walk the orbitals from the highest index to the lowest.
        for i in (0..self.norb).rev() {
            if k == 0 {
                break;
            }
            let c = self.binom[i][k] as usize;
            if idx >= c {
                // Bit i = 1
                bits |= 1_u64 << i;
                idx -= c;
                k -= 1;
            }
        }
        bits
    }

    /// `rank(bitstring) → idx`: inverse of `unrank`. Assumes the bitstring
    /// has exactly `nelec` bits set, all within the first `norb` bits.
    #[must_use]
    pub fn rank(&self, bits: u64) -> usize {
        debug_assert!(bits.count_ones() as usize == self.nelec);
        debug_assert!(bits >> self.norb == 0);
        let mut idx = 0_usize;
        let mut k = self.nelec;
        for i in (0..self.norb).rev() {
            if k == 0 {
                break;
            }
            if (bits >> i) & 1 == 1 {
                idx += self.binom[i][k] as usize;
                k -= 1;
            }
        }
        idx
    }
}

/// Iterator over every bitstring of `norb` bits with `nelec` ones, in
/// combinadic order (`unrank(0), unrank(1), ..., unrank(dim-1)`).
pub struct CombinadicIter<'a> {
    table: &'a CombinadicTable,
    next_idx: usize,
}

impl<'a> CombinadicIter<'a> {
    #[must_use]
    pub fn new(table: &'a CombinadicTable) -> Self {
        Self { table, next_idx: 0 }
    }
}

impl Iterator for CombinadicIter<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        if self.next_idx >= self.table.dim {
            return None;
        }
        let bits = self.table.unrank(self.next_idx);
        self.next_idx += 1;
        Some(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dim_equals_binomial() {
        let t = CombinadicTable::new(7, 4).unwrap();
        assert_eq!(t.dim, 35);
        assert_eq!(t.norb, 7);
        assert_eq!(t.nelec, 4);
    }

    #[test]
    fn rejects_too_many_electrons() {
        assert!(matches!(
            CombinadicTable::new(3, 5),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn rejects_norb_above_32() {
        assert!(matches!(
            CombinadicTable::new(33, 5),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn unrank_rank_round_trip() {
        for &(norb, nelec) in &[(4, 2), (6, 3), (7, 4), (8, 4), (10, 5)] {
            let t = CombinadicTable::new(norb, nelec).unwrap();
            for idx in 0..t.dim {
                let bits = t.unrank(idx);
                assert_eq!(bits.count_ones() as usize, nelec);
                assert_eq!(t.rank(bits), idx);
            }
        }
    }

    #[test]
    fn edge_cases_zero_and_full_occupation() {
        for &(norb, nelec) in &[(5, 0), (5, 5), (0, 0)] {
            let t = CombinadicTable::new(norb, nelec).unwrap();
            assert_eq!(t.dim, 1);
            let bits = t.unrank(0);
            assert_eq!(bits.count_ones() as usize, nelec);
            assert_eq!(t.rank(bits), 0);
        }
    }

    #[test]
    fn iter_visits_each_bitstring_once() {
        let t = CombinadicTable::new(5, 3).unwrap();
        let mut visited: Vec<u64> = CombinadicIter::new(&t).collect();
        assert_eq!(visited.len(), t.dim);
        // All distinct
        let len_before = visited.len();
        visited.sort_unstable();
        visited.dedup();
        assert_eq!(visited.len(), len_before);
        // All with nelec = 3 bits set
        for b in &visited {
            assert_eq!(b.count_ones(), 3);
        }
    }

    #[test]
    fn unrank_zero_is_lowest_bitstring() {
        // The lowest-ranked bitstring has the `nelec` least significant
        // bits set.
        let t = CombinadicTable::new(7, 4).unwrap();
        let bits = t.unrank(0);
        assert_eq!(bits, 0b0001111);
    }

    #[test]
    fn unrank_last_is_highest_bitstring() {
        // The highest-ranked one has the `nelec` most significant bits set.
        let t = CombinadicTable::new(7, 4).unwrap();
        let bits = t.unrank(t.dim - 1);
        assert_eq!(bits, 0b1111000);
    }
}
