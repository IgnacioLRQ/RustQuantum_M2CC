//! Electron counts of a molecule.

use super::molecule::Molecule;

impl Molecule {
    /// Total number of electrons of the **neutral** molecule:
    /// `n_elec = Σ Z_i`.
    #[must_use]
    pub fn num_electrons(&self) -> u32 {
        self.atoms().iter().map(|a| u32::from(a.z)).sum()
    }

    /// Number of α and β electrons for a given charge and multiplicity.
    ///
    /// - `charge`: total charge (0 = neutral, +1 = cation, -1 = anion).
    /// - `multiplicity`: 2S+1 (1 = singlet, 2 = doublet, 3 = triplet, …).
    ///
    /// Returns `None` if the combination is physically impossible (negative
    /// electron count, incompatible spin parity).
    #[must_use]
    pub fn num_alpha_beta(&self, charge: i32, multiplicity: u32) -> Option<(u32, u32)> {
        let n_total = self.num_electrons() as i64 - i64::from(charge);
        if n_total < 0 {
            return None;
        }
        let n_total = n_total as u32;
        if multiplicity == 0 {
            return None;
        }
        let two_s = multiplicity - 1; // 2S = multiplicity - 1
        // n_alpha - n_beta = 2S, n_alpha + n_beta = n_total.
        // → n_alpha = (n_total + 2S) / 2, n_beta = n_total - n_alpha.
        if n_total < two_s {
            return None;
        }
        let sum = n_total + two_s;
        if sum % 2 != 0 {
            // Incompatible parity (e.g. odd n_total with a singlet).
            return None;
        }
        let n_alpha = sum / 2;
        let n_beta = n_total - n_alpha;
        Some((n_alpha, n_beta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::atom::Atom;

    fn h2() -> Molecule {
        Molecule::new(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 1.4]),
        ])
        .unwrap()
    }

    fn water() -> Molecule {
        Molecule::new(vec![
            Atom::new_unchecked(8, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [1.43, 0.0, -1.11]),
            Atom::new_unchecked(1, [-1.43, 0.0, -1.11]),
        ])
        .unwrap()
    }

    #[test]
    fn h2_has_2_electrons() {
        assert_eq!(h2().num_electrons(), 2);
    }

    #[test]
    fn water_has_10_electrons() {
        assert_eq!(water().num_electrons(), 10);
    }

    #[test]
    fn water_neutral_singlet_is_5_5() {
        assert_eq!(water().num_alpha_beta(0, 1), Some((5, 5)));
    }

    #[test]
    fn hydrogen_atom_doublet_is_1_0() {
        let h = Molecule::new(vec![Atom::new_unchecked(1, [0.0, 0.0, 0.0])]).unwrap();
        assert_eq!(h.num_alpha_beta(0, 2), Some((1, 0)));
    }

    #[test]
    fn h2_triplet_is_2_0() {
        assert_eq!(h2().num_alpha_beta(0, 3), Some((2, 0)));
    }

    #[test]
    fn h2_dianion_singlet_is_2_2() {
        // H₂²⁻ singlet: 4 electrons.
        assert_eq!(h2().num_alpha_beta(-2, 1), Some((2, 2)));
    }

    #[test]
    fn multiplicity_zero_rejected() {
        assert_eq!(h2().num_alpha_beta(0, 0), None);
    }

    #[test]
    fn multiplicity_above_electron_count_rejected() {
        // Two electrons cannot form a quintet (2S = 4).
        assert_eq!(h2().num_alpha_beta(0, 5), None);
    }

    #[test]
    fn cation_water() {
        // H₂O⁺ doublet → 9 electrons, (5α, 4β).
        assert_eq!(water().num_alpha_beta(1, 2), Some((5, 4)));
    }

    #[test]
    fn impossible_negative_electrons() {
        // H₂ with charge +5 → -3 electrons.
        assert_eq!(h2().num_alpha_beta(5, 1), None);
    }

    #[test]
    fn impossible_parity() {
        // Two electrons with a doublet (2S = 1): the sum is odd.
        assert_eq!(h2().num_alpha_beta(0, 2), None);
    }
}
