//! Nuclear repulsion `E_nuc = Σ_{i<j} Z_i · Z_j / |R_i − R_j|` (Bohr).

use super::molecule::Molecule;
use crate::QuantumError;
use crate::types::dist;

impl Molecule {
    /// Nuclear repulsion energy in Hartree (positions are taken in Bohr).
    ///
    /// `E_nuc = Σ_{i<j} (Z_i · Z_j) / R_ij`
    ///
    /// # Errors
    /// - `InvalidInput` if two atoms coincide (`R_ij = 0`) or their distance
    ///   is not a number. `Molecule::new` already rules both out; the guard
    ///   is a safety net for molecules built with `new_unchecked`.
    pub fn nuclear_repulsion(&self) -> Result<f64, QuantumError> {
        let atoms = self.atoms();
        let n = atoms.len();
        let mut e_nuc = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let r_ij = dist(&atoms[i].position, &atoms[j].position);
                if r_ij.is_nan() || r_ij <= 0.0 {
                    return Err(QuantumError::InvalidInput(format!(
                        "nuclear_repulsion: atoms {i} and {j} coincide"
                    )));
                }
                e_nuc += f64::from(atoms[i].z) * f64::from(atoms[j].z) / r_ij;
            }
        }
        Ok(e_nuc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::atom::Atom;

    #[test]
    fn h2_at_1p4_bohr() {
        // H₂ at R = 1.4 Bohr → E_nuc = 1·1/1.4 = 0.7142857... Ha.
        let mol = Molecule::new(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 1.4]),
        ])
        .unwrap();
        let e_nuc = mol.nuclear_repulsion().unwrap();
        approx::assert_abs_diff_eq!(e_nuc, 1.0 / 1.4, epsilon = 1e-12);
    }

    #[test]
    fn linear_h3_three_pairs() {
        // Three H atoms in a line, 1 Bohr apart: pairs (0-1, 0-2, 1-2)
        // = 1/1 + 1/2 + 1/1 = 2.5
        let mol = Molecule::new(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 1.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 2.0]),
        ])
        .unwrap();
        let e_nuc = mol.nuclear_repulsion().unwrap();
        approx::assert_abs_diff_eq!(e_nuc, 1.0 + 0.5 + 1.0, epsilon = 1e-12);
    }

    #[test]
    fn single_atom_zero_repulsion() {
        let mol = Molecule::new(vec![Atom::new_unchecked(1, [0.0, 0.0, 0.0])]).unwrap();
        approx::assert_abs_diff_eq!(mol.nuclear_repulsion().unwrap(), 0.0, epsilon = 1e-15);
    }

    #[test]
    fn coincident_atoms_rejected() {
        let mol = Molecule::new_unchecked(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
        ]);
        assert!(matches!(
            mol.nuclear_repulsion(),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn nan_position_rejected() {
        let mol = Molecule::new_unchecked(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, f64::NAN]),
        ]);
        assert!(matches!(
            mol.nuclear_repulsion(),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn nuclear_repulsion_grows_with_z() {
        // Same R, different Z: E_nuc ∝ Z₁·Z₂.
        let r = 2.0;
        let mol_hh = Molecule::new(vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, r]),
        ])
        .unwrap();
        let mol_ch = Molecule::new(vec![
            Atom::new_unchecked(6, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, r]),
        ])
        .unwrap();
        approx::assert_abs_diff_eq!(
            mol_hh.nuclear_repulsion().unwrap(),
            1.0 / r,
            epsilon = 1e-12
        );
        approx::assert_abs_diff_eq!(
            mol_ch.nuclear_repulsion().unwrap(),
            6.0 / r,
            epsilon = 1e-12
        );
    }
}
