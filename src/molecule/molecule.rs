//! Molecule: a validated list of atoms.

use super::atom::Atom;
use crate::QuantumError;

/// Molecule as a set of atoms in a 3D geometry (positions in Bohr).
///
/// Charge and spin multiplicity are not stored here; they are passed to the
/// methods that need them (see `num_alpha_beta`).
#[derive(Debug, Clone, PartialEq)]
pub struct Molecule {
    atoms: Vec<Atom>,
}

impl Molecule {
    /// Builds a molecule from a list of atoms.
    ///
    /// # Errors
    /// - `InvalidInput` if the list is empty.
    /// - `InvalidInput` if any atom has a non-finite coordinate.
    /// - `InvalidInput` if two atoms are closer than `1e-6` Bohr (almost
    ///   certainly an input mistake).
    pub fn new(atoms: Vec<Atom>) -> Result<Self, QuantumError> {
        if atoms.is_empty() {
            return Err(QuantumError::InvalidInput(
                "Molecule::new: empty atom list".into(),
            ));
        }

        // Checked here as well as in `Atom::new`, because atoms built with
        // `Atom::new_unchecked` skip that validation, and a NaN coordinate
        // would otherwise pass the distance test below (NaN < x is false).
        for (i, atom) in atoms.iter().enumerate() {
            if atom.position.iter().any(|c| !c.is_finite()) {
                return Err(QuantumError::InvalidInput(format!(
                    "Molecule::new: atom {i} has a non-finite position {:?}",
                    atom.position
                )));
            }
        }

        const MIN_INTERATOMIC_DIST_BOHR: f64 = 1.0e-6;
        for i in 0..atoms.len() {
            for j in (i + 1)..atoms.len() {
                let d = crate::types::dist(&atoms[i].position, &atoms[j].position);
                if d < MIN_INTERATOMIC_DIST_BOHR {
                    return Err(QuantumError::InvalidInput(format!(
                        "Molecule::new: atoms {i} and {j} are too close \
                         (d = {d:.3e} Bohr < {MIN_INTERATOMIC_DIST_BOHR:.0e} Bohr)"
                    )));
                }
            }
        }
        Ok(Self { atoms })
    }

    /// Constructor without validation (hot paths and tests).
    #[must_use]
    #[inline]
    pub fn new_unchecked(atoms: Vec<Atom>) -> Self {
        Self { atoms }
    }

    /// Read-only access to the atoms.
    #[must_use]
    #[inline]
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// Number of atoms.
    #[must_use]
    #[inline]
    pub fn num_atoms(&self) -> usize {
        self.atoms.len()
    }
}

/// Convenience constructor for H₂ with interatomic distance `r` (Bohr).
#[must_use]
pub fn hydrogen_molecule(r_bohr: f64) -> Molecule {
    Molecule {
        atoms: vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, r_bohr]),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_atoms_rejected() {
        assert!(matches!(
            Molecule::new(Vec::new()),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn duplicate_atoms_rejected() {
        let atoms = vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
        ];
        assert!(matches!(
            Molecule::new(atoms),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn non_finite_position_rejected() {
        let atoms = vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, f64::NAN, 1.4]),
        ];
        assert!(matches!(
            Molecule::new(atoms),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn h2_constructor() {
        let mol = hydrogen_molecule(1.4);
        assert_eq!(mol.num_atoms(), 2);
        assert_eq!(mol.atoms()[0].z, 1);
        assert_eq!(mol.atoms()[1].position[2], 1.4);
    }

    #[test]
    fn water_geometry() {
        // H₂O in Bohr: a simple validation example.
        let mol = Molecule::new(vec![
            Atom::new(8, [0.0, 0.0, 0.0]).unwrap(),
            Atom::new(1, [1.43, 0.0, -1.11]).unwrap(),
            Atom::new(1, [-1.43, 0.0, -1.11]).unwrap(),
        ])
        .unwrap();
        assert_eq!(mol.num_atoms(), 3);
        assert_eq!(mol.atoms()[0].symbol(), "O");
    }
}
