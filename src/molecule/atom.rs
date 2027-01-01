//! Atom: atomic number `Z` plus a Cartesian position in Bohr.

use crate::QuantumError;
use crate::types::Vec3;

/// Largest supported Z (xenon), the last element of the STO-3G table.
pub const Z_MAX: u8 = 54;

/// Atom in a 3D geometry. The position is stored in **atomic units
/// (Bohr)**, not in Ångström.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atom {
    /// Atomic number `Z` (1 = H, 6 = C, 7 = N, 8 = O, ...).
    pub z: u8,
    /// Position in Bohr.
    pub position: Vec3,
}

impl Atom {
    /// Builds an atom, validating `Z` and the position.
    ///
    /// # Errors
    /// - `InvalidInput` if `z == 0`, if `z > Z_MAX` or if any coordinate is
    ///   not finite.
    pub fn new(z: u8, position: Vec3) -> Result<Self, QuantumError> {
        if z == 0 {
            return Err(QuantumError::InvalidInput(
                "Atom::new: z = 0 is not a valid atom".into(),
            ));
        }
        if z > Z_MAX {
            return Err(QuantumError::InvalidInput(format!(
                "Atom::new: z = {z} exceeds the supported maximum Z_MAX = {Z_MAX}"
            )));
        }
        if position.iter().any(|c| !c.is_finite()) {
            return Err(QuantumError::InvalidInput(format!(
                "Atom::new: non-finite position {position:?}"
            )));
        }
        Ok(Self { z, position })
    }

    /// Variant without validation, for internal use and tests where `Z` is
    /// already known to be valid.
    #[must_use]
    #[inline]
    pub const fn new_unchecked(z: u8, position: Vec3) -> Self {
        Self { z, position }
    }

    /// Element symbol ("H", "He", "Li", ...). Returns `"?"` if
    /// `z > Z_MAX` (which cannot happen after `new`).
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        symbol_from_z(self.z)
    }

    /// Alias of `self.z` for APIs that prefer a method over a field.
    #[must_use]
    #[inline]
    pub const fn atomic_number(self) -> u8 {
        self.z
    }

    /// Method access to the position.
    #[must_use]
    #[inline]
    pub const fn position(self) -> Vec3 {
        self.position
    }
}

/// Periodic table `Z → symbol` up to `Z_MAX = 54` (Xe).
#[must_use]
pub const fn symbol_from_z(z: u8) -> &'static str {
    match z {
        1 => "H",
        2 => "He",
        3 => "Li",
        4 => "Be",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        10 => "Ne",
        11 => "Na",
        12 => "Mg",
        13 => "Al",
        14 => "Si",
        15 => "P",
        16 => "S",
        17 => "Cl",
        18 => "Ar",
        19 => "K",
        20 => "Ca",
        21 => "Sc",
        22 => "Ti",
        23 => "V",
        24 => "Cr",
        25 => "Mn",
        26 => "Fe",
        27 => "Co",
        28 => "Ni",
        29 => "Cu",
        30 => "Zn",
        31 => "Ga",
        32 => "Ge",
        33 => "As",
        34 => "Se",
        35 => "Br",
        36 => "Kr",
        37 => "Rb",
        38 => "Sr",
        39 => "Y",
        40 => "Zr",
        41 => "Nb",
        42 => "Mo",
        43 => "Tc",
        44 => "Ru",
        45 => "Rh",
        46 => "Pd",
        47 => "Ag",
        48 => "Cd",
        49 => "In",
        50 => "Sn",
        51 => "Sb",
        52 => "Te",
        53 => "I",
        54 => "Xe",
        _ => "?",
    }
}

/// Inverse lookup symbol → `Z`. Case-insensitive (accepts `"h"`, `"H"`,
/// `"He"`, `"HE"`, ...), and ignores surrounding whitespace.
#[must_use]
pub fn z_from_symbol(s: &str) -> Option<u8> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Normalise: first letter upper case, the rest lower case.
    let mut chars = trimmed.chars();
    let first = chars.next()?.to_ascii_uppercase();
    let rest: String = chars.flat_map(char::to_lowercase).collect();
    let normalized = format!("{first}{rest}");
    (1..=Z_MAX).find(|&z| symbol_from_z(z) == normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_accepts_valid_z() {
        let h = Atom::new(1, [0.0, 0.0, 0.0]).unwrap();
        assert_eq!(h.z, 1);
        assert_eq!(h.symbol(), "H");
    }

    #[test]
    fn new_rejects_zero_z() {
        assert!(matches!(
            Atom::new(0, [0.0; 3]),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn new_rejects_too_large_z() {
        assert!(matches!(
            Atom::new(55, [0.0; 3]),
            Err(QuantumError::InvalidInput(_)),
        ));
    }

    #[test]
    fn new_rejects_non_finite_position() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Atom::new(1, [0.0, bad, 0.0]),
                Err(QuantumError::InvalidInput(_)),
            ));
        }
    }

    #[test]
    fn symbol_from_z_known_values() {
        assert_eq!(symbol_from_z(1), "H");
        assert_eq!(symbol_from_z(6), "C");
        assert_eq!(symbol_from_z(7), "N");
        assert_eq!(symbol_from_z(8), "O");
        assert_eq!(symbol_from_z(54), "Xe");
        assert_eq!(symbol_from_z(99), "?");
    }

    #[test]
    fn z_from_symbol_round_trip() {
        for z in 1..=Z_MAX {
            let s = symbol_from_z(z);
            assert_eq!(z_from_symbol(s), Some(z), "round trip failed for Z={z}");
        }
    }

    #[test]
    fn z_from_symbol_case_insensitive() {
        assert_eq!(z_from_symbol("h"), Some(1));
        assert_eq!(z_from_symbol("H"), Some(1));
        assert_eq!(z_from_symbol("he"), Some(2));
        assert_eq!(z_from_symbol("HE"), Some(2));
        assert_eq!(z_from_symbol(" Cl "), Some(17));
    }

    #[test]
    fn z_from_symbol_rejects_invalid() {
        assert_eq!(z_from_symbol("Xx"), None);
        assert_eq!(z_from_symbol(""), None);
        assert_eq!(z_from_symbol("   "), None);
    }
}
