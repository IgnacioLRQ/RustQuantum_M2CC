//! Physical constants and energy conversion factors.
//!
//! Source: CODATA 2022 (official NIST release). Constants marked "exact"
//! are definitions of the 2019 SI and carry no uncertainty.
//!
//! References (canonical NIST URLs):
//! - <https://physics.nist.gov/cgi-bin/cuu/Constants/>
//! - <https://physics.nist.gov/cuu/Constants/codata.pdf> (CODATA 2022)

// ── Length: Bohr ↔ Ångström ─────────────────────────────────────────

/// Bohr radius in Ångström. CODATA 2022:
/// `a₀ = 0.529 177 210 544(82) × 10⁻¹⁰ m`.
pub const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_544;

/// Inverse: `BOHR_PER_ANGSTROM = 1 / ANGSTROM_PER_BOHR ≈ 1.889 726 125 9`.
pub const BOHR_PER_ANGSTROM: f64 = 1.0 / ANGSTROM_PER_BOHR;

/// Converts a length in Ångström to Bohr.
#[must_use]
#[inline]
pub fn angstrom_to_bohr(x_angstrom: f64) -> f64 {
    x_angstrom * BOHR_PER_ANGSTROM
}

/// Converts a length in Bohr to Ångström.
#[must_use]
#[inline]
pub fn bohr_to_angstrom(x_bohr: f64) -> f64 {
    x_bohr * ANGSTROM_PER_BOHR
}

// ── Fundamental physical constants ──────────────────────────────────

/// Speed of light in vacuum `c` in m/s. Exact by SI definition.
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Planck constant `h` in J·s. Exact by the 2019 SI definition.
pub const PLANCK: f64 = 6.626_070_15e-34;

/// Reduced Planck constant `ℏ = h / (2π)` in J·s.
pub const PLANCK_REDUCED: f64 = PLANCK / (2.0 * std::f64::consts::PI);

/// Elementary charge `e` in C. Exact by the 2019 SI definition.
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Boltzmann constant `k_B` in J/K. Exact by the 2019 SI definition.
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Avogadro constant `N_A` in mol⁻¹. Exact by the 2019 SI definition.
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Electron rest mass `m_e` in kg. CODATA 2022:
/// `9.109 383 7139(28) × 10⁻³¹ kg`.
pub const ELECTRON_MASS: f64 = 9.109_383_713_9e-31;

/// Fine-structure constant `α`. CODATA 2022: `7.297 352 5643(11) × 10⁻³`.
pub const FINE_STRUCTURE: f64 = 7.297_352_564_3e-3;

// ── Energy: Hartree and conversions ─────────────────────────────────

/// Hartree energy `E_h` in J. CODATA 2022:
/// `4.359 744 7222 060(48) × 10⁻¹⁸ J`.
pub const HARTREE_J: f64 = 4.359_744_722_206_0e-18;

/// Hartree in electronvolts. CODATA 2022:
/// `27.211 386 245 981(30) eV`.
pub const HARTREE_TO_EV: f64 = 27.211_386_245_981;

/// Hartree in kilojoules per mole: `E_h · N_A / 1000`.
pub const HARTREE_TO_KJ_PER_MOL: f64 = HARTREE_J * AVOGADRO * 1.0e-3;

/// Hartree in kilocalories per mole: `E_h · N_A / 4184`
/// (1 kcal = 4184 J, thermochemical definition).
pub const HARTREE_TO_KCAL_PER_MOL: f64 = HARTREE_J * AVOGADRO / 4184.0;

/// Hartree in cm⁻¹ (spectroscopy): `E_h / (h · c · 100)`.
pub const HARTREE_TO_CM_INV: f64 = HARTREE_J / (PLANCK * SPEED_OF_LIGHT * 100.0);

// ── Conversion functions ────────────────────────────────────────────

/// Converts an energy in Hartree to electronvolts.
#[must_use]
#[inline]
pub fn hartree_to_ev(e_ha: f64) -> f64 {
    e_ha * HARTREE_TO_EV
}

/// Converts an energy in Hartree to kJ/mol.
#[must_use]
#[inline]
pub fn hartree_to_kj_per_mol(e_ha: f64) -> f64 {
    e_ha * HARTREE_TO_KJ_PER_MOL
}

/// Converts an energy in Hartree to kcal/mol.
#[must_use]
#[inline]
pub fn hartree_to_kcal_per_mol(e_ha: f64) -> f64 {
    e_ha * HARTREE_TO_KCAL_PER_MOL
}

/// Converts an energy in Hartree to millihartree (mHa).
#[must_use]
#[inline]
pub fn hartree_to_mha(e_ha: f64) -> f64 {
    e_ha * 1000.0
}

/// Converts an energy in Hartree to microhartree (µHa).
#[must_use]
#[inline]
pub fn hartree_to_uha(e_ha: f64) -> f64 {
    e_ha * 1.0e6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hartree_to_ev_known() {
        approx::assert_abs_diff_eq!(hartree_to_ev(1.0), 27.211_386_245_981, epsilon = 1e-12,);
    }

    #[test]
    fn hartree_to_kcal_per_mol_known() {
        // Commonly quoted value: 627.5094740631 kcal/mol.
        approx::assert_abs_diff_eq!(
            hartree_to_kcal_per_mol(1.0),
            627.509_474_063_1,
            epsilon = 1e-6,
        );
    }

    #[test]
    fn hartree_to_kj_per_mol_known() {
        // Commonly quoted value: 2625.499639 kJ/mol.
        approx::assert_abs_diff_eq!(
            hartree_to_kj_per_mol(1.0),
            2_625.499_639_479_8,
            epsilon = 1e-5,
        );
    }

    #[test]
    fn chemical_accuracy_in_hartree() {
        // 1 kcal/mol ≡ 1.594 mHa (chemical accuracy).
        let mha_per_kcal = 1000.0 / HARTREE_TO_KCAL_PER_MOL;
        approx::assert_abs_diff_eq!(mha_per_kcal, 1.593_601, epsilon = 1e-5);
    }

    #[test]
    fn planck_reduced_consistency() {
        // ℏ = h / (2π) ≈ 1.054 571 817 × 10⁻³⁴ J·s
        approx::assert_abs_diff_eq!(PLANCK_REDUCED, 1.054_571_817e-34, epsilon = 1e-43,);
    }

    #[test]
    fn hartree_ev_consistent_with_joule_value() {
        // E_h[eV] = E_h[J] / e, both taken from the same CODATA release.
        approx::assert_relative_eq!(
            HARTREE_J / ELEMENTARY_CHARGE,
            HARTREE_TO_EV,
            max_relative = 1e-12,
        );
    }

    // ── Length ──────────────────────────────────────────────────────

    #[test]
    fn length_round_trip_identity() {
        for &x in &[0.0_f64, 0.5, 1.0, 1.012, 0.95785, 100.0] {
            approx::assert_abs_diff_eq!(bohr_to_angstrom(angstrom_to_bohr(x)), x, epsilon = 1e-15,);
        }
    }

    #[test]
    fn length_known_h2o_oh_bond() {
        // 0.95785 Å (H₂O equilibrium r_e, Császár et al. 2005)
        // → 1.810 074 169 ... Bohr
        approx::assert_abs_diff_eq!(
            angstrom_to_bohr(0.95785),
            1.810_074_169_700_8,
            epsilon = 1e-12,
        );
    }

    #[test]
    fn one_bohr_in_angstrom() {
        approx::assert_abs_diff_eq!(bohr_to_angstrom(1.0), ANGSTROM_PER_BOHR, epsilon = 1e-15,);
    }
}
