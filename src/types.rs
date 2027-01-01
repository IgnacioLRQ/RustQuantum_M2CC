//! Basic types shared by the whole crate.
//!
//! No internal dependencies: every other module imports from here.

/// 3D Cartesian vector in atomic units (Bohr when it holds an atomic
/// position).
pub type Vec3 = [f64; 3];

/// Cartesian exponents `(lx, ly, lz)` of a Cartesian Gaussian function,
/// e.g. `[1, 0, 0]` = `Px`, `[2, 0, 0]` = `Dxx`, `[1, 1, 0]` = `Dxy`.
/// The sum `l = lx + ly + lz` is the total angular momentum
/// `S=0, P=1, D=2, F=3, G=4`.
pub type AngMom = [u32; 3];

/// Shell of Cartesian functions with the same `l`.
///
/// Each `Shell` groups `(l+1)(l+2)/2` Cartesian Gaussian functions with the
/// same radial part and different `(lx, ly, lz)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shell {
    S,
    P,
    D,
    F,
    G,
}

impl Shell {
    /// Standard angular-momentum letter (`'s'`, `'p'`, ...).
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::S => 's',
            Self::P => 'p',
            Self::D => 'd',
            Self::F => 'f',
            Self::G => 'g',
        }
    }

    /// Orbital quantum number `l` (`s=0`, `p=1`, ...).
    #[must_use]
    pub const fn l(self) -> u8 {
        match self {
            Self::S => 0,
            Self::P => 1,
            Self::D => 2,
            Self::F => 3,
            Self::G => 4,
        }
    }

    /// Number of Cartesian functions in this `Shell`: `(l+1)(l+2)/2`.
    /// S→1, P→3, D→6, F→10, G→15.
    #[must_use]
    pub const fn num_cartesian(self) -> usize {
        let l = self.l() as usize;
        (l + 1) * (l + 2) / 2
    }
}

// ── Vec3 helpers ─────────────────────────────────────────────────────

/// Euclidean norm `‖v‖₂`.
#[must_use]
#[inline]
pub fn norm(v: &Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Dot product `a · b`.
#[must_use]
#[inline]
pub fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product `a × b`.
#[must_use]
#[inline]
pub fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Squared Euclidean distance `‖a − b‖²`.
#[must_use]
#[inline]
pub fn dist_squared(a: &Vec3, b: &Vec3) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Euclidean distance `‖a − b‖`.
#[must_use]
#[inline]
pub fn dist(a: &Vec3, b: &Vec3) -> f64 {
    dist_squared(a, b).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_letters_and_l() {
        assert_eq!(Shell::S.letter(), 's');
        assert_eq!(Shell::P.letter(), 'p');
        assert_eq!(Shell::D.letter(), 'd');
        assert_eq!(Shell::G.l(), 4);
    }

    #[test]
    fn shell_num_cartesian() {
        assert_eq!(Shell::S.num_cartesian(), 1);
        assert_eq!(Shell::P.num_cartesian(), 3);
        assert_eq!(Shell::D.num_cartesian(), 6);
        assert_eq!(Shell::F.num_cartesian(), 10);
        assert_eq!(Shell::G.num_cartesian(), 15);
    }

    #[test]
    fn ang_mom_is_cartesian_exponents() {
        let dxy: AngMom = [1, 1, 0];
        assert_eq!(dxy[0] + dxy[1] + dxy[2], 2); // D shell
    }

    #[test]
    fn vec3_norm_basic() {
        approx::assert_abs_diff_eq!(norm(&[3.0, 4.0, 0.0]), 5.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(norm(&[0.0, 0.0, 0.0]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn vec3_dot_orthogonal() {
        approx::assert_abs_diff_eq!(
            dot(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]),
            0.0,
            epsilon = 1e-12,
        );
    }

    #[test]
    fn vec3_cross_right_hand_rule() {
        // x̂ × ŷ = ẑ
        let r = cross(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]);
        approx::assert_abs_diff_eq!(r[0], 0.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(r[1], 0.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(r[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn vec3_dist_known() {
        let a = [0.0, 0.0, 0.0];
        let b = [3.0, 4.0, 12.0];
        approx::assert_abs_diff_eq!(dist_squared(&a, &b), 169.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(dist(&a, &b), 13.0, epsilon = 1e-12);
    }
}
