//! One- and two-electron integrals over contracted Cartesian Gaussians.
//!
//! - [`overlap`]: `⟨a|b⟩`, by the Obara–Saika recurrence.
//! - [`kinetic`]: `⟨a|−½∇²|b⟩`, from overlaps with shifted angular momentum.
//! - [`nuclear_attraction`]: `⟨a|−Z/|r−C||b⟩`, by the McMurchie–Davidson
//!   scheme.
//! - [`electron_repulsion`]: `(ab|cd)`, by the McMurchie–Davidson scheme.
//! - [`SchwarzCache`] and [`EriTensor`]: screening bounds and dense storage
//!   for the electron-repulsion integrals.
//!
//! # Conventions
//!
//! - Atomic units: lengths in bohr, energies in hartree.
//! - The basis functions are real, so every integral is symmetric under the
//!   exchange of the two functions of one electron.
//! - Electron-repulsion integrals use chemists' (Mulliken) notation:
//!   `(ab|cd)` has `a` and `b` on the first electron, `c` and `d` on the
//!   second.
//! - The contraction coefficients of a [`ContractedGaussian`] are taken as
//!   they are: an integral over contracted functions is the sum of the
//!   integrals over their primitives `x^l y^m z^n exp(−α r²)`, weighted by
//!   the coefficients. [`build_basis`](crate::basis::build_basis) stores
//!   coefficients that already include the normalisation of each primitive.
//! - Cartesian functions of any angular momentum are accepted. The STO-3G
//!   basis of this crate goes up to d functions.
//!
//! # How this module is tested
//!
//! Besides closed forms and symmetries, every kind of integral is compared
//! with the numerical quadrature of its definition for functions from s to
//! f on different centres (`reference.rs`, compiled only for the tests),
//! and the Boys function with a double-double evaluation. Contracted
//! functions are checked on H₂ against the closed forms for s functions and
//! on H₂O against quadrature and against integrals published for that
//! molecule.
//!
//! [`ContractedGaussian`]: crate::basis::ContractedGaussian

mod boys;
mod eri;
mod hermite;
mod kinetic;
mod nuclear;
mod overlap;
mod product;
mod schwarz;
mod tensor;

#[cfg(test)]
mod reference;

pub use eri::electron_repulsion;
pub use kinetic::kinetic;
pub use nuclear::nuclear_attraction;
pub use overlap::overlap;
pub use schwarz::{SCHWARZ_DEFAULT_THRESHOLD, SchwarzCache};
pub use tensor::EriTensor;

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::basis::{ContractedGaussian, build_basis};
    use crate::molecule::{Atom, Molecule};
    use crate::types::{Vec3, dist_squared};

    // ------------------------------------------------------------- H₂

    /// One pair of s primitives: coefficient, exponents, centre and the
    /// factor `exp(−μ|A−B|²)` of the product theorem.
    struct SPair {
        coefficient: f64,
        p: f64,
        mu: f64,
        center: Vec3,
        k: f64,
        separation_squared: f64,
    }

    fn s_pairs(a: &ContractedGaussian, b: &ContractedGaussian) -> Vec<SPair> {
        assert_eq!(a.angular_momentum(), [0, 0, 0]);
        assert_eq!(b.angular_momentum(), [0, 0, 0]);
        let (ca, cb) = (a.center(), b.center());
        let separation_squared = dist_squared(&ca, &cb);
        let mut pairs = Vec::new();
        for pa in a.primitives() {
            for pb in b.primitives() {
                let (alpha, beta) = (pa.alpha(), pb.alpha());
                let p = alpha + beta;
                let mu = alpha * beta / p;
                pairs.push(SPair {
                    coefficient: pa.coefficient() * pb.coefficient(),
                    p,
                    mu,
                    center: std::array::from_fn(|i| (alpha * ca[i] + beta * cb[i]) / p),
                    k: (-mu * separation_squared).exp(),
                    separation_squared,
                });
            }
        }
        pairs
    }

    // Closed forms for s functions, with `F_0` from the error function of
    // `libm` (Szabo and Ostlund, *Modern Quantum Chemistry*, appendix A).

    fn overlap_s(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
        s_pairs(a, b)
            .iter()
            .map(|x| x.coefficient * (PI / x.p).powf(1.5) * x.k)
            .sum()
    }

    fn kinetic_s(a: &ContractedGaussian, b: &ContractedGaussian) -> f64 {
        s_pairs(a, b)
            .iter()
            .map(|x| {
                x.coefficient
                    * x.mu
                    * (3.0 - 2.0 * x.mu * x.separation_squared)
                    * (PI / x.p).powf(1.5)
                    * x.k
            })
            .sum()
    }

    fn nuclear_s(a: &ContractedGaussian, b: &ContractedGaussian, nucleus: &Vec3, z: f64) -> f64 {
        s_pairs(a, b)
            .iter()
            .map(|x| {
                let t = x.p * dist_squared(&x.center, nucleus);
                -z * x.coefficient * (2.0 * PI / x.p) * x.k * reference::f0(t)
            })
            .sum()
    }

    fn repulsion_s(
        a: &ContractedGaussian,
        b: &ContractedGaussian,
        c: &ContractedGaussian,
        d: &ContractedGaussian,
    ) -> f64 {
        let mut total = 0.0;
        for x in &s_pairs(a, b) {
            for y in &s_pairs(c, d) {
                let (p, q) = (x.p, y.p);
                let t = p * q / (p + q) * dist_squared(&x.center, &y.center);
                total += x.coefficient * y.coefficient * 2.0 * PI.powf(2.5)
                    / (p * q * (p + q).sqrt())
                    * x.k
                    * y.k
                    * reference::f0(t);
            }
        }
        total
    }

    fn hydrogen_molecule(distance: f64) -> (Vec<Atom>, Vec<ContractedGaussian>) {
        let atoms = vec![
            Atom::new_unchecked(1, [0.0, 0.0, 0.0]),
            Atom::new_unchecked(1, [0.0, 0.0, distance]),
        ];
        let basis = build_basis(&atoms).expect("hydrogen is in the table");
        (atoms, basis)
    }

    /// Every integral of H₂ in STO-3G, at bond lengths from 0.5 to 12 bohr,
    /// against the closed forms for contracted s functions.
    #[test]
    fn hydrogen_molecule_matches_the_closed_forms() {
        for distance in [0.5, 1.4, 2.8, 6.0, 12.0] {
            let (atoms, basis) = hydrogen_molecule(distance);
            assert_eq!(basis.len(), 2);
            for a in &basis {
                for b in &basis {
                    approx::assert_relative_eq!(
                        overlap(a, b),
                        overlap_s(a, b),
                        max_relative = 1e-13
                    );
                    approx::assert_relative_eq!(
                        kinetic(a, b),
                        kinetic_s(a, b),
                        max_relative = 1e-13
                    );
                    for atom in &atoms {
                        let nucleus = atom.position();
                        approx::assert_relative_eq!(
                            nuclear_attraction(a, b, &nucleus, 1.0),
                            nuclear_s(a, b, &nucleus, 1.0),
                            max_relative = 1e-13
                        );
                    }
                    for c in &basis {
                        for d in &basis {
                            approx::assert_relative_eq!(
                                electron_repulsion(a, b, c, d),
                                repulsion_s(a, b, c, d),
                                max_relative = 1e-13
                            );
                        }
                    }
                }
            }
        }
    }

    /// The integrals of H₂ at 1.4 bohr as printed, to four decimals, in
    /// Szabo and Ostlund, *Modern Quantum Chemistry*, section 3.5.2.
    ///
    /// The values were typed by hand from memory of the book, not copied
    /// from it: their agreement with the computed integrals is the only
    /// check they have had.
    #[test]
    fn hydrogen_molecule_reproduces_the_textbook_values() {
        let (atoms, basis) = hydrogen_molecule(1.4);
        let (f1, f2) = (&basis[0], &basis[1]);
        let first_nucleus = atoms[0].position();
        let values = [
            (overlap(f1, f2), 0.6593),
            (kinetic(f1, f1), 0.7600),
            (kinetic(f1, f2), 0.2365),
            (nuclear_attraction(f1, f1, &first_nucleus, 1.0), -1.2266),
            (nuclear_attraction(f1, f2, &first_nucleus, 1.0), -0.5974),
            (nuclear_attraction(f2, f2, &first_nucleus, 1.0), -0.6538),
            (electron_repulsion(f1, f1, f1, f1), 0.7746),
            (electron_repulsion(f1, f1, f2, f2), 0.5697),
            (electron_repulsion(f2, f1, f1, f1), 0.4441),
            (electron_repulsion(f2, f1, f2, f1), 0.2970),
        ];
        for (computed, printed) in values {
            approx::assert_abs_diff_eq!(computed, printed, epsilon = 5.0e-5);
        }
    }

    // ------------------------------------------------------------- H₂O

    /// Water at the geometry of the Crawford group's programming projects
    /// (project 3, `h2o/STO-3G/geom.dat`), in bohr.
    fn water() -> (Vec<Atom>, Vec<ContractedGaussian>) {
        let atoms = vec![
            Atom::new_unchecked(8, [0.0, -0.143_225_816_552, 0.0]),
            Atom::new_unchecked(1, [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            Atom::new_unchecked(1, [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ];
        let basis = build_basis(&atoms).expect("H and O are in the table");
        (atoms, basis)
    }

    /// Sum of the attraction to every nucleus.
    fn nuclear_attraction_total(
        atoms: &[Atom],
        a: &ContractedGaussian,
        b: &ContractedGaussian,
    ) -> f64 {
        atoms
            .iter()
            .map(|atom| nuclear_attraction(a, b, &atom.position(), f64::from(atom.atomic_number())))
            .sum()
    }

    /// The one-electron matrices of water, contracted s and p functions
    /// with exponents from 0.17 to 131, against quadrature.
    #[test]
    fn water_one_electron_integrals_agree_with_quadrature() {
        let (atoms, basis) = water();
        for a in &basis {
            for b in &basis {
                let expected = reference::overlap(a, b);
                approx::assert_abs_diff_eq!(
                    overlap(a, b),
                    expected,
                    epsilon = 1e-13 * (1.0 + expected.abs())
                );
                let expected = reference::kinetic(a, b);
                approx::assert_abs_diff_eq!(
                    kinetic(a, b),
                    expected,
                    epsilon = 1e-13 * (1.0 + expected.abs())
                );
                for atom in &atoms {
                    let (nucleus, charge) = (atom.position(), f64::from(atom.atomic_number()));
                    let expected = reference::nuclear_attraction(a, b, &nucleus, charge);
                    approx::assert_abs_diff_eq!(
                        nuclear_attraction(a, b, &nucleus, charge),
                        expected,
                        epsilon = 1e-13 * (1.0 + expected.abs())
                    );
                }
            }
        }
    }

    /// Whether a computed water integral agrees with a published one.
    ///
    /// The published integrals agree with this module to about seven
    /// significant figures: the largest relative deviation, 2.2e-7, is in
    /// the kinetic energy of the oxygen 1s function. The integrals above are
    /// good to many more digits, so the difference is put down to the
    /// STO-3G table of the program that produced the published ones, which
    /// could not be checked.
    fn agrees_with_published(computed: f64, published: f64) -> bool {
        (computed - published).abs() <= 1e-6 * published.abs().max(1.0)
    }

    /// A sample of the integrals that accompany project 3 of the Crawford
    /// group's programming projects
    /// (<https://github.com/CrawfordGroup/ProgrammingProjects>), files
    /// `enuc.dat`, `s.dat`, `t.dat`, `v.dat` and `eri.dat` for H₂O in STO-3G.
    ///
    /// The indices are one-based in the order O 1s, O 2s, O 2p_x, O 2p_y,
    /// O 2p_z, H 1s, H 1s, as in those files.
    /// `water_matches_every_published_integral` compares all of them.
    #[test]
    #[allow(clippy::excessive_precision)] // the published digits, as printed
    fn water_matches_a_sample_of_published_integrals() {
        let (atoms, basis) = water();
        assert_eq!(basis.len(), 7);
        let f = |i: usize| &basis[i - 1];

        let nuclear_repulsion = Molecule::new(atoms.clone())
            .expect("valid geometry")
            .nuclear_repulsion()
            .expect("distinct nuclei");
        approx::assert_relative_eq!(
            nuclear_repulsion,
            8.002_367_061_810_450,
            max_relative = 1e-12
        );

        let overlaps = [
            (2, 1, 0.236_703_936_510_848),
            (6, 2, 0.386_138_840_478_249),
            (6, 3, 0.268_438_243_716_457),
            (7, 3, -0.268_438_243_716_457),
            (7, 6, 0.181_759_886_298_063),
        ];
        for (i, j, published) in overlaps {
            let computed = overlap(f(i), f(j));
            assert!(
                agrees_with_published(computed, published),
                "S({i},{j}) = {computed}"
            );
        }

        let kinetic_energies = [
            (1, 1, 29.003_199_945_539_588),
            (2, 1, -0.168_010_939_316_492),
            (3, 3, 2.528_731_198_194_763),
            (6, 3, 0.147_090_913_304_052),
            (7, 6, -0.003_979_868_621_841),
        ];
        for (i, j, published) in kinetic_energies {
            let computed = kinetic(f(i), f(j));
            assert!(
                agrees_with_published(computed, published),
                "T({i},{j}) = {computed}"
            );
        }

        let attractions = [
            (1, 1, -61.580_595_358_149_914),
            (4, 2, -0.176_890_246_723_779),
            (5, 5, -9.875_876_065_926_128),
            (6, 4, -1.471_788_274_313_766),
            (7, 7, -5.300_202_953_839_793),
        ];
        for (i, j, published) in attractions {
            let computed = nuclear_attraction_total(&atoms, f(i), f(j));
            assert!(
                agrees_with_published(computed, published),
                "V({i},{j}) = {computed}"
            );
        }

        let repulsions = [
            (1, 1, 1, 1, 4.785_065_404_705_506),
            (3, 3, 3, 3, 0.880_159_093_375_046),
            (4, 4, 3, 3, 0.785_270_203_138_277),
            (4, 3, 4, 3, 0.047_444_445_118_384),
            (7, 7, 6, 6, 0.302_537_910_673_863),
            (7, 6, 7, 6, 0.017_861_326_916_860),
            (7, 7, 7, 3, -0.206_690_042_488_560),
        ];
        for (i, j, k, l, published) in repulsions {
            let computed = electron_repulsion(f(i), f(j), f(k), f(l));
            assert!(
                agrees_with_published(computed, published),
                "({i}{j}|{k}{l}) = {computed}"
            );
        }
    }

    /// Reads lines of the form `index … index value`.
    fn read_indexed(path: &std::path::Path, indices: usize) -> Vec<(Vec<usize>, f64)> {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let fields: Vec<&str> = line.split_whitespace().collect();
                assert_eq!(fields.len(), indices + 1, "unexpected line: {line}");
                let index = fields[..indices]
                    .iter()
                    .map(|field| field.parse().expect("an index"))
                    .collect();
                (index, fields[indices].parse().expect("a number"))
            })
            .collect()
    }

    /// Compares every integral of the published files, not just a sample.
    ///
    /// The files are not redistributed with this crate. Download `s.dat`,
    /// `t.dat`, `v.dat` and `eri.dat` from the directory
    /// `Project%2303/input/h2o/STO-3G` of
    /// <https://github.com/CrawfordGroup/ProgrammingProjects> and run
    ///
    /// ```text
    /// CRAWFORD_H2O_STO3G=/path/to/that/directory cargo test -- --ignored water_matches_every
    /// ```
    #[test]
    #[ignore = "needs the reference files; see the comment above the test"]
    fn water_matches_every_published_integral() {
        type OneElectron<'a> = &'a dyn Fn(&ContractedGaussian, &ContractedGaussian) -> f64;

        let directory = std::env::var("CRAWFORD_H2O_STO3G")
            .expect("set CRAWFORD_H2O_STO3G to the directory with s.dat, t.dat, v.dat and eri.dat");
        let directory = std::path::Path::new(&directory);
        let (atoms, basis) = water();
        let f = |i: usize| &basis[i - 1];

        let attraction =
            |a: &ContractedGaussian, b: &ContractedGaussian| nuclear_attraction_total(&atoms, a, b);
        let one_electron: [(&str, OneElectron); 3] = [
            ("s.dat", &overlap),
            ("t.dat", &kinetic),
            ("v.dat", &attraction),
        ];
        for (file, integral) in one_electron {
            let entries = read_indexed(&directory.join(file), 2);
            assert_eq!(entries.len(), 28, "{file}");
            for (index, published) in entries {
                let computed = integral(f(index[0]), f(index[1]));
                assert!(
                    agrees_with_published(computed, published),
                    "{file} {index:?}: {computed} against {published}"
                );
            }
        }

        // The file lists the non-zero integrals among the 406 that are
        // distinct under the permutation symmetry; the rest must vanish.
        let listed = read_indexed(&directory.join("eri.dat"), 4);
        assert_eq!(listed.len(), 228);
        let (mut compared, mut found) = (0, 0);
        for i in 1..=7 {
            for j in 1..=i {
                for k in 1..=i {
                    for l in 1..=(if k == i { j } else { k }) {
                        let entry = listed.iter().find(|(index, _)| index[..] == [i, j, k, l]);
                        found += usize::from(entry.is_some());
                        let published = entry.map_or(0.0, |&(_, value)| value);
                        let computed = electron_repulsion(f(i), f(j), f(k), f(l));
                        assert!(
                            agrees_with_published(computed, published),
                            "({i}{j}|{k}{l}): {computed} against {published}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 406);
        assert_eq!(found, listed.len(), "an entry of eri.dat was not used");
    }
}
