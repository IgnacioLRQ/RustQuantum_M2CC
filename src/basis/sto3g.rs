//! STO-3G minimal basis set for `Z = 1` (H) to `Z = 54` (Xe).
//!
//! Every atomic orbital is a contraction of three Gaussian primitives. The
//! s and p functions of a shell share their exponents ("sp shells"); from
//! Ga onwards the 3d functions share them with 3s and 3p, and from In
//! onwards the 4d functions share them with 4s and 4p.
//!
//! d shells are built with the six Cartesian components
//! `xx, xy, xz, yy, yz, zz`. Programs that use five spherical d functions
//! span a smaller space, so for molecules with `Z ≥ 21` atoms compare total
//! energies only with programs configured for Cartesian d functions.
//!
//! # Provenance of the data
//!
//! Exponents and contraction coefficients are those of the STO-3G entry of
//! the Basis Set Exchange (<https://www.basissetexchange.org>), version 1
//! of the entry, which the Basis Set Exchange describes as "Data from
//! Gaussian09".
//!
//! On 2027-01-01 the table below was compared with the NWChem-format export
//! of that entry: the 1974 numbers that make up the 254 shells of the 54
//! elements are identical. The ignored test
//! `table_matches_basis_set_exchange_export` repeats the comparison on a
//! freshly downloaded file:
//!
//! ```text
//! curl -o /tmp/sto-3g.nwchem https://www.basissetexchange.org/api/basis/sto-3g/format/nwchem/
//! STO3G_NWCHEM=/tmp/sto-3g.nwchem cargo test -- --ignored table_matches
//! ```
//!
//! # References
//!
//! The basis set, with the elements each reference is cited for:
//!
//! 1. W. J. Hehre, R. F. Stewart, J. A. Pople, *J. Chem. Phys.* **51**, 2657
//!    (1969), doi:10.1063/1.1672392. H–Ne.
//! 2. W. J. Hehre, R. Ditchfield, R. F. Stewart, J. A. Pople,
//!    *J. Chem. Phys.* **52**, 2769 (1970), doi:10.1063/1.1673374.
//!    He–B, Ne and Na–Ar.
//! 3. W. J. Pietro, B. A. Levi, W. J. Hehre, R. F. Stewart, *Inorg. Chem.*
//!    **19**, 2225 (1980), doi:10.1021/ic50210a005. K, Ca and Ga–Kr.
//! 4. W. J. Pietro, E. S. Blurock, R. F. Hout, W. J. Hehre, D. J. DeFrees,
//!    R. F. Stewart, *Inorg. Chem.* **20**, 3650 (1981),
//!    doi:10.1021/ic50225a013. Rb, Sr and In–Xe.
//! 5. W. J. Pietro, W. J. Hehre, *J. Comput. Chem.* **4**, 241 (1983),
//!    doi:10.1002/jcc.540040215. Sc–Zn and Y–Cd.
//!
//! The Basis Set Exchange:
//!
//! - B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson, T. L. Windus,
//!   *J. Chem. Inf. Model.* **59**, 4814 (2019),
//!   doi:10.1021/acs.jcim.9b00725.
//! - D. Feller, *J. Comput. Chem.* **17**, 1571 (1996).
//! - K. L. Schuchardt, B. T. Didier, T. Elsethagen, L. Sun, V. Gurumoorthi,
//!   J. Chase, J. Li, T. L. Windus, *J. Chem. Inf. Model.* **47**, 1045
//!   (2007), doi:10.1021/ci600510j.

use super::builders::make_functions;
use super::gaussian::ContractedGaussian;
use crate::QuantumError;
use crate::molecule::Atom;

/// Exponents or contraction coefficients of one shell: STO-3G contracts
/// three primitives.
type Triple = [f64; 3];

// ── Contraction coefficients (the same for every element) ────────────
//
// A primed shell (3sp', 4sp') is the sp shell of the elements that also have
// a d shell with the same principal quantum number.

/// s coefficients of the 1s shell.
const COEFF_1S_S: Triple = [0.154_328_967_3, 0.535_328_142_3, 0.444_634_542_2];

/// s coefficients of the 2sp shell.
const COEFF_2SP_S: Triple = [-0.099_967_229_19, 0.399_512_826_1, 0.700_115_468_9];
/// p coefficients of the 2sp shell.
const COEFF_2SP_P: Triple = [0.155_916_275_0, 0.607_683_718_6, 0.391_957_393_1];

/// s coefficients of the 3sp shell (Na–Ca).
const COEFF_3SP_S: Triple = [-0.219_620_369_0, 0.225_595_433_6, 0.900_398_426_0];
/// p coefficients of the 3sp shell (Na–Ca).
const COEFF_3SP_P: Triple = [0.010_587_604_29, 0.595_167_005_3, 0.462_001_012_0];

/// s coefficients of the 3sp' shell (Sc–Xe).
const COEFF_3SP_S_PRIME: Triple = [-0.227_763_502_3, 0.217_543_604_4, 0.916_676_961_1];
/// p coefficients of the 3sp' shell (Sc–Xe).
const COEFF_3SP_P_PRIME: Triple = [0.004_951_511_155, 0.577_766_469_1, 0.484_646_036_6];

/// d coefficients of the 3d shell (Sc–Xe).
const COEFF_3D_D: Triple = [0.219_767_950_8, 0.655_547_362_7, 0.286_573_259_0];

/// s coefficients of the 4sp shell (K–Sr).
const COEFF_4SP_S: Triple = [-0.308_844_121_4, 0.019_606_411_65, 1.131_034_442];
/// p coefficients of the 4sp shell (K–Sr).
const COEFF_4SP_P: Triple = [-0.121_546_860_0, 0.571_522_760_4, 0.549_894_947_1];

/// s coefficients of the 4sp' shell (Y–Xe).
const COEFF_4SP_S_PRIME: Triple = [-0.330_610_062_6, 0.057_610_953_38, 1.115_578_745];
/// p coefficients of the 4sp' shell (Y–Xe).
const COEFF_4SP_P_PRIME: Triple = [-0.128_392_763_4, 0.585_204_764_1, 0.543_944_204_0];

/// d coefficients of the 4d shell (Y–Xe).
const COEFF_4D_D: Triple = [0.125_066_213_8, 0.668_678_557_7, 0.305_246_824_5];

/// s coefficients of the 5sp shell (Rb–Xe).
const COEFF_5SP_S: Triple = [-0.384_264_260_8, -0.197_256_743_8, 1.375_495_512];
/// p coefficients of the 5sp shell (Rb–Xe).
const COEFF_5SP_P: Triple = [-0.348_169_152_6, 0.629_032_369_0, 0.666_283_274_3];

// ── Shells ───────────────────────────────────────────────────────────

/// STO-3G data of one element.
struct Sto3gElement {
    shells: &'static [Sto3gShell],
}

/// A group of functions of one element that share three exponents, which
/// are the payload of every variant.
enum Sto3gShell {
    /// 1s.
    S1s(Triple),
    /// 2s and 2p.
    Sp2(Triple),
    /// 3s and 3p (Na–Ca).
    Sp3(Triple),
    /// 3s and 3p with the `3sp'` coefficients (Sc–Zn).
    Sp3Prime(Triple),
    /// 3d on exponents of its own (Sc–Zn).
    D3(Triple),
    /// 3s, 3p and 3d on shared exponents (Ga–Xe).
    Sp3D3(Triple),
    /// 4s and 4p (K–Sr).
    Sp4(Triple),
    /// 4s and 4p with the `4sp'` coefficients (Y–Cd).
    Sp4Prime(Triple),
    /// 4d on exponents of its own (Y–Cd).
    D4(Triple),
    /// 4s, 4p and 4d on shared exponents (In–Xe).
    Sp4D4(Triple),
    /// 5s and 5p (Rb–Xe).
    Sp5(Triple),
}

/// Angular momentum `l` of a set of functions and their contraction
/// coefficients.
type Contraction = (u32, &'static Triple);

impl Sto3gShell {
    /// Exponents shared by every function of the shell.
    const fn exponents(&self) -> &Triple {
        match self {
            Self::S1s(e)
            | Self::Sp2(e)
            | Self::Sp3(e)
            | Self::Sp3Prime(e)
            | Self::D3(e)
            | Self::Sp3D3(e)
            | Self::Sp4(e)
            | Self::Sp4Prime(e)
            | Self::D4(e)
            | Self::Sp4D4(e)
            | Self::Sp5(e) => e,
        }
    }

    /// Sets of functions built on those exponents, in basis order: s, then
    /// p, then d.
    const fn contractions(&self) -> &'static [Contraction] {
        match self {
            Self::S1s(_) => &[(0, &COEFF_1S_S)],
            Self::Sp2(_) => &[(0, &COEFF_2SP_S), (1, &COEFF_2SP_P)],
            Self::Sp3(_) => &[(0, &COEFF_3SP_S), (1, &COEFF_3SP_P)],
            Self::Sp3Prime(_) => &[(0, &COEFF_3SP_S_PRIME), (1, &COEFF_3SP_P_PRIME)],
            Self::D3(_) => &[(2, &COEFF_3D_D)],
            Self::Sp3D3(_) => &[
                (0, &COEFF_3SP_S_PRIME),
                (1, &COEFF_3SP_P_PRIME),
                (2, &COEFF_3D_D),
            ],
            Self::Sp4(_) => &[(0, &COEFF_4SP_S), (1, &COEFF_4SP_P)],
            Self::Sp4Prime(_) => &[(0, &COEFF_4SP_S_PRIME), (1, &COEFF_4SP_P_PRIME)],
            Self::D4(_) => &[(2, &COEFF_4D_D)],
            Self::Sp4D4(_) => &[
                (0, &COEFF_4SP_S_PRIME),
                (1, &COEFF_4SP_P_PRIME),
                (2, &COEFF_4D_D),
            ],
            Self::Sp5(_) => &[(0, &COEFF_5SP_S), (1, &COEFF_5SP_P)],
        }
    }
}

/// STO-3G data of the element with atomic number `z`, or `None` if the
/// basis set does not cover it (`z = 0` or `z > 54`).
fn element_data(z: u8) -> Option<&'static Sto3gElement> {
    ELEMENTS.get(usize::from(z)).copied().flatten()
}

// ── Exponents (the only data that change from one element to another) ─

// Table indexed by Z: slot 0 is empty, 1 = H, ..., 54 = Xe.
static ELEMENTS: [Option<&Sto3gElement>; 55] = [
    None,              // Z=0 (no such element)
    Some(&ELEMENT_H),  // Z=1
    Some(&ELEMENT_HE), // Z=2
    Some(&ELEMENT_LI), // Z=3
    Some(&ELEMENT_BE), // Z=4
    Some(&ELEMENT_B),  // Z=5
    Some(&ELEMENT_C),  // Z=6
    Some(&ELEMENT_N),  // Z=7
    Some(&ELEMENT_O),  // Z=8
    Some(&ELEMENT_F),  // Z=9
    Some(&ELEMENT_NE), // Z=10
    Some(&ELEMENT_NA), // Z=11
    Some(&ELEMENT_MG), // Z=12
    Some(&ELEMENT_AL), // Z=13
    Some(&ELEMENT_SI), // Z=14
    Some(&ELEMENT_P),  // Z=15
    Some(&ELEMENT_S),  // Z=16
    Some(&ELEMENT_CL), // Z=17
    Some(&ELEMENT_AR), // Z=18
    Some(&ELEMENT_K),  // Z=19
    Some(&ELEMENT_CA), // Z=20
    Some(&ELEMENT_SC), // Z=21
    Some(&ELEMENT_TI), // Z=22
    Some(&ELEMENT_V),  // Z=23
    Some(&ELEMENT_CR), // Z=24
    Some(&ELEMENT_MN), // Z=25
    Some(&ELEMENT_FE), // Z=26
    Some(&ELEMENT_CO), // Z=27
    Some(&ELEMENT_NI), // Z=28
    Some(&ELEMENT_CU), // Z=29
    Some(&ELEMENT_ZN), // Z=30
    Some(&ELEMENT_GA), // Z=31
    Some(&ELEMENT_GE), // Z=32
    Some(&ELEMENT_AS), // Z=33
    Some(&ELEMENT_SE), // Z=34
    Some(&ELEMENT_BR), // Z=35
    Some(&ELEMENT_KR), // Z=36
    Some(&ELEMENT_RB), // Z=37
    Some(&ELEMENT_SR), // Z=38
    Some(&ELEMENT_Y),  // Z=39
    Some(&ELEMENT_ZR), // Z=40
    Some(&ELEMENT_NB), // Z=41
    Some(&ELEMENT_MO), // Z=42
    Some(&ELEMENT_TC), // Z=43
    Some(&ELEMENT_RU), // Z=44
    Some(&ELEMENT_RH), // Z=45
    Some(&ELEMENT_PD), // Z=46
    Some(&ELEMENT_AG), // Z=47
    Some(&ELEMENT_CD), // Z=48
    Some(&ELEMENT_IN), // Z=49
    Some(&ELEMENT_SN), // Z=50
    Some(&ELEMENT_SB), // Z=51
    Some(&ELEMENT_TE), // Z=52
    Some(&ELEMENT_I),  // Z=53
    Some(&ELEMENT_XE), // Z=54
];

// --- Period 1: H, He: [1s] ---

static ELEMENT_H: Sto3gElement = Sto3gElement {
    shells: &[Sto3gShell::S1s([
        3.425_250_914,
        0.623_913_729_8,
        0.168_855_404_0,
    ])],
};

static ELEMENT_HE: Sto3gElement = Sto3gElement {
    shells: &[Sto3gShell::S1s([
        6.362_421_394,
        1.158_922_999,
        0.313_649_791_5,
    ])],
};

// --- Period 2: Li–Ne: [1s, 2sp] ---

static ELEMENT_LI: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([16.119_574_75, 2.936_200_663, 0.794_650_487_0]),
        Sto3gShell::Sp2([0.636_289_746_9, 0.147_860_053_3, 0.048_088_678_40]),
    ],
};

static ELEMENT_BE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([30.167_870_69, 5.495_115_306, 1.487_192_653]),
        Sto3gShell::Sp2([1.314_833_110, 0.305_538_938_3, 0.099_370_745_60]),
    ],
};

static ELEMENT_B: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([48.791_113_18, 8.887_362_172, 2.405_267_040]),
        Sto3gShell::Sp2([2.236_956_142, 0.519_820_499_9, 0.169_061_760_0]),
    ],
};

static ELEMENT_C: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([71.616_837_35, 13.045_096_32, 3.530_512_160]),
        Sto3gShell::Sp2([2.941_249_355, 0.683_483_096_4, 0.222_289_915_9]),
    ],
};

static ELEMENT_N: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([99.106_168_96, 18.052_312_39, 4.885_660_238]),
        Sto3gShell::Sp2([3.780_455_879, 0.878_496_644_9, 0.285_714_374_4]),
    ],
};

static ELEMENT_O: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([130.709_321_4, 23.808_866_05, 6.443_608_313]),
        Sto3gShell::Sp2([5.033_151_319, 1.169_596_125, 0.380_388_960_0]),
    ],
};

static ELEMENT_F: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([166.679_134_0, 30.360_812_33, 8.216_820_672]),
        Sto3gShell::Sp2([6.464_803_249, 1.502_281_245, 0.488_588_486_4]),
    ],
};

static ELEMENT_NE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([207.015_607_0, 37.708_151_24, 10.205_297_31]),
        Sto3gShell::Sp2([8.246_315_120, 1.916_266_291, 0.623_229_272_1]),
    ],
};

// --- Period 3: Na–Ar: [1s, 2sp, 3sp] ---

static ELEMENT_NA: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([250.772_430_0, 45.678_511_17, 12.362_387_76]),
        Sto3gShell::Sp2([12.040_192_74, 2.797_881_859, 0.909_958_017_0]),
        Sto3gShell::Sp3([1.478_740_622, 0.412_564_880_1, 0.161_475_097_9]),
    ],
};

static ELEMENT_MG: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([299.237_413_7, 54.506_468_45, 14.751_577_52]),
        Sto3gShell::Sp2([15.121_823_52, 3.513_986_579, 1.142_857_498]),
        Sto3gShell::Sp3([1.395_448_293, 0.389_326_531_8, 0.152_379_765_9]),
    ],
};

static ELEMENT_AL: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([351.421_476_7, 64.011_860_67, 17.324_107_61]),
        Sto3gShell::Sp2([18.899_396_21, 4.391_813_233, 1.428_353_970]),
        Sto3gShell::Sp3([1.395_448_293, 0.389_326_531_8, 0.152_379_765_9]),
    ],
};

static ELEMENT_SI: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([407.797_551_4, 74.280_833_05, 20.103_292_29]),
        Sto3gShell::Sp2([23.193_656_06, 5.389_706_871, 1.752_899_952]),
        Sto3gShell::Sp3([1.478_740_622, 0.412_564_880_1, 0.161_475_097_9]),
    ],
};

static ELEMENT_P: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([468.365_637_8, 85.313_385_59, 23.089_131_56]),
        Sto3gShell::Sp2([28.032_639_58, 6.514_182_577, 2.118_614_352]),
        Sto3gShell::Sp3([1.743_103_231, 0.486_321_377_1, 0.190_342_890_9]),
    ],
};

static ELEMENT_S: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([533.125_735_9, 97.109_518_30, 26.281_625_42]),
        Sto3gShell::Sp2([33.329_751_73, 7.745_117_521, 2.518_952_599]),
        Sto3gShell::Sp3([2.029_194_274, 0.566_140_051_8, 0.221_583_379_2]),
    ],
};

static ELEMENT_CL: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([601.345_613_6, 109.535_854_2, 29.644_676_86]),
        Sto3gShell::Sp2([38.960_418_89, 9.053_563_477, 2.944_499_834]),
        Sto3gShell::Sp3([2.129_386_495, 0.594_093_427_4, 0.232_524_141_0]),
    ],
};

static ELEMENT_AR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([674.446_518_4, 122.851_275_3, 33.248_349_45]),
        Sto3gShell::Sp2([45.164_243_92, 10.495_199_00, 3.413_364_448]),
        Sto3gShell::Sp3([2.621_366_518, 0.731_354_605_0, 0.286_247_235_6]),
    ],
};

// --- Period 4: K, Ca: [1s, 2sp, 3sp, 4sp] ---

static ELEMENT_K: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([771.510_368_1, 140.531_576_6, 38.033_328_99]),
        Sto3gShell::Sp2([52.402_039_79, 12.177_107_10, 3.960_373_165]),
        Sto3gShell::Sp3([3.651_583_985, 1.018_782_663, 0.398_744_629_5]),
        Sto3gShell::Sp4([0.503_982_250_5, 0.186_001_146_5, 0.082_140_067_43]),
    ],
};

static ELEMENT_CA: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([854.032_495_1, 155.563_085_1, 42.101_441_79]),
        Sto3gShell::Sp2([59.560_299_44, 13.840_532_70, 4.501_370_797]),
        Sto3gShell::Sp3([4.374_706_256, 1.220_531_941, 0.477_707_929_6]),
        Sto3gShell::Sp4([0.455_848_975_7, 0.168_236_941_0, 0.074_295_206_96]),
    ],
};

// --- Period 4: Sc–Zn: [1s, 2sp, 3sp', 4sp, 3d] ---

static ELEMENT_SC: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([941.662_425_0, 171.524_986_2, 46.421_355_16]),
        Sto3gShell::Sp2([67.176_687_71, 15.610_417_54, 5.076_992_278]),
        Sto3gShell::Sp3Prime([4.698_159_231, 1.433_088_313, 0.552_930_023_5]),
        Sto3gShell::Sp4([0.630_932_838_4, 0.232_853_897_6, 0.102_830_736_3]),
        Sto3gShell::D3([0.551_700_067_9, 0.168_286_105_5, 0.064_930_011_20]),
    ],
};

static ELEMENT_TI: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_033.571_245, 188.266_292_6, 50.952_206_01]),
        Sto3gShell::Sp2([75.251_204_60, 17.486_761_62, 5.687_237_606]),
        Sto3gShell::Sp3Prime([5.395_535_474, 1.645_810_296, 0.635_004_777_3]),
        Sto3gShell::Sp4([0.712_264_024_6, 0.262_870_220_3, 0.116_086_260_9]),
        Sto3gShell::D3([1.645_981_194, 0.502_076_727_9, 0.193_716_810_3]),
    ],
};

static ELEMENT_V: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_130.762_517, 205.969_804_1, 55.743_467_11]),
        Sto3gShell::Sp2([83.783_850_11, 19.469_564_93, 6.332_106_784]),
        Sto3gShell::Sp3Prime([6.141_151_276, 1.873_246_881, 0.722_756_882_5]),
        Sto3gShell::Sp4([0.712_264_024_6, 0.262_870_220_3, 0.116_086_260_9]),
        Sto3gShell::D3([2.964_817_927, 0.904_363_967_6, 0.348_931_733_7]),
    ],
};

static ELEMENT_CR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_232.320_450, 224.468_708_2, 60.749_992_51]),
        Sto3gShell::Sp2([92.774_624_23, 21.558_827_49, 7.011_599_810]),
        Sto3gShell::Sp3Prime([6.899_488_096, 2.104_563_782, 0.812_006_134_3]),
        Sto3gShell::Sp4([0.754_778_053_7, 0.278_560_570_8, 0.123_015_285_1]),
        Sto3gShell::D3([4.241_479_241, 1.293_786_360, 0.499_182_999_3]),
    ],
};

static ELEMENT_MN: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_337.153_266, 243.564_136_5, 65.917_960_62]),
        Sto3gShell::Sp2([102.022_002_1, 23.707_719_23, 7.710_486_098]),
        Sto3gShell::Sp3Prime([7.701_960_922, 2.349_343_572, 0.906_449_786_9]),
        Sto3gShell::Sp4([0.670_982_286_1, 0.247_634_662_6, 0.109_358_077_9]),
        Sto3gShell::D3([5.426_950_461, 1.655_392_868, 0.638_702_031_6]),
    ],
};

static ELEMENT_FE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_447.400_411, 263.645_791_6, 71.352_840_19]),
        Sto3gShell::Sp2([111.919_489_1, 26.007_682_36, 8.458_505_490]),
        Sto3gShell::Sp3Prime([8.548_569_754, 2.607_586_250, 1.006_087_840]),
        Sto3gShell::Sp4([0.592_115_681_4, 0.218_527_925_4, 0.096_504_235_90]),
        Sto3gShell::D3([6.411_803_475, 1.955_804_428, 0.754_610_150_8]),
    ],
};

static ELEMENT_CO: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_560.834_670, 284.307_983_5, 76.944_835_67]),
        Sto3gShell::Sp2([122.275_104_7, 28.414_104_73, 9.241_148_731]),
        Sto3gShell::Sp3Prime([9.439_314_590, 2.879_291_816, 1.110_920_295]),
        Sto3gShell::Sp4([0.592_115_681_4, 0.218_527_925_4, 0.096_504_235_90]),
        Sto3gShell::D3([7.664_527_389, 2.337_925_151, 0.902_044_205_2]),
    ],
};

static ELEMENT_NI: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_679.771_028, 305.972_389_6, 82.808_069_43]),
        Sto3gShell::Sp2([132.858_889_9, 30.873_548_78, 10.041_036_27]),
        Sto3gShell::Sp3Prime([10.330_743_35, 3.151_206_003, 1.215_833_241]),
        Sto3gShell::Sp4([0.630_932_838_4, 0.232_853_897_6, 0.102_830_736_3]),
        Sto3gShell::D3([8.627_722_755, 2.631_730_438, 1.015_403_419]),
    ],
};

static ELEMENT_CU: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_801.806_730, 328.201_345_0, 88.824_092_28]),
        Sto3gShell::Sp2([144.121_218_4, 33.490_671_73, 10.892_205_88]),
        Sto3gShell::Sp3Prime([11.307_754_02, 3.449_225_397, 1.330_818_388]),
        Sto3gShell::Sp4([0.630_932_838_4, 0.232_853_897_6, 0.102_830_736_3]),
        Sto3gShell::D3([9.647_911_930, 2.942_920_654, 1.135_470_278]),
    ],
};

static ELEMENT_ZN: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([1_929.432_301, 351.448_502_1, 95.115_680_21]),
        Sto3gShell::Sp2([155.841_675_5, 36.214_253_91, 11.777_999_34]),
        Sto3gShell::Sp3Prime([12.281_527_44, 3.746_257_327, 1.445_422_541]),
        Sto3gShell::Sp4([0.889_713_885_4, 0.328_360_379_0, 0.145_007_405_5]),
        Sto3gShell::D3([10.947_370_77, 3.339_297_018, 1.288_404_602]),
    ],
};

// --- Period 4: Ga–Kr: [1s, 2sp, 3sp' and 3d on shared exponents, 4sp] ---

static ELEMENT_GA: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_061.424_532, 375.491_051_7, 101.622_532_4]),
        Sto3gShell::Sp2([167.761_868_0, 38.984_250_28, 12.678_888_13]),
        Sto3gShell::Sp3D3([12.615_055_20, 3.847_993_927, 1.484_675_684]),
        Sto3gShell::Sp4([0.798_524_373_6, 0.294_705_714_1, 0.130_145_150_6]),
    ],
};

static ELEMENT_GE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_196.384_229, 400.074_129_2, 108.275_672_6]),
        Sto3gShell::Sp2([180.389_038_0, 41.918_533_04, 13.633_207_95]),
        Sto3gShell::Sp3D3([14.196_656_19, 4.330_432_640, 1.670_815_538]),
        Sto3gShell::Sp4([0.985_832_560_0, 0.363_834_215_0, 0.160_673_025_4]),
    ],
};

static ELEMENT_AS: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_337.065_673, 425.699_429_8, 115.210_879_0]),
        Sto3gShell::Sp2([193.197_053_5, 44.894_840_40, 14.601_195_48]),
        Sto3gShell::Sp3D3([15.871_635_84, 4.841_354_819, 1.867_945_198]),
        Sto3gShell::Sp4([1.107_681_464, 0.408_804_123_9, 0.180_532_211_4]),
    ],
};

static ELEMENT_SE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_480.626_814, 451.849_270_8, 122.288_046_4]),
        Sto3gShell::Sp2([206.157_878_0, 47.906_657_27, 15.580_731_80]),
        Sto3gShell::Sp3D3([17.639_994_14, 5.380_760_465, 2.076_064_666]),
        Sto3gShell::Sp4([1.214_644_297, 0.448_280_136_3, 0.197_965_234_6]),
    ],
};

static ELEMENT_BR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_629.997_471, 479.057_322_4, 129.651_607_0]),
        Sto3gShell::Sp2([219.835_025_5, 51.084_932_22, 16.614_405_46]),
        Sto3gShell::Sp3D3([19.501_731_09, 5.948_649_577, 2.295_173_940]),
        Sto3gShell::Sp4([1.396_037_488, 0.515_225_631_8, 0.227_529_071_3]),
    ],
};

static ELEMENT_KR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_782.160_055, 506.773_927_0, 137.152_801_9]),
        Sto3gShell::Sp2([233.951_411_8, 54.365_276_81, 17.681_275_33]),
        Sto3gShell::Sp3D3([21.456_846_71, 6.545_022_156, 2.525_273_021]),
        Sto3gShell::Sp4([1.590_049_336, 0.586_828_205_3, 0.259_149_522_7]),
    ],
};

// --- Period 5: Rb, Sr: [1s, 2sp, 3sp' and 3d on shared exponents, 4sp, 5sp] ---

static ELEMENT_RB: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([2_938.601_529, 535.269_936_8, 144.864_934_2]),
        Sto3gShell::Sp2([248.507_036_9, 57.747_691_05, 18.781_341_42]),
        Sto3gShell::Sp3D3([23.505_340_97, 7.169_878_201, 2.766_361_909]),
        Sto3gShell::Sp4([2.247_796_820, 0.829_578_393_5, 0.366_350_565_3]),
        Sto3gShell::Sp5([0.486_993_991_9, 0.262_216_156_5, 0.115_825_487_5]),
    ],
};

static ELEMENT_SR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_100.983_951, 564.848_097_8, 152.869_938_9]),
        Sto3gShell::Sp2([263.501_900_7, 61.232_174_93, 19.914_603_72]),
        Sto3gShell::Sp3D3([25.578_866_92, 7.802_369_707, 3.010_396_794]),
        Sto3gShell::Sp4([2.461_032_403, 0.908_275_734_2, 0.401_104_140_7]),
        Sto3gShell::Sp5([0.437_080_480_3, 0.235_340_816_4, 0.103_954_177_1]),
    ],
};

// --- Period 5: Y–Cd: [1s, 2sp, 3sp' and 3d on shared exponents, 4sp', 5sp, 4d] ---

static ELEMENT_Y: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_266.026_869, 594.910_871_2, 161.006_098_6]),
        Sto3gShell::Sp2([277.937_724_4, 64.586_749_89, 21.005_615_61]),
        Sto3gShell::Sp3D3([28.962_384_17, 8.834_450_311, 3.408_605_577]),
        Sto3gShell::Sp4Prime([2.527_274_884, 0.984_107_740_1, 0.433_206_649_9]),
        Sto3gShell::Sp5([0.437_080_480_3, 0.235_340_816_4, 0.103_954_177_1]),
        Sto3gShell::D4([0.457_632_391_8, 0.178_199_681_3, 0.078_443_938_42]),
    ],
};

static ELEMENT_ZR: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_435.348_677, 625.753_049_8, 169.353_195_8]),
        Sto3gShell::Sp2([293.783_029_2, 68.268_857_97, 22.203_151_44]),
        Sto3gShell::Sp3D3([30.732_931_03, 9.374_523_538, 3.616_982_618]),
        Sto3gShell::Sp4Prime([2.827_607_815, 1.101_055_827, 0.484_687_485_6]),
        Sto3gShell::Sp5([0.486_993_991_9, 0.262_216_156_5, 0.115_825_487_5]),
        Sto3gShell::D4([0.887_830_188_7, 0.345_716_473_6, 0.152_185_242_8]),
    ],
};

static ELEMENT_NB: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_610.742_864, 657.701_320_1, 177.999_644_5]),
        Sto3gShell::Sp2([310.067_572_8, 72.053_035_69, 23.433_883_48]),
        Sto3gShell::Sp3D3([33.019_978_58, 10.072_145_94, 3.886_147_028]),
        Sto3gShell::Sp4Prime([3.144_798_430, 1.224_568_208, 0.539_057_939_9]),
        Sto3gShell::Sp5([0.486_993_991_9, 0.262_216_156_5, 0.115_825_487_5]),
        Sto3gShell::D4([1.344_878_866, 0.523_688_859_4, 0.230_529_125_1]),
    ],
};

static ELEMENT_MO: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_788.666_115, 690.110_262_3, 186.770_769_1]),
        Sto3gShell::Sp2([326.430_956_7, 75.855_534_20, 24.670_574_01]),
        Sto3gShell::Sp3D3([35.469_481_29, 10.819_322_34, 4.174_430_912]),
        Sto3gShell::Sp4Prime([3.496_895_188, 1.361_672_861, 0.599_411_745_6]),
        Sto3gShell::Sp5([0.512_962_508_1, 0.276_198_597_0, 0.122_001_777_3]),
        Sto3gShell::D4([1.702_112_315, 0.662_793_712_7, 0.291_763_424_0]),
    ],
};

static ELEMENT_TC: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([3_970.868_257, 723.298_609_8, 195.752_831_1]),
        Sto3gShell::Sp2([343.584_632_3, 79.841_679_52, 25.966_992_19]),
        Sto3gShell::Sp3D3([38.089_919_83, 11.618_639_62, 4.482_832_367]),
        Sto3gShell::Sp4Prime([3.829_752_708, 1.491_285_854, 0.656_467_704_0]),
        Sto3gShell::Sp5([0.461_699_982_6, 0.248_596_896_3, 0.109_809_620_7]),
        Sto3gShell::D4([2.101_373_228, 0.818_263_842_8, 0.360_201_758_0]),
    ],
};

static ELEMENT_RU: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([4_159.274_210, 757.616_989_4, 205.040_723_9]),
        Sto3gShell::Sp2([360.798_656_1, 83.841_848_43, 27.267_971_27]),
        Sto3gShell::Sp3D3([40.717_516_78, 12.420_140_44, 4.792_076_302]),
        Sto3gShell::Sp4Prime([4.197_516_371, 1.634_491_118, 0.719_507_013_9]),
        Sto3gShell::Sp5([0.413_135_484_8, 0.222_447_916_7, 0.098_259_156_62]),
        Sto3gShell::D4([2.390_895_761, 0.931_002_416_7, 0.409_829_555_8]),
    ],
};

static ELEMENT_RH: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([4_350.077_794, 792.372_100_5, 214.446_813_3]),
        Sto3gShell::Sp2([378.433_426_4, 87.939_789_81, 28.600_748_99]),
        Sto3gShell::Sp3D3([43.521_794_55, 13.275_534_54, 5.122_113_939]),
        Sto3gShell::Sp4Prime([4.540_857_408, 1.768_186_338, 0.778_359_978_9]),
        Sto3gShell::Sp5([0.413_135_484_8, 0.222_447_916_7, 0.098_259_156_62]),
        Sto3gShell::D4([2.779_066_094, 1.082_153_932, 0.476_366_825_0]),
    ],
};

static ELEMENT_PD: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([4_545.160_269, 827.906_616_8, 224.063_840_2]),
        Sto3gShell::Sp2([396.488_943_3, 92.135_503_65, 29.965_325_35]),
        Sto3gShell::Sp3D3([46.419_450_97, 14.159_412_11, 5.463_141_383]),
        Sto3gShell::Sp4Prime([4.919_104_589, 1.915_473_830, 0.843_196_295_4]),
        Sto3gShell::Sp5([0.437_080_480_3, 0.235_340_816_4, 0.103_954_177_1]),
        Sto3gShell::D4([3.025_977_448, 1.178_299_934, 0.518_690_531_6]),
    ],
};

static ELEMENT_AG: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([4_744.521_634, 864.220_538_3, 233.891_804_5]),
        Sto3gShell::Sp2([414.965_206_9, 96.428_989_95, 31.361_700_35]),
        Sto3gShell::Sp3D3([49.410_486_05, 15.071_773_14, 5.815_158_634]),
        Sto3gShell::Sp4Prime([5.290_230_450, 2.059_988_316, 0.906_811_928_1]),
        Sto3gShell::Sp5([0.437_080_480_3, 0.235_340_816_4, 0.103_954_177_1]),
        Sto3gShell::D4([3.283_395_668, 1.278_537_254, 0.562_815_246_9]),
    ],
};

static ELEMENT_CD: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([4_950.261_905, 901.696_385_6, 244.034_231_3]),
        Sto3gShell::Sp2([433.446_938_5, 100.723_746_9, 32.758_488_61]),
        Sto3gShell::Sp3D3([52.592_792_35, 16.042_478_00, 6.189_686_744]),
        Sto3gShell::Sp4Prime([5.674_851_796, 2.209_757_875, 0.972_740_856_6]),
        Sto3gShell::Sp5([0.594_915_098_1, 0.320_325_000_0, 0.141_493_185_5]),
        Sto3gShell::D4([3.642_963_976, 1.418_551_290, 0.624_449_770_0]),
    ],
};

// --- Period 5: In–Xe: [1s, 2sp, 3sp' and 3d on shared exponents, 4sp' and 4d on shared exponents, 5sp] ---

static ELEMENT_IN: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([5_158.224_714, 939.577_070_7, 254.286_223_1]),
        Sto3gShell::Sp2([452.331_322_3, 105.112_071_6, 34.185_707_99]),
        Sto3gShell::Sp3D3([55.975_397_69, 17.074_280_44, 6.587_788_204]),
        Sto3gShell::Sp4D4([5.048_549_180, 1.965_878_882, 0.865_384_723_7]),
        Sto3gShell::Sp5([0.566_923_061_2, 0.305_253_018_7, 0.134_835_626_4]),
    ],
};

static ELEMENT_SN: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([5_370.466_413, 978.237_161_1, 264.749_152_2]),
        Sto3gShell::Sp2([472.051_532_2, 109.694_624_3, 35.676_096_36]),
        Sto3gShell::Sp3D3([59.151_411_88, 18.043_066_00, 6.961_575_790]),
        Sto3gShell::Sp4D4([5.583_138_529, 2.174_045_204, 0.957_020_050_9]),
        Sto3gShell::Sp5([0.623_581_642_0, 0.335_760_161_6, 0.148_311_167_8]),
    ],
};

static ELEMENT_SB: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([5_586.987_002, 1_017.676_657, 275.423_018_9]),
        Sto3gShell::Sp2([492.192_488_8, 114.374_949_4, 37.198_283_36]),
        Sto3gShell::Sp3D3([62.521_797_75, 19.071_141_12, 7.358_239_131]),
        Sto3gShell::Sp4D4([6.120_693_149, 2.383_366_187, 1.049_163_663]),
        Sto3gShell::Sp5([0.652_922_692_8, 0.351_558_503_4, 0.155_289_573_2]),
    ],
};

static ELEMENT_TE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([5_810.061_591, 1_058.309_972, 286.419_979_7]),
        Sto3gShell::Sp2([512.754_192_0, 119.153_047_1, 38.752_269_00]),
        Sto3gShell::Sp3D3([65.985_562_27, 20.127_699_70, 7.765_892_279]),
        Sto3gShell::Sp4D4([6.707_956_921, 2.612_043_655, 1.149_828_048]),
        Sto3gShell::Sp5([0.701_271_348_3, 0.377_591_265_3, 0.166_788_702_0]),
    ],
};

static ELEMENT_I: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([6_035.183_623, 1_099.316_231, 297.517_873_7]),
        Sto3gShell::Sp2([533.736_641_8, 124.028_917_1, 40.338_053_28]),
        Sto3gShell::Sp3D3([69.542_705_45, 21.212_741_75, 8.184_535_234]),
        Sto3gShell::Sp4D4([7.295_991_196, 2.841_021_154, 1.250_624_506]),
        Sto3gShell::Sp5([0.790_036_458_2, 0.425_385_789_2, 0.187_900_383_6]),
    ],
};

static ELEMENT_XE: Sto3gElement = Sto3gElement {
    shells: &[
        Sto3gShell::S1s([6_264.584_546, 1_141.101_895, 308.826_705_2]),
        Sto3gShell::Sp2([555.139_838_1, 129.002_559_7, 41.955_636_20]),
        Sto3gShell::Sp3D3([73.077_735_04, 22.291_038_45, 8.600_575_622]),
        Sto3gShell::Sp4D4([7.908_728_280, 3.079_617_799, 1.355_655_337]),
        Sto3gShell::Sp5([0.891_010_143_3, 0.479_753_875_9, 0.211_915_723_6]),
    ],
};

// ── Basis construction ───────────────────────────────────────────────

/// Builds the STO-3G basis of a set of atoms.
///
/// The functions of each atom come in the order of `atoms`. Within an atom
/// they follow the shells of the table above, and within a shell s comes
/// before p (`x, y, z`) and p before d (`xx, xy, xz, yy, yz, zz`).
///
/// # Errors
/// - [`QuantumError::UnsupportedElement`] if an atom has `Z = 0` or
///   `Z > 54`.
/// - [`QuantumError::InvalidInput`] if a coordinate of an atom is not
///   finite.
pub fn build_basis(atoms: &[Atom]) -> Result<Vec<ContractedGaussian>, QuantumError> {
    let mut basis = Vec::new();
    for atom in atoms {
        let z = atom.atomic_number();
        let element = element_data(z).ok_or(QuantumError::UnsupportedElement {
            atomic_number: z,
            basis: "STO-3G",
        })?;
        let center = atom.position();
        if center.iter().any(|c| !c.is_finite()) {
            return Err(QuantumError::InvalidInput(format!(
                "build_basis: the atom with Z = {z} has a non-finite position {center:?}"
            )));
        }
        for shell in element.shells {
            for &(l, coefficients) in shell.contractions() {
                basis.extend(make_functions(center, shell.exponents(), coefficients, l));
            }
        }
    }
    Ok(basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::symbol_from_z;
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use std::f64::consts::PI;

    fn single_atom_basis(z: u8) -> Vec<ContractedGaussian> {
        build_basis(&[Atom::new(z, [0.3, -0.2, 1.1]).unwrap()]).unwrap()
    }

    /// `∫ x^(2l) · exp(−p x²) dx = Γ(l + ½) / p^(l + ½)` over the real line,
    /// for the values of `l` that occur in STO-3G.
    fn gaussian_moment(l: u32, p: f64) -> f64 {
        let sqrt_pi = PI.sqrt();
        match l {
            0 => sqrt_pi / p.sqrt(),
            1 => sqrt_pi / (2.0 * p.powf(1.5)),
            2 => 3.0 * sqrt_pi / (4.0 * p.powf(2.5)),
            _ => panic!("gaussian_moment: l = {l} does not occur in STO-3G"),
        }
    }

    /// Overlap `⟨φ|φ⟩` of a contracted Cartesian Gaussian with itself, from
    /// the closed-form one-dimensional integrals.
    fn self_overlap(f: &ContractedGaussian) -> f64 {
        let [lx, ly, lz] = f.angular_momentum();
        let mut sum = 0.0;
        for a in f.primitives() {
            for b in f.primitives() {
                let p = a.alpha() + b.alpha();
                sum += a.coefficient()
                    * b.coefficient()
                    * gaussian_moment(lx, p)
                    * gaussian_moment(ly, p)
                    * gaussian_moment(lz, p);
            }
        }
        sum
    }

    /// Shells that are Gaussian expansions of the same Slater function.
    fn family(shell: &Sto3gShell) -> usize {
        match shell {
            Sto3gShell::S1s(_) => 0,
            Sto3gShell::Sp2(_) => 1,
            Sto3gShell::Sp3(_) => 2,
            Sto3gShell::Sp3Prime(_) | Sto3gShell::D3(_) | Sto3gShell::Sp3D3(_) => 3,
            Sto3gShell::Sp4(_) => 4,
            Sto3gShell::Sp4Prime(_) | Sto3gShell::D4(_) | Sto3gShell::Sp4D4(_) => 5,
            Sto3gShell::Sp5(_) => 6,
        }
    }

    #[test]
    fn number_of_s_p_and_d_functions_per_element() {
        for z in 1..=54u8 {
            // Contracted shells [s, p, d] of the minimal basis.
            let shells: [usize; 3] = match z {
                1..=2 => [1, 0, 0],
                3..=10 => [2, 1, 0],
                11..=18 => [3, 2, 0],
                19..=20 => [4, 3, 0],
                21..=36 => [4, 3, 1],
                37..=38 => [5, 4, 1],
                _ => [5, 4, 2],
            };
            let basis = single_atom_basis(z);
            for (l, components) in [(0_u32, 1_usize), (1, 3), (2, 6)] {
                let count = basis
                    .iter()
                    .filter(|f| f.angular_momentum().iter().sum::<u32>() == l)
                    .count();
                assert_eq!(
                    count,
                    shells[l as usize] * components,
                    "{} l = {l}",
                    symbol_from_z(z)
                );
            }
            assert_eq!(
                basis.len(),
                shells[0] + 3 * shells[1] + 6 * shells[2],
                "{}",
                symbol_from_z(z)
            );
            assert!(basis.iter().all(|f| f.primitives().len() == 3));
        }
    }

    #[test]
    fn oxygen_functions_are_1s_2s_2px_2py_2pz() {
        let basis = single_atom_basis(8);
        let angular: Vec<_> = basis
            .iter()
            .map(ContractedGaussian::angular_momentum)
            .collect();
        assert_eq!(
            angular,
            vec![[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        );
        // The core function is the tighter of the two s functions.
        assert!(basis[0].primitives()[0].alpha() > basis[1].primitives()[0].alpha());
        // 2s and 2p share their exponents.
        for f in &basis[2..] {
            for k in 0..3 {
                assert_eq!(f.primitives()[k].alpha(), basis[1].primitives()[k].alpha());
            }
        }
    }

    #[test]
    fn functions_follow_the_order_of_the_atoms() {
        let o = [0.0, 0.0, 0.2];
        let h1 = [0.0, 1.4, -0.9];
        let h2 = [0.0, -1.4, -0.9];
        let atoms = [
            Atom::new(8, o).unwrap(),
            Atom::new(1, h1).unwrap(),
            Atom::new(1, h2).unwrap(),
        ];
        let basis = build_basis(&atoms).unwrap();
        let centres: Vec<_> = basis.iter().map(ContractedGaussian::center).collect();
        assert_eq!(centres, vec![o, o, o, o, o, h1, h2]);
    }

    #[test]
    fn no_atoms_gives_an_empty_basis() {
        assert!(build_basis(&[]).unwrap().is_empty());
    }

    #[test]
    fn elements_outside_the_table_are_reported() {
        for z in [0_u8, 55, 118, 255] {
            let result = build_basis(&[Atom::new_unchecked(z, [0.0; 3])]);
            assert!(
                matches!(
                    result,
                    Err(QuantumError::UnsupportedElement {
                        atomic_number,
                        basis: "STO-3G"
                    }) if atomic_number == z
                ),
                "Z = {z}"
            );
        }
    }

    #[test]
    fn non_finite_positions_are_rejected() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = build_basis(&[Atom::new_unchecked(1, [0.0, 0.0, bad])]);
            assert!(
                matches!(result, Err(QuantumError::InvalidInput(_))),
                "coordinate {bad} was accepted"
            );
        }
    }

    /// The basis is built without renormalising the contractions, so this
    /// checks the tabulated coefficients and exponents together with the
    /// normalisation constants of the primitives. The table has ten
    /// significant figures; the largest deviation it gives is 9e-10.
    #[test]
    fn every_function_is_normalised() {
        for z in 1..=54u8 {
            for (i, f) in single_atom_basis(z).iter().enumerate() {
                let s = self_overlap(f);
                assert!(
                    (s - 1.0).abs() < 1e-8,
                    "{} function {i}: <f|f> = {s}",
                    symbol_from_z(z)
                );
            }
        }
    }

    /// A Slater function with exponent ζ is the ζ = 1 function with `r`
    /// scaled by ζ, so its Gaussian expansion keeps the coefficients and
    /// multiplies every exponent by ζ². Within a family the ratios between
    /// the three exponents are therefore the same for every element, up to
    /// the rounding of the table to ten significant figures (the largest
    /// deviation is 8e-10), and a mistyped exponent breaks them.
    #[test]
    fn shells_of_one_family_differ_only_by_a_scale_factor() {
        let mut pattern: [Option<[f64; 2]>; 7] = [None; 7];
        for z in 1..=54u8 {
            for shell in element_data(z).unwrap().shells {
                let [e1, e2, e3] = *shell.exponents();
                assert!(e1 > e2 && e2 > e3 && e3 > 0.0, "{}", symbol_from_z(z));
                let ratios = [e1 / e3, e2 / e3];
                let reference = *pattern[family(shell)].get_or_insert(ratios);
                for k in 0..2 {
                    assert_relative_eq!(ratios[k], reference[k], max_relative = 1e-8);
                }
            }
        }
        assert!(pattern.iter().all(Option::is_some));
    }

    /// Six-figure STO-3G expansions of Slater functions with unit exponent
    /// and the standard molecular Slater exponents of H and O, as given by
    /// Hehre, Stewart and Pople (reference 1 of the module documentation).
    /// They were typed by hand, independently of the table.
    #[test]
    fn hydrogen_and_oxygen_match_the_published_expansions() {
        const UNIT_1S: Triple = [2.227_66, 0.405_771, 0.109_818];
        const UNIT_2SP: Triple = [0.994_203, 0.231_031, 0.075_138_6];
        const ZETA_H_1S: f64 = 1.24;
        const ZETA_O_1S: f64 = 7.66;
        const ZETA_O_2SP: f64 = 2.25;

        let check = |shell: &Sto3gShell, unit: &Triple, zeta: f64| {
            for (&alpha, &alpha_unit) in shell.exponents().iter().zip(unit) {
                assert_relative_eq!(alpha, zeta * zeta * alpha_unit, max_relative = 1e-5);
            }
        };
        let hydrogen = element_data(1).unwrap().shells;
        let oxygen = element_data(8).unwrap().shells;
        check(&hydrogen[0], &UNIT_1S, ZETA_H_1S);
        check(&oxygen[0], &UNIT_1S, ZETA_O_1S);
        check(&oxygen[1], &UNIT_2SP, ZETA_O_2SP);

        let coefficients = [
            (&COEFF_1S_S, [0.154_329, 0.535_328, 0.444_635]),
            (&COEFF_2SP_S, [-0.099_967_2, 0.399_513, 0.700_115]),
            (&COEFF_2SP_P, [0.155_916, 0.607_684, 0.391_957]),
        ];
        for (table, published) in coefficients {
            for (&c, &c_published) in table.iter().zip(&published) {
                assert_abs_diff_eq!(c, c_published, epsilon = 1e-6);
            }
        }
    }

    /// One block of an NWChem-format basis file: the shell type (`S`, `SP`
    /// or `D`) and one row per primitive (exponent, then coefficients).
    type Block = (String, Vec<Vec<f64>>);

    /// The shells of element `z` in the layout of an NWChem-format file.
    fn table_blocks(z: u8) -> Vec<Block> {
        let mut blocks = Vec::new();
        for shell in element_data(z).unwrap().shells {
            let exponents = shell.exponents();
            let set = |l: u32| shell.contractions().iter().find(|c| c.0 == l).map(|c| c.1);
            let rows = |sets: &[&Triple]| -> Vec<Vec<f64>> {
                (0..3)
                    .map(|k| {
                        std::iter::once(exponents[k])
                            .chain(sets.iter().map(|s| s[k]))
                            .collect()
                    })
                    .collect()
            };
            match (set(0), set(1)) {
                (Some(s), Some(p)) => blocks.push(("SP".to_string(), rows(&[s, p]))),
                (Some(s), None) => blocks.push(("S".to_string(), rows(&[s]))),
                (None, Some(_)) => panic!("STO-3G has no p functions without s functions"),
                (None, None) => {}
            }
            if let Some(d) = set(2) {
                blocks.push(("D".to_string(), rows(&[d])));
            }
        }
        blocks
    }

    fn count_numbers(blocks: &[Block]) -> usize {
        blocks
            .iter()
            .map(|(_, rows)| rows.iter().map(Vec::len).sum::<usize>())
            .sum()
    }

    /// Compares the whole table with the STO-3G entry of the Basis Set
    /// Exchange, exported in NWChem format (see the module documentation).
    #[test]
    #[ignore = "needs STO3G_NWCHEM to point to a file from the Basis Set Exchange"]
    fn table_matches_basis_set_exchange_export() {
        let path = std::env::var("STO3G_NWCHEM")
            .expect("set STO3G_NWCHEM to the path of the NWChem-format STO-3G file");
        let text = std::fs::read_to_string(&path).expect("cannot read the file in STO3G_NWCHEM");

        // Blocks of the file, each with the symbol of its element.
        let mut reference: Vec<(String, Block)> = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if let [symbol, kind @ ("S" | "SP" | "D")] = fields.as_slice() {
                reference.push((symbol.to_string(), (kind.to_string(), Vec::new())));
                continue;
            }
            // Data rows are the only non-empty lines made of numbers alone.
            let row: Vec<f64> = fields.iter().filter_map(|f| f.parse().ok()).collect();
            if !row.is_empty() && row.len() == fields.len() {
                let block = reference.last_mut().expect("numbers before a shell header");
                block.1.1.push(row);
            }
        }

        let order = |a: &Block, b: &Block| a.partial_cmp(b).expect("no NaN in basis data");
        let mut compared = 0;
        for z in 1..=54u8 {
            let symbol = symbol_from_z(z);
            let mut from_file: Vec<Block> = reference
                .iter()
                .filter(|(s, _)| s == symbol)
                .map(|(_, block)| block.clone())
                .collect();
            let mut from_table = table_blocks(z);
            from_file.sort_by(order);
            from_table.sort_by(order);
            assert_eq!(from_table, from_file, "{symbol}");
            compared += count_numbers(&from_table);
        }

        // Every number of the file took part in the comparison.
        let in_file: usize = reference
            .iter()
            .map(|(_, block)| count_numbers(std::slice::from_ref(block)))
            .sum();
        assert_eq!(compared, in_file);
        assert_eq!(compared, 1974);
    }
}
