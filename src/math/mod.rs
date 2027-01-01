//! Reusable mathematical functions.
//!
//! Submodules:
//! - [`mod@erf`]: error function `erf(x)` (Cody 1969, ported from fdlibm).
//! - [`mod@factorial`]: `n!` and `n!!` (with precomputed tables).
//! - [`mod@binomial`]: binomial coefficient `C(n, k)`.
//! - [`mod@combinadic`]: bijection `index ↔ fixed-weight bitstring`.

pub mod binomial;
pub mod combinadic;
pub mod erf;
pub mod factorial;

pub use binomial::{binomial as binom, binomial_f64};
pub use combinadic::{CombinadicIter, CombinadicTable};
pub use erf::erf;
pub use factorial::{double_factorial, factorial};
