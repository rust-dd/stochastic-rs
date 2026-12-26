//! Stochastic-volatility models: an asset or forward driven by a positive variance or volatility
//! factor. The Heston and SABR families, Bergomi-style variance, jump variants and rough lifts.
//!
pub mod bergomi;
pub mod bns;
pub mod double_heston;
pub mod fbates_svj;
pub mod fheston;
pub mod heston;
pub mod heston2d;
pub mod heston_hull_white_2f;
pub mod heston_log;
pub mod heston_slv;
pub mod hkde;
pub mod multifactor_heston;
pub mod multifactor_sabr;
pub mod rough_bergomi;
pub mod sabr;
pub mod svcgmy;

/// Power of the variance in the volatility of the variance process.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub enum HestonPow {
  /// Scale variance innovations by the square root of the current variance.
  #[default]
  Sqrt,
  /// Diffusion proportional to the variance raised to the 3/2 power.
  ThreeHalves,
}
