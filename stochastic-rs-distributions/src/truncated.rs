//! The normal, exponential, beta and gamma laws restricted to `[lower, upper]` and renormalised
//! there.

mod beta;
mod exp;
mod gamma;
mod local;
mod normal;
mod quadrature;

pub use beta::SimdTruncatedBeta;
pub use exp::SimdTruncatedExp;
#[doc(hidden)]
pub use exp::TruncatedExpState;
pub use gamma::SimdTruncatedGamma;
pub use normal::SimdTruncatedNormal;
#[doc(hidden)]
pub use normal::TruncatedNormalState;

// Inverting the standardised law can miss a stored endpoint by a few ulps.
fn quantile<T: crate::traits::RealExt>(
  p: f64,
  lower: T,
  upper: T,
  interior: impl FnOnce(f64, f64) -> Option<f64>,
) -> Option<f64> {
  if !(0.0..=1.0).contains(&p) {
    return Some(f64::NAN);
  }
  if p == 0.0 {
    return lower.to_f64();
  }
  if p == 1.0 {
    return upper.to_f64();
  }
  interior(lower.to_f64()?, upper.to_f64()?)
}
