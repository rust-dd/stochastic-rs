use stochastic_rs_core::simd_rng::SeedExt;

use super::DoubleHeston;
use crate::params::VarianceBoundary;
use crate::traits::FloatExt;

/// One square-root variance process and its correlation with the corresponding spot shock.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(
  clippy::exhaustive_structs,
  reason = "factor literals label the variance and correlation coefficients"
)]
pub struct DoubleHestonFactor<T: FloatExt> {
  /// Initial variance.
  pub v0: T,
  /// Speed of reversion to the long-run variance.
  pub kappa: T,
  /// Long-run variance level.
  pub theta: T,
  /// Volatility of the variance.
  pub sigma: T,
  /// Correlation between this variance shock and its spot shock.
  pub rho: T,
}

impl<T: FloatExt> DoubleHestonFactor<T> {
  /// Panics unless all values are finite, `v0`, `kappa`, `theta`, `sigma` are nonnegative and
  /// `-1 <= rho <= 1`.
  pub fn new(v0: T, kappa: T, theta: T, sigma: T, rho: T) -> Self {
    require!(v0.is_finite(), v0);
    require!(v0 >= T::zero(), v0);
    require!(kappa.is_finite(), kappa);
    require!(kappa >= T::zero(), kappa);
    require!(theta.is_finite(), theta);
    require!(theta >= T::zero(), theta);
    require!(sigma.is_finite(), sigma);
    require!(sigma >= T::zero(), sigma);
    require!(rho.is_finite(), rho);
    require!((-T::one()..=T::one()).contains(&rho), rho);
    Self {
      v0,
      kappa,
      theta,
      sigma,
      rho,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> DoubleHeston<T, S, B> {
  parameter_getters! {
    /// Initial spot.
    s0: T,

    /// Initial variance of factor 1.
    v1_0: T,

    /// Initial variance of factor 2.
    v2_0: T,

    /// Mean-reversion speed of factor 1.
    kappa1: T,

    /// Long-run variance of factor 1.
    theta1: T,

    /// Volatility-of-variance of factor 1.
    sigma1: T,

    /// Spot-variance correlation for factor 1.
    rho1: T,

    /// Mean-reversion speed of factor 2.
    kappa2: T,

    /// Long-run variance of factor 2.
    theta2: T,

    /// Volatility-of-variance of factor 2.
    sigma2: T,

    /// Spot-variance correlation for factor 2.
    rho2: T,

    /// Drift of the stock price (risk-neutral drift = r - q).
    mu: T,

    /// Grid points including the initial value, giving `n - 1` steps.
    n: usize,

    /// Path horizon. `None` uses one time unit.
    t: Option<T>,

    /// Treatment of negative variance after a step. Feller’s condition is optional.
    boundary: VarianceBoundary,

    /// Seed source at its current stream position.
    seed: &S,
  }
}
