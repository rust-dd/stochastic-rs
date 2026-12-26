use stochastic_rs_core::simd_rng::SeedExt;

use super::DoubleHeston;
use crate::params::VarianceBoundary;
use crate::traits::FloatExt;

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
