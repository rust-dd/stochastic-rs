use stochastic_rs_core::simd_rng::SeedExt;

use super::Hkde;
use crate::params::VarianceBoundary;
use crate::traits::FloatExt;

impl<T: FloatExt, S: SeedExt, B> Hkde<T, S, B> {
  parameter_getters! {
    /// Drift rate (or risk-free rate minus dividend yield).
    mu: T,

    /// Mean-reversion speed of variance.
    kappa: T,

    /// Long-run variance level.
    theta: T,

    /// Volatility of variance (vol-of-vol).
    sigma_v: T,

    /// Correlation between price and variance Brownian motions.
    rho: T,

    /// Initial variance.
    v0: T,

    /// Jump intensity (Poisson rate).
    lambda: T,

    /// Probability of upward jump.
    p_up: T,

    /// Upward jump rate parameter (eta1 > 1 for finite expectation).
    eta1: T,

    /// Downward jump rate parameter (eta2 > 0).
    eta2: T,

    /// Grid points including the initial value, giving `n - 1` steps.
    n: usize,

    /// Initial spot.
    s0: T,

    /// Path horizon. `None` uses one time unit.
    t: Option<T>,

    /// Treatment of negative variance after a step. Feller’s condition is optional.
    boundary: VarianceBoundary,

    /// Seed source at its current stream position.
    seed: &S,
  }
}
