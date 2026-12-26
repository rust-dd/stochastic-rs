use stochastic_rs_core::simd_rng::SeedExt;

use super::Heston2D;
use super::cholesky_4x4;
use super::validate_params;
use super::warn_on_feller_violation;
use crate::params::VarianceBoundary;
use crate::traits::FloatExt;

impl<T: FloatExt, S: SeedExt, B> Heston2D<T, S, B> {
  parameter_getters! {
    /// Initial log-prices `[x_1(0), x_2(0)]`.
    x0: &[T; 2],

    /// Initial variances `[v_1(0), v_2(0)]`, strictly positive as in the MATLAB source.
    v0: &[T; 2],

    /// Drifts `[μ_1, μ_2]` of the log-price processes.
    mu: &[T; 2],

    /// Long-run variances `[θ_1, θ_2]`.
    theta: &[T; 2],

    /// Mean-reversion speeds `[κ_1, κ_2]`.
    kappa: &[T; 2],

    /// Volatility-of-volatilities `[σ_1, σ_2]`.
    sigma: &[T; 2],

    /// Correlations in MATLAB `Heston2D.m` order `[ρ(Z_1,Z_2), ρ(Z_1,W_1), ρ(Z_1,W_2), ρ(Z_2,W_1),
    /// ρ(Z_2,W_2), ρ(W_1,W_2)]`.
    rho: &[T; 6],

    /// Grid points including the initial value, giving `n - 1` steps.
    n: usize,

    /// Path horizon. `None` uses one time unit.
    t: Option<T>,

    /// Treatment of negative variance after a step. Feller’s condition is optional.
    boundary: VarianceBoundary,

    /// Seed source at its current stream position.
    seed: &S,
  }

  fn checked(self) -> Self {
    validate_params(
      &self.x0,
      &self.v0,
      &self.mu,
      &self.theta,
      &self.kappa,
      &self.sigma,
      &self.rho,
      self.n,
      self.t,
    );
    self
  }

  fn checked_variance(self) -> Self {
    let model = self.checked();
    warn_on_feller_violation(&model.kappa, &model.theta, &model.sigma, model.boundary);
    model
  }

  /// Set finite initial log-prices for both assets.
  #[must_use]
  pub fn with_x0(self, x0: [T; 2]) -> Self {
    Self { x0, ..self }.checked()
  }

  /// Set finite, strictly positive initial variances for both assets.
  #[must_use]
  pub fn with_v0(self, v0: [T; 2]) -> Self {
    Self { v0, ..self }.checked()
  }

  /// Set finite drifts for both log-prices.
  #[must_use]
  pub fn with_mu(self, mu: [T; 2]) -> Self {
    Self { mu, ..self }.checked()
  }

  /// Set finite, non-negative long-run variances for both assets.
  #[must_use]
  pub fn with_theta(self, theta: [T; 2]) -> Self {
    Self { theta, ..self }.checked_variance()
  }

  /// Set finite, non-negative mean-reversion speeds for both assets.
  #[must_use]
  pub fn with_kappa(self, kappa: [T; 2]) -> Self {
    Self { kappa, ..self }.checked_variance()
  }

  /// Set finite, non-negative volatilities of variance for both assets.
  #[must_use]
  pub fn with_sigma(self, sigma: [T; 2]) -> Self {
    Self { sigma, ..self }.checked_variance()
  }

  /// Refactor the four drivers. The six correlations must form a positive semidefinite matrix.
  #[must_use]
  pub fn with_rho(self, rho: [T; 6]) -> Self {
    let mut model = Self { rho, ..self }.checked();
    model.chol = cholesky_4x4(rho);
    model
  }

  /// Set the grid size, including the initial point. Panics for `n < 2`.
  #[must_use]
  pub fn with_points(self, n: usize) -> Self {
    Self { n, ..self }.checked()
  }

  /// Set a positive finite horizon. `None` uses one time unit.
  #[must_use]
  pub fn with_horizon(self, t: Option<T>) -> Self {
    Self { t, ..self }.checked()
  }

  /// Apply the same variance boundary to both assets.
  #[must_use]
  pub fn with_boundary(self, boundary: VarianceBoundary) -> Self {
    Self { boundary, ..self }.checked_variance()
  }

  /// Replace the stream without refactoring the correlation matrix.
  #[must_use]
  pub fn with_seed(self, seed: S) -> Self {
    Self { seed, ..self }
  }
}
