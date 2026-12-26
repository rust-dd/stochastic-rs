use stochastic_rs_core::simd_rng::SeedExt;

use super::MultifactorHeston;
use super::factor_drivers;
use super::validate_params;
use crate::params::VarianceBoundary;
use crate::traits::FloatExt;

impl<T: FloatExt, const K: usize, S: SeedExt, B> MultifactorHeston<T, K, S, B> {
  parameter_getters! {
    /// Initial spot.
    s0: T,

    /// Initial variance per factor.
    v0: &[T; K],

    /// Mean-reversion rate per factor.
    kappa: &[T; K],

    /// Long-run variance per factor.
    theta: &[T; K],

    /// Vol-of-vol per factor.
    sigma: &[T; K],

    /// Asset-variance correlation per factor, $\rho_k \in (-1, 1)$.
    rho: &[T; K],

    /// Drift of the stock (risk-neutral $r - q$ when pricing).
    mu: T,

    /// Grid points including the initial value, giving `n - 1` steps.
    n: usize,

    /// Path horizon. `None` uses one time unit.
    t: Option<T>,

    /// Euler boundary shared across all factors.
    boundary: VarianceBoundary,

    /// Seed source at its current stream position.
    seed: &S,
  }

  /// Apply a variance boundary after each Euler step. Defaults to full truncation.
  #[must_use]
  pub fn with_boundary(mut self, boundary: VarianceBoundary) -> Self {
    self.boundary = boundary;
    self
  }

  fn checked(self) -> Self {
    validate_params(
      self.s0,
      &self.v0,
      &self.kappa,
      &self.theta,
      &self.sigma,
      &self.rho,
      self.mu,
      self.n,
      self.t,
    );
    self
  }

  fn rebuild_drivers(self) -> Self {
    let mut model = self.checked();
    model.cgns = factor_drivers(&model.rho, model.n, model.t);
    model
  }

  /// Set a finite initial spot.
  #[must_use]
  pub fn with_s0(self, s0: T) -> Self {
    Self { s0, ..self }.checked()
  }

  /// Set finite, non-negative initial variances for all factors.
  #[must_use]
  pub fn with_v0(self, v0: [T; K]) -> Self {
    Self { v0, ..self }.checked()
  }

  /// Set finite, non-negative mean-reversion speeds for all factors.
  #[must_use]
  pub fn with_kappa(self, kappa: [T; K]) -> Self {
    Self { kappa, ..self }.checked()
  }

  /// Set finite, non-negative long-run variances for all factors.
  #[must_use]
  pub fn with_theta(self, theta: [T; K]) -> Self {
    Self { theta, ..self }.checked()
  }

  /// Set finite, non-negative volatilities of variance for all factors.
  #[must_use]
  pub fn with_sigma(self, sigma: [T; K]) -> Self {
    Self { sigma, ..self }.checked()
  }

  /// Rebuild the factor drivers. Each correlation must be strictly between -1 and 1.
  #[must_use]
  pub fn with_rho(self, rho: [T; K]) -> Self {
    Self { rho, ..self }.rebuild_drivers()
  }

  /// Set a finite stock drift.
  #[must_use]
  pub fn with_mu(self, mu: T) -> Self {
    Self { mu, ..self }.checked()
  }

  /// Rebuild the factor drivers for `n >= 2` grid points.
  #[must_use]
  pub fn with_points(self, n: usize) -> Self {
    Self { n, ..self }.rebuild_drivers()
  }

  /// Rebuild the factor drivers for a positive finite horizon. `None` uses one time unit.
  #[must_use]
  pub fn with_horizon(self, t: Option<T>) -> Self {
    Self { t, ..self }.rebuild_drivers()
  }

  /// Replace the stream without changing factor correlations.
  #[must_use]
  pub fn with_seed(self, seed: S) -> Self {
    Self { seed, ..self }
  }
}
