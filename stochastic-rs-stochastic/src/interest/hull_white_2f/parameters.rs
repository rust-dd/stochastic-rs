//! Inputs of the two-factor Hull–White process and its correlated increments.
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use super::HullWhite2F;
use crate::device::Cpu;
use crate::noise::cgns::Cgns;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::Fn1D;

impl<T: FloatExt, S: SeedExt> HullWhite2F<T, S> {
  /// Panics unless `-1 <= rho <= 1`, `n >= 2`, a given `t` is positive and finite, and every
  /// parameter is finite.
  pub fn new(
    theta: impl Into<Fn1D<T>>,
    a: T,
    sigma1: T,
    sigma2: T,
    rho: T,
    b: T,
    x0: Option<T>,
    t: Option<T>,
    n: usize,
    seed: S,
  ) -> Self {
    Self::check_a(a);
    Self::check_sigma1(sigma1);
    Self::check_sigma2(sigma2);
    Self::check_rho(rho);
    Self::check_b(b);
    Self::check_x0(x0);
    check_t(t);
    check_n(n);
    Self {
      backend: Cpu,
      theta: theta.into(),
      a,
      sigma1,
      sigma2,
      rho,
      b,
      x0,
      t,
      n,
      seed,
      cgns: Cgns::new(rho, n - 1, t, Unseeded),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> HullWhite2F<T, S, B> {
  parameter_getters! {
    /// Time-dependent drift target $\theta(t)$, fitted to the initial term structure, as
    /// `HullWhite::theta` in the single-factor model.
    theta: &Fn1D<T>,

    /// Mean-reversion speed $a$ of the primary state variable.
    a: T,

    /// Diffusion/noise scale for factor 1.
    sigma1: T,

    /// Diffusion/noise scale for factor 2.
    sigma2: T,

    /// Instantaneous correlation ρ between the two driving Brownian motions
    /// `dW1`/`dW2`.
    rho: T,

    /// Mean-reversion speed b of the auxiliary factor u_t, multiplying `-u_{t-1}` in its drift;
    /// the diffusion terms are `sigma1` and `sigma2`.
    b: T,

    /// Initial value; `None` starts at zero.
    x0: Option<T>,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Number of points sampled along each of the `r`/`u` paths.
    n: usize,

    /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  fn check_a(a: T) {
    require!(a.is_finite(), a);
  }

  fn check_sigma1(sigma1: T) {
    require!(sigma1.is_finite(), sigma1);
  }

  fn check_sigma2(sigma2: T) {
    require!(sigma2.is_finite(), sigma2);
  }

  fn check_rho(rho: T) {
    require!(rho.is_finite(), rho);
  }

  fn check_b(b: T) {
    require!(b.is_finite(), b);
  }

  fn check_x0(x0: Option<T>) {
    require!(x0.is_none_or(|v| v.is_finite()), x0);
  }

  /// Sets the time-dependent drift target.
  #[must_use]
  pub fn with_theta(mut self, theta: impl Into<Fn1D<T>>) -> Self {
    self.theta = theta.into();
    self
  }

  /// Sets the primary mean-reversion speed. Panics unless finite.
  #[must_use]
  pub fn with_a(mut self, a: T) -> Self {
    Self::check_a(a);
    self.a = a;
    self
  }

  /// Sets the first diffusion scale. Panics unless finite.
  #[must_use]
  pub fn with_sigma1(mut self, sigma1: T) -> Self {
    Self::check_sigma1(sigma1);
    self.sigma1 = sigma1;
    self
  }

  /// Sets the second diffusion scale. Panics unless finite.
  #[must_use]
  pub fn with_sigma2(mut self, sigma2: T) -> Self {
    Self::check_sigma2(sigma2);
    self.sigma2 = sigma2;
    self
  }

  /// Rebuilds the paired noise. Panics unless `rho` is finite and in `[-1, 1]`.
  #[must_use]
  pub fn with_rho(mut self, rho: T) -> Self {
    Self::check_rho(rho);
    self.cgns = Cgns::new(rho, self.n - 1, self.t, Unseeded);
    self.rho = rho;
    self
  }

  /// Sets the auxiliary mean-reversion speed. Panics unless finite.
  #[must_use]
  pub fn with_b(mut self, b: T) -> Self {
    Self::check_b(b);
    self.b = b;
    self
  }

  /// Sets the initial value. Panics if a supplied value is non-finite.
  #[must_use]
  pub fn with_x0(mut self, x0: Option<T>) -> Self {
    Self::check_x0(x0);
    self.x0 = x0;
    self
  }

  /// Sets the number of grid points. Panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.cgns = Cgns::new(self.rho, self.n - 1, self.t, Unseeded);
    self
  }

  /// Sets the horizon. Panics if a supplied value is nonpositive or non-finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.cgns = Cgns::new(self.rho, self.n - 1, self.t, Unseeded);
    self
  }

  /// Replaces the sampling seed.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}
