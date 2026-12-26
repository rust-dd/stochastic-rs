//! Parameters of [`Kou`] and the two streams used for diffusion and jumps.
use rand::distr::Distribution;
use stochastic_rs_core::simd_rng::SeedExt;

use super::Kou;
use crate::device::Cpu;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::process::cpoisson::JumpDriver;
use crate::traits::FloatExt;

impl<T, D, S: SeedExt> Kou<T, D, S>
where
  T: FloatExt,
  D: Distribution<T> + Send + Sync,
{
  /// Jumps of law `jump_dist` arrive at rate `lambda`, their seed a child of `seed`. Panics unless
  /// every parameter is finite, `lambda >= 0`, `n >= 2` and a given `t` is positive and finite.
  pub fn new(
    alpha: T,
    sigma: T,
    lambda: T,
    theta: T,
    jump_dist: D,
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    Self::check_alpha(alpha);
    Self::check_sigma(sigma);
    Self::check_lambda(lambda);
    Self::check_theta(theta);
    check_n(n);
    Self::check_x0(x0);
    check_t(t);
    Self {
      backend: Cpu,
      alpha,
      sigma,
      lambda,
      theta,
      n,
      x0,
      t,
      jumps: JumpDriver::new(jump_dist, &seed),
      seed,
    }
  }
}

impl<T, D, S: SeedExt, B> Kou<T, D, S, B>
where
  T: FloatExt,
  D: Distribution<T> + Send + Sync,
{
  parameter_getters! {
    /// Drift rate μ of the log-price (this field is named `alpha`, not the
    /// module header's jump-size rates η₁/η₂).
    alpha: T,

    /// Diffusion scale σ of the continuous (Brownian) component.
    sigma: T,

    /// Jump (Poisson) intensity λ, the one rate the sampler and the engine read.
    lambda: T,

    /// Jump-size compensator (an `E[Y−1]`-like term), subtracted from the drift scaled by `lambda`;
    /// not a mean-reversion level, which Kou's process does not have.
    theta: T,

    /// Number of points sampled along the Kou path.
    n: usize,

    /// Initial value; `None` starts at zero.
    x0: Option<T>,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// The diffusion's stream. Use [`Self::with_seed`] to restart both the diffusion and jumps.
    seed: &S,
  }

  fn check_alpha(alpha: T) {
    require!(alpha.is_finite(), alpha);
  }

  fn check_sigma(sigma: T) {
    require!(sigma.is_finite(), sigma);
  }

  fn check_theta(theta: T) {
    require!(theta.is_finite(), theta);
  }

  fn check_x0(x0: Option<T>) {
    require!(x0.is_none_or(|v| v.is_finite()), x0);
  }

  /// Sets the drift. Panics unless finite.
  #[must_use]
  pub fn with_alpha(mut self, alpha: T) -> Self {
    Self::check_alpha(alpha);
    self.alpha = alpha;
    self
  }

  /// Sets the diffusion scale. Panics unless finite.
  #[must_use]
  pub fn with_sigma(mut self, sigma: T) -> Self {
    Self::check_sigma(sigma);
    self.sigma = sigma;
    self
  }

  /// Sets the jump compensator. Panics unless finite.
  #[must_use]
  pub fn with_theta(mut self, theta: T) -> Self {
    Self::check_theta(theta);
    self.theta = theta;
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
    self
  }

  /// Sets the horizon. Panics if a supplied value is nonpositive or non-finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self
  }

  /// Restarts the diffusion and derives its jump stream as in [`Self::new`].
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.jumps.seed = seed.clone().derive();
    self.seed = seed;
    self
  }

  fn check_lambda(lambda: T) {
    require!(lambda.is_finite(), lambda);
    require!(lambda >= T::zero(), lambda);
  }

  /// Replace `lambda`; panics unless `lambda >= 0` and `lambda` is finite.
  pub fn with_lambda(mut self, lambda: T) -> Self {
    Self::check_lambda(lambda);
    self.lambda = lambda;
    self
  }

  /// Change the distribution of each jump size while keeping the Poisson intensity `lambda`.
  pub fn with_jump_law(mut self, law: D) -> Self {
    self.jumps.law = law;
    self
  }

  /// The jump-size law.
  pub fn jump_law(&self) -> &D {
    &self.jumps.law
  }
}
