//! Coefficients shared by the Duffie–Kan models with and without jumps.
//!
//! Reference: Duffie & Kan (1996), Math. Finance 6, 379–406, DOI 10.1111/j.1467-9965.1996.tb00123.x

use crate::traits::FloatExt;

/// One equation's drift `a*r + b*x + c`, diffusion multiplier and starting value.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(
  clippy::exhaustive_structs,
  reason = "factor literals label the drift and diffusion coefficients"
)]
pub struct DuffieKanFactor<T: FloatExt> {
  /// Coefficient of the short rate in this factor's drift.
  pub a: T,
  /// Coefficient of the auxiliary factor in this factor's drift.
  pub b: T,
  /// Constant drift per unit time.
  pub c: T,
  /// Multiplier of the shared affine diffusion loading.
  pub sigma: T,
  /// Initial value of this factor. `None` starts at zero.
  pub initial: Option<T>,
}

impl<T: FloatExt> DuffieKanFactor<T> {
  /// Panics if a supplied coefficient or initial value is nonfinite.
  pub fn new(a: T, b: T, c: T, sigma: T, initial: Option<T>) -> Self {
    require!(a.is_finite(), a);
    require!(b.is_finite(), b);
    require!(c.is_finite(), c);
    require!(sigma.is_finite(), sigma);
    require!(initial.is_none_or(|v| v.is_finite()), initial);
    Self {
      a,
      b,
      c,
      sigma,
      initial,
    }
  }
}

/// Shared diffusion loading `alpha*r + beta*x + gamma` and Brownian correlation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(
  clippy::exhaustive_structs,
  reason = "loading literals label both coefficients and the intercept"
)]
pub struct DuffieKanLoading<T: FloatExt> {
  /// Loading on the short rate.
  pub alpha: T,
  /// Loading on the auxiliary factor.
  pub beta: T,
  /// Constant term of the shared loading.
  pub gamma: T,
  /// Instantaneous correlation between the two Brownian drivers.
  pub rho: T,
}

impl<T: FloatExt> DuffieKanLoading<T> {
  /// Panics unless every coefficient is finite and `-1 <= rho <= 1`.
  pub fn new(alpha: T, beta: T, gamma: T, rho: T) -> Self {
    require!(alpha.is_finite(), alpha);
    require!(beta.is_finite(), beta);
    require!(gamma.is_finite(), gamma);
    require!(rho.is_finite(), rho);
    require!((-T::one()..=T::one()).contains(&rho), rho);
    Self {
      alpha,
      beta,
      gamma,
      rho,
    }
  }
}
