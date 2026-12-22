//! Lévy Fourier models (Variance Gamma, CGMY, Merton, Kou, Normal Inverse Gaussian); the jump
//! part's cumulants are `κₙ = λtE[Yⁿ]`.
//! Reference: Cont & Tankov (2004), Chapman & Hall/CRC, Prop. 3.13, DOI 10.1201/9780203485217

use num_complex::Complex64;

use super::Cumulants;
use super::FourierModelExt;
use super::exp_remainder_over_square;
use super::expm1_complex;
use crate::error::check_finite;
use crate::error::check_nonnegative;
use crate::error::check_positive;

mod cgmy;

pub use cgmy::CgmyFourier;

/// The first `(name, value, predicate, holds)` that fails, worded as a constructor panic.
fn first_violation(checks: &[(&str, f64, &str, bool)]) -> Option<String> {
  let (name, value, predicate, _) = checks.iter().find(|check| !check.3)?;
  Some(format!(
    "{name} must satisfy `{predicate}`, got {name} = {value:?}"
  ))
}

/// Variance Gamma model for Fourier pricing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VarianceGammaFourier {
  pub(crate) sigma: f64,
  pub(crate) theta: f64,
  pub(crate) nu: f64,
}

impl VarianceGammaFourier {
  /// Panics unless the inputs are finite, σ ≥ 0, ν > 0 and the exponential moment exists,
  /// i.e. 1 − θν − σ²ν/2 > 0.
  pub fn new(sigma: f64, theta: f64, nu: f64) -> Self {
    check_nonnegative("sigma", sigma);
    check_finite("theta", theta);
    check_positive("nu", nu);
    let margin = 1.0 - theta * nu - 0.5 * sigma.powi(2) * nu;
    assert!(
      margin > 0.0,
      "margin must satisfy `1.0 - theta * nu - 0.5 * sigma.powi(2) * nu > 0.0`, got margin = {margin:?}"
    );
    Self { sigma, theta, nu }
  }

  checked_inputs! {
    /// Volatility in units per square root of time.
    sigma: f64 => with_sigma,
    /// Brownian drift per unit of gamma time.
    theta: f64 => with_theta,
    /// Variance rate of the gamma clock.
    nu: f64 => with_nu,
  }

  /// Martingale drift `ω = ln(1 − θν − σ²ν/2)/ν`, which sets `E[e^{X_t}] = 1`.
  fn compensator(&self) -> f64 {
    (1.0 / self.nu) * (1.0 - self.nu * self.theta - 0.5 * self.nu * self.sigma.powi(2)).ln()
  }
}

impl FourierModelExt for VarianceGammaFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let i = Complex64::i();
    let omega = self.compensator();
    let inner = Complex64::new(1.0, 0.0) - i * self.theta * self.nu * xi
      + Complex64::new(0.5 * self.sigma.powi(2) * self.nu, 0.0) * xi * xi;
    let psi = -inner.ln() / self.nu;
    (i * xi * (omega * t) + psi * t).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    Cumulants {
      c1: (self.theta + self.compensator()) * t,
      c2: (self.sigma.powi(2) + self.nu * self.theta.powi(2)) * t,
      c4: Some(
        3.0
          * (self.sigma.powi(4) * self.nu
            + 2.0 * self.theta.powi(4) * self.nu.powi(3)
            + 4.0 * self.sigma.powi(2) * self.theta.powi(2) * self.nu.powi(2))
          * t,
      ),
    }
  }
}

/// Merton jump-diffusion model for Fourier pricing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MertonJdFourier {
  pub(crate) sigma: f64,
  pub(crate) lambda: f64,
  pub(crate) mu_j: f64,
  pub(crate) sigma_j: f64,
}

impl MertonJdFourier {
  /// Panics on non-finite inputs, negative diffusion or jump volatility, or negative intensity.
  pub fn new(sigma: f64, lambda: f64, mu_j: f64, sigma_j: f64) -> Self {
    check_nonnegative("sigma", sigma);
    let model = Self {
      sigma,
      lambda,
      mu_j,
      sigma_j,
    };
    if let Some(reason) = model.jump_violation() {
      panic!("{reason}");
    }
    model
  }

  checked_inputs! {
    /// Volatility in units per square root of time.
    sigma: f64 => with_sigma,
    /// Intensity of jumps per unit time.
    lambda: f64 => with_lambda,
    /// Mean of a log jump conditional on an arrival.
    mu_j: f64 => with_mu_j,
    /// Standard deviation of a log jump conditional on an arrival.
    sigma_j: f64 => with_sigma_j,
  }

  pub(super) fn jump_violation(&self) -> Option<String> {
    let Self {
      lambda,
      mu_j,
      sigma_j,
      ..
    } = *self;
    first_violation(&[
      (
        "lambda",
        lambda,
        "lambda.is_finite() && lambda >= 0.0",
        lambda.is_finite() && lambda >= 0.0,
      ),
      ("mu_j", mu_j, "mu_j.is_finite()", mu_j.is_finite()),
      (
        "sigma_j",
        sigma_j,
        "sigma_j.is_finite() && sigma_j >= 0.0",
        sigma_j.is_finite() && sigma_j >= 0.0,
      ),
    ])
  }

  fn exp_remainder(z: Complex64) -> Complex64 {
    z * z * exp_remainder_over_square(z)
  }

  /// Compensated Lévy exponent λ(E[e^{iξJ}] − 1 − iξ(E[e^J] − 1)).
  pub(super) fn compensated_jump_exponent(&self, xi: Complex64) -> Complex64 {
    let iu = Complex64::i() * xi;
    let half_var = 0.5 * self.sigma_j.powi(2);
    let a = self.mu_j + half_var;
    let z = iu * (self.mu_j + half_var * iu);
    if a.abs() < 0.01 && z.norm_sqr() < 1e-4 {
      // Cancel the linear terms analytically before multiplying by the jump intensity.
      let quadratic = -half_var * xi * (xi + Complex64::i());
      return self.lambda
        * (quadratic + Self::exp_remainder(z) - iu * Self::exp_remainder(a.into()));
    }
    // At ξ = −i use the compensator's own expm1. For Re z < −½ the subtraction is safe.
    let jump = if z.im == 0.0 {
      Complex64::from(z.re.exp_m1())
    } else if z.re < -0.5 {
      z.exp() - 1.0
    } else {
      expm1_complex(z)
    };
    self.lambda * (jump - iu * a.exp_m1())
  }
}

impl FourierModelExt for MertonJdFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let diffusion = -0.5 * self.sigma.powi(2) * xi * (xi + Complex64::i());
    ((diffusion + self.compensated_jump_exponent(xi)) * t).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    let half_var = 0.5 * self.sigma_j.powi(2);
    let a = self.mu_j + half_var;
    let mean = if a.abs() < 0.01 {
      -half_var - Self::exp_remainder(a.into()).re
    } else {
      self.mu_j - a.exp_m1()
    };
    Cumulants {
      c1: (-0.5 * self.sigma.powi(2) + self.lambda * mean) * t,
      c2: (self.sigma.powi(2) + self.lambda * (self.mu_j.powi(2) + self.sigma_j.powi(2))) * t,
      c4: Some(
        self.lambda
          * t
          * (self.mu_j.powi(4)
            + 6.0 * self.mu_j.powi(2) * self.sigma_j.powi(2)
            + 3.0 * self.sigma_j.powi(4)),
      ),
    }
  }
}

/// Kou double-exponential jump-diffusion model for Fourier pricing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct KouFourier {
  pub(crate) sigma: f64,
  pub(crate) lambda: f64,
  pub(crate) p_up: f64,
  pub(crate) eta1: f64,
  pub(crate) eta2: f64,
}

impl KouFourier {
  /// Panics unless inputs are finite, σ and λ are nonnegative, p ∈ `[0, 1]` and rates positive.
  /// Active upward jumps require η₁ > 1. The compensator is singular at η₁ = 1 even if λp = 0.
  pub fn new(sigma: f64, lambda: f64, p_up: f64, eta1: f64, eta2: f64) -> Self {
    check_nonnegative("sigma", sigma);
    let model = Self {
      sigma,
      lambda,
      p_up,
      eta1,
      eta2,
    };
    if let Some(reason) = model.jump_violation(lambda > 0.0 && p_up > 0.0) {
      panic!("{reason}");
    }
    model
  }

  checked_inputs! {
    /// Volatility in units per square root of time.
    sigma: f64 => with_sigma,
    /// Intensity of jumps per unit time.
    lambda: f64 => with_lambda,
    /// Conditional probability of an upward jump.
    p_up: f64 => with_p_up,
    /// Exponential decay rate for upward jumps.
    eta1: f64 => with_eta1,
    /// Exponential decay rate for downward jumps.
    eta2: f64 => with_eta2,
  }

  pub(super) fn jump_violation(&self, require_up_moment: bool) -> Option<String> {
    let Self {
      lambda,
      p_up,
      eta1,
      eta2,
      ..
    } = *self;
    let up_rate = if require_up_moment {
      (
        "eta1.is_finite() && eta1 > 1.0",
        eta1.is_finite() && eta1 > 1.0,
      )
    } else {
      (
        "eta1.is_finite() && eta1 > 0.0 && eta1 != 1.0",
        eta1.is_finite() && eta1 > 0.0 && eta1 != 1.0,
      )
    };
    first_violation(&[
      (
        "lambda",
        lambda,
        "lambda.is_finite() && lambda >= 0.0",
        lambda.is_finite() && lambda >= 0.0,
      ),
      (
        "p_up",
        p_up,
        "(0.0..=1.0).contains(&p_up)",
        (0.0..=1.0).contains(&p_up),
      ),
      ("eta1", eta1, up_rate.0, up_rate.1),
      (
        "eta2",
        eta2,
        "eta2.is_finite() && eta2 > 0.0",
        eta2.is_finite() && eta2 > 0.0,
      ),
    ])
  }

  /// Martingale drift `ω = −σ²/2 − λ(pη₁/(η₁ − 1) + (1 − p)η₂/(η₂ + 1) − 1)`.
  pub(super) fn compensator(&self) -> f64 {
    let p = self.p_up;
    let up0 = p * self.eta1 / (self.eta1 - 1.0);
    let dn0 = (1.0 - p) * self.eta2 / (self.eta2 + 1.0);
    let m = self.lambda * (up0 + dn0 - 1.0);
    -0.5 * self.sigma.powi(2) - m
  }

  /// Lévy exponent of the jumps alone, `λ(E[e^{iξJ}] − 1)`.
  pub(super) fn jump_exponent(&self, xi: Complex64) -> Complex64 {
    let i = Complex64::i();
    let p = self.p_up;
    let up = p * self.eta1 / (Complex64::new(self.eta1, 0.0) - i * xi);
    let dn = (1.0 - p) * self.eta2 / (Complex64::new(self.eta2, 0.0) + i * xi);
    self.lambda * (up + dn - 1.0)
  }
}

impl FourierModelExt for KouFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let i = Complex64::i();
    let omega = self.compensator();

    let diffusion = Complex64::new(-0.5 * self.sigma.powi(2), 0.0) * xi * xi;
    (i * xi * omega * t + (diffusion + self.jump_exponent(xi)) * t).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    let p = self.p_up;
    let c1_jump = self.lambda * (p / self.eta1 - (1.0 - p) / self.eta2);
    let c2_jump = self.lambda * (2.0 * p / self.eta1.powi(2) + 2.0 * (1.0 - p) / self.eta2.powi(2));
    Cumulants {
      c1: (self.compensator() + c1_jump) * t,
      c2: (self.sigma.powi(2) + c2_jump) * t,
      c4: Some(
        24.0
          * self.lambda
          * t
          * (self.p_up / self.eta1.powi(4) + (1.0 - self.p_up) / self.eta2.powi(4)),
      ),
    }
  }
}

/// Normal Inverse Gaussian Lévy model, martingale-corrected to `E[S_T] = S₀e^{(r−q)T}`; `α > 0`
/// tail heaviness, `β ∈ (−α, α)` skew, `δ > 0` scale.
///
/// $$
/// \psi(\xi) = \delta\bigl(\sqrt{\alpha^2 - \beta^2}
///                          - \sqrt{\alpha^2 - (\beta + i\xi)^2}\bigr).
/// $$
///
/// Reference: Barndorff-Nielsen (1997), Scand. J. Stat. 24, 1–13
/// Reference: Schoutens (2003), Lévy Processes in Finance, §5.3
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NigFourier {
  pub(crate) alpha: f64,
  pub(crate) beta: f64,
  pub(crate) delta: f64,
}

impl NigFourier {
  /// Panics unless all inputs are finite, δ > 0, α > |β| and α ≥ |β + 1|. The last condition
  /// admits the boundary where the exponential moment is still finite.
  pub fn new(alpha: f64, beta: f64, delta: f64) -> Self {
    check_positive("alpha", alpha);
    check_finite("beta", beta);
    assert!(
      alpha > beta.abs() && alpha >= (beta + 1.0).abs(),
      "alpha must satisfy `alpha > beta.abs() && alpha >= (beta + 1.0).abs()`, got alpha = {alpha:?}, beta = {beta:?}"
    );
    check_positive("delta", delta);
    Self { alpha, beta, delta }
  }

  checked_inputs! {
    /// Tail heaviness ($\alpha > 0$).
    alpha: f64 => with_alpha,
    /// Skewness ($-\alpha < \beta < \alpha$).
    beta: f64 => with_beta,
    /// Scale ($\delta > 0$).
    delta: f64 => with_delta,
  }

  /// Martingale drift `ω = −δ(√(α² − β²) − √(α² − (β + 1)²))`, which sets `E[e^{X_t}] = 1`.
  fn compensator(&self) -> f64 {
    let a2 = self.alpha * self.alpha;
    let base = (a2 - self.beta * self.beta).sqrt();
    -self.delta * (base - (a2 - (self.beta + 1.0).powi(2)).sqrt())
  }
}

impl FourierModelExt for NigFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let i = Complex64::i();
    let alpha = self.alpha;
    let beta = self.beta;
    let delta = self.delta;
    let a2 = alpha * alpha;

    let base = (a2 - beta * beta).sqrt();
    let shifted = Complex64::new(beta, 0.0) + i * xi;
    let branch = (Complex64::new(a2, 0.0) - shifted * shifted).sqrt();
    let psi = delta * (Complex64::new(base, 0.0) - branch);

    (i * xi * self.compensator() * t + psi * t).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    let alpha = self.alpha;
    let beta = self.beta;
    let delta = self.delta;
    let a2 = alpha * alpha;
    let b2 = beta * beta;
    let denom = (a2 - b2).sqrt();
    let denom3 = denom.powi(3);
    let c1 = (delta * beta / denom + self.compensator()) * t;
    let c2 = delta * a2 / denom3 * t;
    let c4 = 3.0 * delta * a2 * (a2 + 4.0 * b2) / (a2 - b2).powf(3.5) * t;
    Cumulants {
      c1,
      c2,
      c4: Some(c4),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// κ₄ = λ t E[Y⁴] (Cont & Tankov 2004, Prop. 3.13), pinned to mpmath's 4th derivative at 0 of
  /// each model's own log-chf.
  #[test]
  fn merton_and_kou_fourth_cumulants_are_the_jump_moments() {
    let merton = |sigma, lambda, mu_j, sigma_j, t| {
      let model = MertonJdFourier {
        sigma,
        lambda,
        mu_j,
        sigma_j,
      };
      model.cumulants(t).c4.unwrap()
    };
    let kou = |sigma, lambda, p_up, eta1, eta2, t| {
      let model = KouFourier {
        sigma,
        lambda,
        p_up,
        eta1,
        eta2,
      };
      model.cumulants(t).c4.unwrap()
    };
    for (got, want) in [
      (merton(0.2, 0.5, -0.1, 0.15, 2.0), 0.00296875),
      (merton(0.12, 0.4, -0.12, 0.18, 1.0), 0.0024624),
      (kou(0.2, 0.8, 0.4, 10.0, 5.0, 1.5), 0.0288),
      (kou(0.15, 3.0, 0.2, 25.0, 10.0, 1.0), 0.005796864),
    ] {
      assert!(
        ((got - want) / want).abs() < 1e-14,
        "c4 = {got}, mpmath {want}"
      );
    }
  }
}
