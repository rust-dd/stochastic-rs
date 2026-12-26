//! Hybrid Heston-with-jumps Fourier models: HKDE (Kou jumps) and Bates
//! (lognormal Merton jumps).

use num_complex::Complex64;

use super::Cumulants;
use super::FourierModelExt;
use super::KouFourier;
use super::MertonJdFourier;
use super::factor_cd;
use super::heston_cumulants;
use crate::pricing::heston::HestonParams;

/// Hkde model parameters — Heston stochastic volatility augmented by a
/// Kou double-exponential jump component.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HkdeParams {
  pub(crate) v0: f64,
  pub(crate) kappa: f64,
  pub(crate) theta: f64,
  pub(crate) sigma: f64,
  pub(crate) rho: f64,
  pub(crate) lambda: f64,
  pub(crate) p_up: f64,
  pub(crate) eta1: f64,
  pub(crate) eta2: f64,
}

impl HkdeParams {
  /// Panics on invalid Heston parameters or non-finite or out-of-domain
  /// Kou jump inputs (`λ ≥ 0, p ∈ [0, 1], η₁ > 1, η₂ > 0`).
  #[track_caller]
  pub fn new(heston: HestonParams, lambda: f64, p_up: f64, eta1: f64, eta2: f64) -> Self {
    let HestonParams {
      v0,
      kappa,
      theta,
      sigma,
      rho,
    } = heston;
    Self {
      v0,
      kappa,
      theta,
      sigma,
      rho,
      lambda,
      p_up,
      eta1,
      eta2,
    }
    .checked()
  }

  checked_inputs! {
    |p| p.checked();
    /// Initial variance $v_0$.
    v0: f64 => with_v0,
    /// Mean-reversion speed $\kappa$.
    kappa: f64 => with_kappa,
    /// Long-run variance $\theta$.
    theta: f64 => with_theta,
    /// Volatility of variance $\sigma$.
    sigma: f64 => with_sigma,
    /// Correlation $\rho$ between the price and variance Brownian motions.
    rho: f64 => with_rho,
    /// Poisson jump intensity $\lambda$.
    lambda: f64 => with_lambda,
    /// Probability $p$ of an upward jump.
    p_up: f64 => with_p_up,
    /// Upward jump rate $\eta_1>1$.
    eta1: f64 => with_eta1,
    /// Downward jump rate $\eta_2>0$.
    eta2: f64 => with_eta2,
  }

  fn heston(&self) -> HestonParams {
    HestonParams::from_array([self.v0, self.kappa, self.theta, self.sigma, self.rho])
  }

  /// The jumps as a Kou model without diffusion: its compensator is `−λk̄`, `k̄ = E[e^J] − 1`.
  fn jumps(&self) -> KouFourier {
    KouFourier {
      sigma: 0.0,
      lambda: self.lambda,
      p_up: self.p_up,
      eta1: self.eta1,
      eta2: self.eta2,
    }
  }

  #[track_caller]
  fn checked(self) -> Self {
    if let Some(reason) = self.violation() {
      panic!("{reason}");
    }
    self
  }

  /// The first of [`HkdeFourier::new`]'s checks these values fail, in its panic's words.
  pub(crate) fn violation(&self) -> Option<String> {
    self
      .heston()
      .violation()
      // HKDE requires the upward moment even when its intensity is zero.
      .or_else(|| self.jumps().jump_violation(true))
  }
}

/// Heston plus Kou double-exponential jumps (HKDE) for Fourier pricing, `J_t` Kou with up and down
/// rates `η₁`, `η₂` and up probability `p`.
///
/// $$
/// dS_t = (r-q)S_t\\,dt + \sqrt{v_t}\\,S_t\\,dW_t^S + J_t\\,S_t\\,dN_t
/// $$
/// $$
/// dv_t = \kappa(\theta-v_t)\\,dt + \sigma\sqrt{v_t}\\,dW_t^v
/// $$
///
/// Reference: Kirkby, PROJ, <https://github.com/jkirkby3/PROJ_Option_Pricing_Matlab>
#[derive(Debug, Clone)]
pub struct HkdeFourier {
  params: HkdeParams,
}

impl HkdeFourier {
  /// Panics unless every value is finite, `v0, θ, λ ≥ 0`, `σ > 0`, `ρ ∈ [−1, 1]`, `p ∈ [0, 1]`,
  /// `η1 > 1` and `η2 > 0`.
  #[track_caller]
  pub fn new(params: HkdeParams) -> Self {
    Self {
      params: params.checked(),
    }
  }

  /// For the fit, whose trial point may sit outside the domain and must price NaN, not panic.
  pub(crate) fn unchecked(params: HkdeParams) -> Self {
    Self { params }
  }

  /// Parameters held by this model or returned by the fit.
  pub fn params(&self) -> HkdeParams {
    self.params
  }
}

impl FourierModelExt for HkdeFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let (c_heston, d_heston) = factor_cd(&self.params.heston(), t, xi);
    let jumps = self.params.jumps();
    let drift = Complex64::i() * xi * jumps.compensator() * t;
    (c_heston + d_heston * self.params.v0 + drift + jumps.jump_exponent(xi) * t).exp()
  }

  /// The Heston factor and the compensated jumps are independent, so their cumulants add.
  fn cumulants(&self, t: f64) -> Cumulants {
    heston_cumulants(&self.params.heston(), t).plus(self.params.jumps().cumulants(t))
  }
}

/// SVJ / Bates model parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SvjParams {
  pub(crate) v0: f64,
  pub(crate) kappa: f64,
  pub(crate) theta: f64,
  pub(crate) sigma: f64,
  pub(crate) rho: f64,
  pub(crate) lambda: f64,
  pub(crate) mu_j: f64,
  pub(crate) sigma_j: f64,
}

impl SvjParams {
  /// Panics on invalid Heston parameters, non-finite lognormal jump inputs or negative
  /// jump intensity or volatility.
  #[track_caller]
  pub fn new(heston: HestonParams, lambda: f64, mu_j: f64, sigma_j: f64) -> Self {
    let HestonParams {
      v0,
      kappa,
      theta,
      sigma,
      rho,
    } = heston;
    Self {
      v0,
      kappa,
      theta,
      sigma,
      rho,
      lambda,
      mu_j,
      sigma_j,
    }
    .checked()
  }

  checked_inputs! {
    |p| p.checked();
    /// Initial variance $v_0$.
    v0: f64 => with_v0,
    /// Mean-reversion speed $\kappa$.
    kappa: f64 => with_kappa,
    /// Long-run variance $\theta$.
    theta: f64 => with_theta,
    /// Volatility of variance $\sigma$.
    sigma: f64 => with_sigma,
    /// Correlation $\rho$ between price and variance Brownian motions.
    rho: f64 => with_rho,
    /// Jump intensity $\lambda$ (Poisson arrival rate).
    lambda: f64 => with_lambda,
    /// Mean log-jump size $\mu_J$.
    mu_j: f64 => with_mu_j,
    /// Jump-size volatility $\sigma_J$.
    sigma_j: f64 => with_sigma_j,
  }

  #[track_caller]
  fn checked(self) -> Self {
    if let Some(reason) = self.violation() {
      panic!("{reason}");
    }
    self
  }

  /// The first of [`BatesFourier::new`]'s checks these values fail, in its panic's words.
  pub(crate) fn violation(&self) -> Option<String> {
    self
      .heston()
      .violation()
      .or_else(|| self.jumps().jump_violation())
  }
}

/// Bates / Stochastic Volatility with Jumps (SVJ) model for Fourier pricing.
///
/// Heston + Merton log-normal jumps:
///
/// $$
/// dS = (r-q)S\\,dt + \sqrt{v}\\,S\\,dW^S + (e^J - 1)S\\,dN_t,
/// \quad dv = \kappa(\theta - v)\\,dt + \sigma\sqrt{v}\\,dW^v
/// $$
///
/// Reference: Bates (1996), Rev. Financ. Stud. 9(1), 69–107, DOI 10.1093/rfs/9.1.69
#[derive(Debug, Clone)]
pub struct BatesFourier {
  params: SvjParams,
}

impl BatesFourier {
  /// Panics unless every value is finite, `v0, θ, λ, σ_J ≥ 0`, `σ > 0` and `ρ ∈ [−1, 1]`.
  #[track_caller]
  pub fn new(params: SvjParams) -> Self {
    Self {
      params: params.checked(),
    }
  }

  /// Parameters held by this model or returned by the fit.
  pub fn params(&self) -> SvjParams {
    self.params
  }
}

impl SvjParams {
  /// Log characteristic function of ln(S/F), also for unvalidated calibration trials.
  pub(crate) fn log_chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let (c, d) = factor_cd(&self.heston(), t, xi);
    c + d * self.v0 + t * self.jumps().compensated_jump_exponent(xi)
  }

  fn heston(&self) -> HestonParams {
    HestonParams::from_array([self.v0, self.kappa, self.theta, self.sigma, self.rho])
  }

  /// The jumps as a Merton model without diffusion: its compensator is `−λk̄`, `k̄ = E[e^J] − 1`.
  fn jumps(&self) -> MertonJdFourier {
    MertonJdFourier {
      sigma: 0.0,
      lambda: self.lambda,
      mu_j: self.mu_j,
      sigma_j: self.sigma_j,
    }
  }
}

impl FourierModelExt for BatesFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    self.params.log_chf(t, xi).exp()
  }

  /// The Heston factor and the compensated jumps are independent, so their cumulants add.
  fn cumulants(&self, t: f64) -> Cumulants {
    heston_cumulants(&self.params.heston(), t).plus(self.params.jumps().cumulants(t))
  }
}
