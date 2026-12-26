//! Seeded Monte Carlo estimation under correlated Heston dynamics.

use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::mc::McEstimate;

use super::TerminalPayoff;
use super::non_finite_payoff;
use super::simulation::assert_model;
use super::simulation::simulate_path;
use super::statistics::OnlineCovariance;
use super::statistics::OnlineScalar;
use super::variance_vega::DEFAULT_MINIMUM_RELATIVE_BUMP;
use super::variance_vega::HestonInitialVarianceVegaDiagnostics;
use super::variance_vega::check_relative_bump;
use super::variance_vega::classify_initial_variance_vega;
use super::variance_vega::effective_initial_variance_bump;
use crate::QuantError;
use crate::error::check_positive;
use crate::pricing::heston::HestonParams;

pub(super) const OBSERVABLES: usize = 4;

/// Risk-neutral Heston model at spot `s` to horizon `tau`; estimators panic unless all are finite,
/// `s, tau, v0 > 0`, `κ ≥ 0`, `|ρ| < 1` and `params` passes [`HestonParams::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HestonModel {
  pub(crate) s: f64,
  pub(crate) params: HestonParams,
  pub(crate) r: f64,
  pub(crate) q: f64,
  pub(crate) tau: f64,
}

impl HestonModel {
  /// Panics unless the [`HestonModel`] conditions for the Malliavin estimator hold.
  pub fn new(s: f64, params: HestonParams, r: f64, q: f64, tau: f64) -> Self {
    let model = Self {
      s,
      params,
      r,
      q,
      tau,
    };
    assert_model(model);
    model
  }

  checked_inputs! {
    /// Initial underlying price.
    s: f64 => with_s,
    /// Model parameters associated with this evaluation.
    params: HestonParams => with_params,
    /// Continuously compounded risk-free rate.
    r: f64 => with_r,
    /// Continuous dividend yield.
    q: f64 => with_q,
    /// Time to maturity in years.
    tau: f64 => with_tau,
  }
}

/// Monte Carlo controls for the Malliavin estimator.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct HestonMalliavinConfig<S: SeedExt = Unseeded> {
  /// Total raw path count, which must be even for antithetic pairing.
  pub n_paths: usize,
  /// Number of full-truncation log-Euler time steps.
  pub n_steps: usize,
  /// Each estimate draws from a clone, so a `Deterministic` seed replays.
  pub seed: S,
  /// Symmetric bump of initial variance used by the CRN variance vega.
  pub initial_variance_bump: f64,
  /// Floor of the effective bump as a fraction of `v0`; the bump is the larger of it and
  /// `initial_variance_bump`, reported with every estimate.
  pub minimum_relative_initial_variance_bump: f64,
  /// Smallest accepted integrated variance for the Malliavin covariance.
  pub minimum_integrated_variance: f64,
  /// Smallest accepted conditional log-spot variance from the orthogonal driver.
  pub minimum_conditional_variance: f64,
  /// Smallest accepted value of `1 - rho^2`.
  pub minimum_orthogonal_variance_fraction: f64,
}

impl Default for HestonMalliavinConfig {
  fn default() -> Self {
    Self {
      n_paths: 100_000,
      n_steps: 64,
      seed: Unseeded,
      initial_variance_bump: 1e-4,
      minimum_relative_initial_variance_bump: DEFAULT_MINIMUM_RELATIVE_BUMP,
      minimum_integrated_variance: 1e-14,
      minimum_conditional_variance: 1e-10,
      minimum_orthogonal_variance_fraction: 1e-4,
    }
  }
}

impl<S: SeedExt> HestonMalliavinConfig<S> {
  /// Set the path count. Panics unless it is even and at least four.
  #[must_use]
  pub fn with_n_paths(mut self, n_paths: usize) -> Self {
    Self::check_paths(n_paths);
    self.n_paths = n_paths;
    self
  }

  /// Set the number of log-Euler steps. Panics on zero.
  #[must_use]
  pub fn with_n_steps(mut self, n_steps: usize) -> Self {
    Self::check_steps(n_steps);
    self.n_steps = n_steps;
    self
  }

  /// Set the absolute variance bump. Panics unless finite and positive.
  #[must_use]
  pub fn with_initial_variance_bump(mut self, initial_variance_bump: f64) -> Self {
    check_positive("initial_variance_bump", initial_variance_bump);
    self.initial_variance_bump = initial_variance_bump;
    self
  }

  /// Set the bump floor as a fraction of initial variance. Panics outside `[0, 1)`.
  #[must_use]
  pub fn with_minimum_relative_initial_variance_bump(
    mut self,
    minimum_relative_initial_variance_bump: f64,
  ) -> Self {
    check_relative_bump(minimum_relative_initial_variance_bump);
    self.minimum_relative_initial_variance_bump = minimum_relative_initial_variance_bump;
    self
  }

  /// Set the integrated variance floor. Panics unless finite and positive.
  #[must_use]
  pub fn with_minimum_integrated_variance(mut self, minimum_integrated_variance: f64) -> Self {
    check_positive("minimum_integrated_variance", minimum_integrated_variance);
    self.minimum_integrated_variance = minimum_integrated_variance;
    self
  }

  /// Set the conditional log-spot variance floor. Panics unless finite and positive.
  #[must_use]
  pub fn with_minimum_conditional_variance(mut self, minimum_conditional_variance: f64) -> Self {
    check_positive("minimum_conditional_variance", minimum_conditional_variance);
    self.minimum_conditional_variance = minimum_conditional_variance;
    self
  }

  /// Set the floor for `1 - rho²`. Panics outside `(0, 1)`.
  #[must_use]
  pub fn with_minimum_orthogonal_variance_fraction(
    mut self,
    minimum_orthogonal_variance_fraction: f64,
  ) -> Self {
    Self::check_fraction(minimum_orthogonal_variance_fraction);
    self.minimum_orthogonal_variance_fraction = minimum_orthogonal_variance_fraction;
    self
  }

  fn check(&self, model: HestonModel) {
    Self::check_paths(self.n_paths);
    Self::check_steps(self.n_steps);
    check_positive("initial_variance_bump", self.initial_variance_bump);
    check_relative_bump(self.minimum_relative_initial_variance_bump);
    let effective = effective_initial_variance_bump(
      model.params.v0,
      self.initial_variance_bump,
      self.minimum_relative_initial_variance_bump,
    );
    assert!(
      effective < model.params.v0,
      "the effective initial-variance bump must satisfy `max(initial_variance_bump, \
       minimum_relative_initial_variance_bump * v0) < v0`, got {effective:?} against v0 = {:?}",
      model.params.v0
    );
    check_positive(
      "minimum_integrated_variance",
      self.minimum_integrated_variance,
    );
    check_positive(
      "minimum_conditional_variance",
      self.minimum_conditional_variance,
    );
    let fraction = self.minimum_orthogonal_variance_fraction;
    Self::check_fraction(fraction);
    let rho = model.params.rho;
    assert!(
      1.0 - rho.powi(2) >= fraction,
      "rho must satisfy `1.0 - rho.powi(2) >= minimum_orthogonal_variance_fraction`, got rho = \
       {rho:?} against minimum_orthogonal_variance_fraction = {fraction:?}"
    );
  }

  fn check_paths(n_paths: usize) {
    assert!(
      n_paths >= 4 && n_paths.is_multiple_of(2),
      "n_paths must satisfy `n_paths >= 4 && n_paths.is_multiple_of(2)`, got n_paths = {n_paths:?}"
    );
  }

  fn check_steps(n_steps: usize) {
    assert!(
      n_steps >= 1,
      "n_steps must satisfy `n_steps >= 1`, got n_steps = {n_steps:?}"
    );
  }

  fn check_fraction(fraction: f64) {
    assert!(
      fraction > 0.0 && fraction < 1.0,
      "minimum_orthogonal_variance_fraction must satisfy `minimum_orthogonal_variance_fraction > \
       0.0 && minimum_orthogonal_variance_fraction < 1.0`, got \
       minimum_orthogonal_variance_fraction = {fraction:?}"
    );
  }

  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> HestonMalliavinConfig<S2> {
    HestonMalliavinConfig {
      n_paths: self.n_paths,
      n_steps: self.n_steps,
      seed,
      initial_variance_bump: self.initial_variance_bump,
      minimum_relative_initial_variance_bump: self.minimum_relative_initial_variance_bump,
      minimum_integrated_variance: self.minimum_integrated_variance,
      minimum_conditional_variance: self.minimum_conditional_variance,
      minimum_orthogonal_variance_fraction: self.minimum_orthogonal_variance_fraction,
    }
  }
}

/// Joint price and state-Greek estimate; each standard error is over the antithetic pairs, which
/// its `n_samples` counts.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HestonMalliavinEstimate {
  /// Discounted option value.
  pub price: McEstimate<f64>,
  /// Spot derivative estimated with an exact Malliavin integration-by-parts weight.
  pub spot_delta: McEstimate<f64>,
  /// Second spot derivative from the exact conditional-lognormal Malliavin weight.
  pub spot_gamma: McEstimate<f64>,
  /// Initial-variance derivative estimated by centered common random numbers.
  pub initial_variance_vega: McEstimate<f64>,
  /// Effective bump and paired half-bump reliability evidence for the CRN vega.
  pub initial_variance_vega_diagnostics: HestonInitialVarianceVegaDiagnostics,
  /// Covariance of antithetic-pair observations in price, delta, gamma, vega order.
  pub sample_covariance: [[f64; OBSERVABLES]; OBSERVABLES],
  /// Covariance of the four reported Monte Carlo means.
  pub estimator_covariance: [[f64; OBSERVABLES]; OBSERVABLES],
  /// Number of raw simulated paths.
  pub n_paths: usize,
  /// Number of independent antithetic pairs used for standard errors.
  pub independent_samples: usize,
}

/// Raw path contribution for diagnostics and later conditional regressions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HestonMalliavinPathContribution {
  /// Identifier shared by the two antithetic paths.
  pub antithetic_pair: usize,
  /// `1` for the original normal draw and `-1` for its antithetic path.
  pub antithetic_sign: i8,
  /// Terminal underlying price on the base path.
  pub terminal_spot: f64,
  /// Discrete integrated variance on the base path.
  pub integrated_variance: f64,
  /// Integral of `sqrt(V)` against the Brownian direction orthogonal to variance.
  pub orthogonal_stochastic_integral: f64,
  /// Malliavin integration-by-parts weight for the spot derivative.
  pub spot_delta_weight: f64,
  /// Malliavin integration-by-parts weight for the second spot derivative.
  pub spot_gamma_weight: f64,
  /// Discounted payoff contribution to price.
  pub discounted_payoff: f64,
  /// Discounted Malliavin contribution to spot delta.
  pub spot_delta_contribution: f64,
  /// Discounted Malliavin contribution to spot gamma.
  pub spot_gamma_contribution: f64,
  /// Discounted CRN contribution to initial-variance vega.
  pub initial_variance_vega_contribution: f64,
  /// Discounted CRN contribution using half the effective variance bump.
  pub comparison_initial_variance_vega_contribution: f64,
}

/// Seeded estimator on `W_⊥ ⟂ W_v`, whose weight `∫√V dW_⊥ / (S₀√(1−ρ²)∫V dt)` is exact but
/// ill-conditioned as `|ρ| → 1`; too little variance on a path fails the whole estimate.
#[derive(Debug, Clone, Copy)]
pub struct HestonMalliavinEstimator<S: SeedExt = Unseeded> {
  model: HestonModel,
  config: HestonMalliavinConfig<S>,
}

impl<S: SeedExt> HestonMalliavinEstimator<S> {
  /// Panics unless the model and configuration each meet their constraints and
  /// `1 − rho² ≥ minimum_orthogonal_variance_fraction`.
  pub fn new(model: HestonModel, config: HestonMalliavinConfig<S>) -> Self {
    assert_model(model);
    config.check(model);
    Self { model, config }
  }

  /// Estimates price, Malliavin spot delta and gamma, and CRN initial-variance vega.
  pub fn estimate<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
  ) -> Result<HestonMalliavinEstimate, QuantError> {
    self.run(payoff, false).map(|(estimate, _)| estimate)
  }

  /// Estimates price, Malliavin spot delta, and gamma from base paths only.
  ///
  /// This skips every initial-variance-bumped path used by [`Self::estimate`].
  pub fn estimate_spot_greeks<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
  ) -> Result<super::HestonMalliavinSpotEstimate, QuantError> {
    super::spot_estimator::estimate_spot_greeks(self.model, &self.config, payoff)
  }

  /// Estimates all observables and rejects an unresolved or bump-sensitive vega.
  pub fn estimate_requiring_stable_initial_variance_vega<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
  ) -> Result<HestonMalliavinEstimate, QuantError> {
    let estimate = self.estimate(payoff)?;
    if estimate
      .initial_variance_vega_diagnostics
      .stability
      .is_stable()
    {
      Ok(estimate)
    } else {
      Err(QuantError::Numerical {
        what: "the initial-variance vega",
        reason: format!(
          "it is not bump-stable and sampling-resolved: {:?}",
          estimate.initial_variance_vega_diagnostics.stability
        ),
      })
    }
  }

  /// Estimates the observables and returns every raw path contribution.
  pub fn estimate_with_contributions<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
  ) -> Result<
    (
      HestonMalliavinEstimate,
      Vec<HestonMalliavinPathContribution>,
    ),
    QuantError,
  > {
    self.run(payoff, true)
  }

  fn run<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
    retain_contributions: bool,
  ) -> Result<
    (
      HestonMalliavinEstimate,
      Vec<HestonMalliavinPathContribution>,
    ),
    QuantError,
  > {
    let pairs = self.config.n_paths / 2;
    let mut normal = SimdNormal::<f64>::new(0.0, 1.0).seeded(&self.config.seed.clone());
    let mut statistics = OnlineCovariance::<OBSERVABLES>::default();
    let mut comparison_statistics = OnlineScalar::default();
    let mut bump_difference_statistics = OnlineScalar::default();
    let mut contributions = if retain_contributions {
      Vec::with_capacity(self.config.n_paths)
    } else {
      Vec::new()
    };
    let mut variance_normals = vec![0.0; self.config.n_steps];
    let mut orthogonal_normals = vec![0.0; self.config.n_steps];

    for pair in 0..pairs {
      for draw in &mut variance_normals {
        *draw = normal.sample();
      }
      for draw in &mut orthogonal_normals {
        *draw = normal.sample();
      }

      let positive =
        self.path_contribution(payoff, pair, 1, &variance_normals, &orthogonal_normals)?;
      let negative =
        self.path_contribution(payoff, pair, -1, &variance_normals, &orthogonal_normals)?;
      statistics.push([
        0.5 * (positive.discounted_payoff + negative.discounted_payoff),
        0.5 * (positive.spot_delta_contribution + negative.spot_delta_contribution),
        0.5 * (positive.spot_gamma_contribution + negative.spot_gamma_contribution),
        0.5
          * (positive.initial_variance_vega_contribution
            + negative.initial_variance_vega_contribution),
      ]);
      let comparison = 0.5
        * (positive.comparison_initial_variance_vega_contribution
          + negative.comparison_initial_variance_vega_contribution);
      let primary = 0.5
        * (positive.initial_variance_vega_contribution
          + negative.initial_variance_vega_contribution);
      comparison_statistics.push(comparison)?;
      bump_difference_statistics.push(primary - comparison)?;

      if retain_contributions {
        contributions.push(positive);
        contributions.push(negative);
      }
    }

    let summary = statistics.finish()?;
    let initial_variance_vega = summary.estimate(3);
    let initial_variance_vega_diagnostics = classify_initial_variance_vega(
      self.config.initial_variance_bump,
      self.config.minimum_relative_initial_variance_bump,
      effective_initial_variance_bump(
        self.model.params.v0,
        self.config.initial_variance_bump,
        self.config.minimum_relative_initial_variance_bump,
      ),
      initial_variance_vega,
      comparison_statistics.finish()?,
      bump_difference_statistics.finish()?,
    );
    Ok((
      HestonMalliavinEstimate {
        price: summary.estimate(0),
        spot_delta: summary.estimate(1),
        spot_gamma: summary.estimate(2),
        initial_variance_vega,
        initial_variance_vega_diagnostics,
        sample_covariance: summary.sample_covariance,
        estimator_covariance: summary.estimator_covariance,
        n_paths: self.config.n_paths,
        independent_samples: summary.independent_samples,
      },
      contributions,
    ))
  }

  fn path_contribution<P: TerminalPayoff + ?Sized>(
    &self,
    payoff: &P,
    pair: usize,
    sign: i8,
    variance_normals: &[f64],
    orthogonal_normals: &[f64],
  ) -> Result<HestonMalliavinPathContribution, QuantError> {
    let sign_value = f64::from(sign);
    let effective_bump = effective_initial_variance_bump(
      self.model.params.v0,
      self.config.initial_variance_bump,
      self.config.minimum_relative_initial_variance_bump,
    );
    let comparison_bump = 0.5 * effective_bump;
    let base = simulate_path(
      self.model,
      self.model.params.v0,
      sign_value,
      variance_normals,
      orthogonal_normals,
      self.config.minimum_integrated_variance,
      self.config.minimum_conditional_variance,
    )?;
    let up = simulate_path(
      self.model,
      self.model.params.v0 + effective_bump,
      sign_value,
      variance_normals,
      orthogonal_normals,
      self.config.minimum_integrated_variance,
      self.config.minimum_conditional_variance,
    )?;
    let down = simulate_path(
      self.model,
      self.model.params.v0 - effective_bump,
      sign_value,
      variance_normals,
      orthogonal_normals,
      self.config.minimum_integrated_variance,
      self.config.minimum_conditional_variance,
    )?;
    let comparison_up = simulate_path(
      self.model,
      self.model.params.v0 + comparison_bump,
      sign_value,
      variance_normals,
      orthogonal_normals,
      self.config.minimum_integrated_variance,
      self.config.minimum_conditional_variance,
    )?;
    let comparison_down = simulate_path(
      self.model,
      self.model.params.v0 - comparison_bump,
      sign_value,
      variance_normals,
      orthogonal_normals,
      self.config.minimum_integrated_variance,
      self.config.minimum_conditional_variance,
    )?;
    let discount = (-self.model.r * self.model.tau).exp();
    let base_payoff = finite_payoff(payoff, base.terminal_spot)?;
    let up_payoff = finite_payoff(payoff, up.terminal_spot)?;
    let down_payoff = finite_payoff(payoff, down.terminal_spot)?;
    let comparison_up_payoff = finite_payoff(payoff, comparison_up.terminal_spot)?;
    let comparison_down_payoff = finite_payoff(payoff, comparison_down.terminal_spot)?;
    let discounted_payoff = discount * base_payoff;
    let initial_variance_vega_contribution =
      discount * (up_payoff - down_payoff) / (2.0 * effective_bump);
    let comparison_initial_variance_vega_contribution =
      discount * (comparison_up_payoff - comparison_down_payoff) / (2.0 * comparison_bump);

    Ok(HestonMalliavinPathContribution {
      antithetic_pair: pair,
      antithetic_sign: sign,
      terminal_spot: base.terminal_spot,
      integrated_variance: base.integrated_variance,
      orthogonal_stochastic_integral: base.orthogonal_stochastic_integral,
      spot_delta_weight: base.spot_delta_weight,
      spot_gamma_weight: base.spot_gamma_weight,
      discounted_payoff,
      spot_delta_contribution: discounted_payoff * base.spot_delta_weight,
      spot_gamma_contribution: discounted_payoff * base.spot_gamma_weight,
      initial_variance_vega_contribution,
      comparison_initial_variance_vega_contribution,
    })
  }
}

fn finite_payoff<P: TerminalPayoff + ?Sized>(
  payoff: &P,
  terminal_spot: f64,
) -> Result<f64, QuantError> {
  let value = payoff.value(terminal_spot);
  if value.is_finite() {
    Ok(value)
  } else {
    Err(non_finite_payoff(value, terminal_spot))
  }
}
