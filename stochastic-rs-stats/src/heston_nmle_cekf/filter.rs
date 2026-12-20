//! Fixed-parameter Heston CEKF state filtering.

use ndarray::Array1;
use ndarray::ArrayView1;

use super::EPS;
use super::HestonNmleCekfParams;
use crate::StatsError;

mod projection;
mod step;

pub use projection::HestonCekfIndexedVarianceProjection;
pub use projection::HestonCekfPositiveStatePolicy;
pub use projection::HestonCekfProjectionDiagnostics;
pub use projection::HestonCekfVarianceProjection;
use step::FloorPolicy;
use step::step_impl;

/// Prior coefficient bounds of the consistent-EKF correction: bounds over the admissible parameter
/// set, which the filter checks the current coefficients against, not the filtered values.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfConsistencyBounds {
  /// Upper bound on the absolute linearized state transition.
  pub max_abs_state_transition: f64,
  /// Upper bound on the magnitude of the product of reversion speed and variance level.
  pub max_abs_kappa_theta: f64,
  /// Upper bound on the magnitude of volatility of variance.
  pub max_abs_sigma: f64,
}

impl HestonCekfConsistencyBounds {
  /// Prior bounds on `|1 − κΔ|`, `|κθ|` and `|σ|`, in that order.
  /// Panics unless all three bounds are finite and nonnegative.
  #[must_use]
  pub fn new(max_abs_state_transition: f64, max_abs_kappa_theta: f64, max_abs_sigma: f64) -> Self {
    let bounds = Self {
      max_abs_state_transition,
      max_abs_kappa_theta,
      max_abs_sigma,
    };
    bounds.assert_valid();
    bounds
  }

  /// Bounds `|1 − κΔ|`. Panics unless the bound is finite and nonnegative.
  #[must_use]
  pub fn with_max_abs_state_transition(mut self, max_abs_state_transition: f64) -> Self {
    assert_nonnegative("max_abs_state_transition", max_abs_state_transition);
    self.max_abs_state_transition = max_abs_state_transition;
    self
  }

  /// Bounds `|κθ|`. Panics unless the bound is finite and nonnegative.
  #[must_use]
  pub fn with_max_abs_kappa_theta(mut self, max_abs_kappa_theta: f64) -> Self {
    assert_nonnegative("max_abs_kappa_theta", max_abs_kappa_theta);
    self.max_abs_kappa_theta = max_abs_kappa_theta;
    self
  }

  /// Bounds `|σ|`. Panics unless the bound is finite and nonnegative.
  #[must_use]
  pub fn with_max_abs_sigma(mut self, max_abs_sigma: f64) -> Self {
    assert_nonnegative("max_abs_sigma", max_abs_sigma);
    self.max_abs_sigma = max_abs_sigma;
    self
  }

  pub(super) fn assert_valid(&self) {
    assert_nonnegative("max_abs_state_transition", self.max_abs_state_transition);
    assert_nonnegative("max_abs_kappa_theta", self.max_abs_kappa_theta);
    assert_nonnegative("max_abs_sigma", self.max_abs_sigma);
  }
}

/// Selects the traditional EKF covariance equations or CEKF corrections.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum HestonCekfCorrection {
  /// Uses the conventional filter update.
  #[default]
  Traditional,
  /// Applies the consistency constraints to the filter update.
  Consistent {
    /// Limits applied during the consistency check.
    bounds: HestonCekfConsistencyBounds,
  },
}

/// Configuration of a CEKF step or pass: `r` finite; `delta`, `initial_variance` and the initial
/// covariance bound finite, positive; `q11, q22 >= 0` with `q11 q22 >= q12²`; a `floor` positive.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfFilterConfig {
  /// Risk-free rate in the observation equation.
  pub r: f64,
  /// Time between successive observations, in years.
  pub delta: f64,
  /// Variance estimate before the first observation.
  pub initial_variance: f64,
  /// Starting upper bound for the filter error variance.
  pub initial_error_covariance_bound: f64,
  /// First diagonal element of the noise covariance.
  pub q11: f64,
  /// Cross term of the noise covariance.
  pub q12: f64,
  /// Second diagonal element of the noise covariance.
  pub q22: f64,
  /// Rule for correcting the filter update.
  pub correction: HestonCekfCorrection,
  /// Treatment of a variance estimate that leaves the admissible region.
  pub positive_state_policy: HestonCekfPositiveStatePolicy,
}

impl Default for HestonCekfFilterConfig {
  fn default() -> Self {
    Self {
      r: 0.0,
      delta: 1.0 / 252.0,
      initial_variance: 0.04,
      initial_error_covariance_bound: 0.0004,
      q11: 1.0,
      q12: 0.0,
      q22: 1.0,
      correction: HestonCekfCorrection::Traditional,
      positive_state_policy: HestonCekfPositiveStatePolicy::Strict,
    }
  }
}

impl HestonCekfFilterConfig {
  /// Sets the risk-free rate in the observation equation. Panics unless `r` is finite.
  #[must_use]
  pub fn with_r(mut self, r: f64) -> Self {
    assert_finite("r", r);
    self.r = r;
    self
  }

  /// Sets the time step in years. Panics unless `delta` is finite and positive.
  #[must_use]
  pub fn with_delta(mut self, delta: f64) -> Self {
    assert_positive("delta", delta);
    self.delta = delta;
    self
  }

  /// Sets the variance before the first observation. Panics unless finite and positive.
  #[must_use]
  pub fn with_initial_variance(mut self, initial_variance: f64) -> Self {
    assert_positive("initial_variance", initial_variance);
    self.initial_variance = initial_variance;
    self
  }

  /// Bounds the initial error variance. Panics unless finite and positive.
  #[must_use]
  pub fn with_initial_error_covariance_bound(
    mut self,
    initial_error_covariance_bound: f64,
  ) -> Self {
    assert_positive(
      "initial_error_covariance_bound",
      initial_error_covariance_bound,
    );
    self.initial_error_covariance_bound = initial_error_covariance_bound;
    self
  }

  /// Sets the first noise variance. Panics unless finite and nonnegative.
  #[must_use]
  pub fn with_q11(mut self, q11: f64) -> Self {
    assert_nonnegative("q11", q11);
    self.q11 = q11;
    self
  }

  /// Sets the noise cross term. Panics unless finite. The filter checks the determinant.
  #[must_use]
  pub fn with_q12(mut self, q12: f64) -> Self {
    assert_finite("q12", q12);
    self.q12 = q12;
    self
  }

  /// Sets the second noise variance. Panics unless finite and nonnegative.
  #[must_use]
  pub fn with_q22(mut self, q22: f64) -> Self {
    assert_nonnegative("q22", q22);
    self.q22 = q22;
    self
  }

  /// Selects the covariance update. Panics on non-finite or negative prior bounds.
  #[must_use]
  pub fn with_correction(mut self, correction: HestonCekfCorrection) -> Self {
    if let HestonCekfCorrection::Consistent { bounds } = correction {
      bounds.assert_valid();
    }
    self.correction = correction;
    self
  }

  /// Sets the variance projection. Panics unless a supplied floor is finite and above `1e-12`.
  #[must_use]
  pub fn with_positive_state_policy(
    mut self,
    positive_state_policy: HestonCekfPositiveStatePolicy,
  ) -> Self {
    assert_policy(positive_state_policy);
    self.positive_state_policy = positive_state_policy;
    self
  }
}

/// State carried between successive CEKF observations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonCekfState {
  /// Filtered estimate of the instantaneous variance.
  pub variance: f64,
  /// State-error covariance estimate under `Traditional`; conservative
  /// covariance upper bound under `Consistent`.
  pub error_covariance_bound: f64,
}

/// Auditable intermediate quantities from one CEKF transition.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfStepDiagnostics {
  /// One-step estimate before conditioning on the current observation.
  pub predicted_variance: f64,
  /// Upper bound on the prediction error before observing the next return.
  pub predicted_error_covariance_bound: f64,
  /// Observed value minus its one-step prediction.
  pub innovation: f64,
  /// Variance assigned to the observation residual.
  pub innovation_covariance: f64,
  /// Weight assigned to the innovation in the state update.
  pub kalman_gain: f64,
  /// Covariance between the process and observation errors.
  pub process_measurement_cross_covariance: f64,
  /// Correction to the process noise covariance bound.
  pub delta_q: f64,
  /// Correction to the posterior error covariance bound.
  pub delta_r: f64,
  /// Correction applied to the variance after the observation update.
  pub updated_variance_projection: Option<HestonCekfVarianceProjection>,
}

/// Updated state and diagnostics for one observed log return.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfStepResult {
  /// Filter state after incorporating the observation.
  pub state: HestonCekfState,
  /// Diagnostics for this filter update.
  pub diagnostics: HestonCekfStepDiagnostics,
}

/// Fixed-parameter filter output aligned with the input price observations.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfFilterResult {
  /// Filtered variances in observation order.
  pub variance_path: Array1<f64>,
  /// State-error covariance estimate under `Traditional`; conservative
  /// covariance upper-bound path under `Consistent`.
  pub error_covariance_bound_path: Array1<f64>,
  /// Filter update details in observation order.
  pub step_diagnostics: Vec<HestonCekfStepDiagnostics>,
  /// Summary of corrections to inadmissible variance estimates.
  pub projection_diagnostics: HestonCekfProjectionDiagnostics,
}

/// Advances the CEKF by one log return; `Err` on a non-finite return, a bad previous state, a floor
/// hit; panics unless `config` is in range, `kappa`, `theta`, `sigma > 0`, `|rho| <= 1`, in bounds.
pub fn heston_cekf_step(
  previous: HestonCekfState,
  log_return: f64,
  parameters: HestonNmleCekfParams,
  config: &HestonCekfFilterConfig,
) -> Result<HestonCekfStepResult, StatsError> {
  validate_filter_config(config);
  validate_parameters(parameters, config);
  validate_state(previous.variance)?;
  validate_state(previous.error_covariance_bound)?;
  if !log_return.is_finite() {
    return Err(StatsError::InvalidObservation {
      index: 0,
      value: log_return,
      constraint: "finite",
    });
  }

  step_impl(previous, log_return, parameters, config, FloorPolicy::Error)
}

/// One CEKF pass over a price series at fixed Heston parameters; `Err` on fewer than two prices, a
/// non-finite or non-positive price or a floor hit; panics as [`heston_cekf_step`].
pub fn filter_heston_cekf(
  prices: ArrayView1<'_, f64>,
  parameters: HestonNmleCekfParams,
  config: &HestonCekfFilterConfig,
) -> Result<HestonCekfFilterResult, StatsError> {
  validate_filter_config(config);
  validate_parameters(parameters, config);
  validate_prices(prices)?;

  let initial = HestonCekfState {
    variance: config.initial_variance,
    error_covariance_bound: config.initial_error_covariance_bound,
  };
  filter_impl(prices, parameters, config, initial, FloorPolicy::Error)
}

/// The batch's pass over prices its caller validated: `FloorPolicy::Clamp` lifts a finite value to
/// `EPS` where `Error` would fail, and a NaN or an infinity is `Err` under both.
pub(crate) fn filter_heston_cekf_batch(
  prices: ArrayView1<'_, f64>,
  parameters: HestonNmleCekfParams,
  config: &HestonCekfFilterConfig,
) -> Result<HestonCekfFilterResult, StatsError> {
  let initial = HestonCekfState {
    variance: config.initial_variance,
    error_covariance_bound: config.initial_error_covariance_bound,
  };
  filter_impl(prices, parameters, config, initial, FloorPolicy::Clamp)
}

pub(crate) fn validate_filter_config(config: &HestonCekfFilterConfig) {
  assert_finite("r", config.r);
  assert_positive("delta", config.delta);
  assert_positive("initial_variance", config.initial_variance);
  assert_positive(
    "initial_error_covariance_bound",
    config.initial_error_covariance_bound,
  );
  assert_noise(config.q11, config.q12, config.q22);
  if let HestonCekfCorrection::Consistent { bounds } = config.correction {
    bounds.assert_valid();
  }
  assert_policy(config.positive_state_policy);
}

fn assert_policy(policy: HestonCekfPositiveStatePolicy) {
  if let HestonCekfPositiveStatePolicy::Project { floor } = policy {
    assert_finite("floor", floor);
    assert!(
      floor > EPS,
      "floor must satisfy `floor > {EPS:?}`, got floor = {floor:?}"
    );
  }
}

pub(crate) fn validate_parameters(
  parameters: HestonNmleCekfParams,
  config: &HestonCekfFilterConfig,
) {
  assert_positive("kappa", parameters.kappa);
  assert_positive("theta", parameters.theta);
  assert_positive("sigma", parameters.sigma);
  assert!(
    (-1.0..=1.0).contains(&parameters.rho),
    "rho must satisfy `-1.0 <= rho <= 1.0`, got rho = {:?}",
    parameters.rho
  );

  if let HestonCekfCorrection::Consistent { bounds } = config.correction {
    assert_bound(
      "|1 - kappa * delta|",
      (1.0 - parameters.kappa * config.delta).abs(),
      "max_abs_state_transition",
      bounds.max_abs_state_transition,
    );
    assert_bound(
      "|kappa * theta|",
      (parameters.kappa * parameters.theta).abs(),
      "max_abs_kappa_theta",
      bounds.max_abs_kappa_theta,
    );
    assert_bound(
      "|sigma|",
      parameters.sigma.abs(),
      "max_abs_sigma",
      bounds.max_abs_sigma,
    );
  }
}

pub(crate) fn validate_prices(prices: ArrayView1<'_, f64>) -> Result<(), StatsError> {
  if prices.len() < 2 {
    return Err(StatsError::InsufficientData {
      needed: 2,
      got: prices.len(),
    });
  }
  for (index, value) in prices.iter().copied().enumerate() {
    if !value.is_finite() || value <= 0.0 {
      return Err(StatsError::InvalidObservation {
        index,
        value,
        constraint: "finite and > 0",
      });
    }
  }
  Ok(())
}

fn filter_impl(
  prices: ArrayView1<'_, f64>,
  parameters: HestonNmleCekfParams,
  config: &HestonCekfFilterConfig,
  initial: HestonCekfState,
  floor_policy: FloorPolicy,
) -> Result<HestonCekfFilterResult, StatsError> {
  let mut variance_path = Array1::<f64>::zeros(prices.len());
  let mut covariance_path = Array1::<f64>::zeros(prices.len());
  let mut step_diagnostics = Vec::with_capacity(prices.len().saturating_sub(1));
  let mut projection_diagnostics = HestonCekfProjectionDiagnostics::default();
  variance_path[0] = initial.variance;
  covariance_path[0] = initial.error_covariance_bound;

  for index in 1..prices.len() {
    let previous = HestonCekfState {
      variance: variance_path[index - 1],
      error_covariance_bound: covariance_path[index - 1],
    };
    let log_return = prices[index].ln() - prices[index - 1].ln();
    let step = step_impl(previous, log_return, parameters, config, floor_policy)?;
    variance_path[index] = step.state.variance;
    covariance_path[index] = step.state.error_covariance_bound;
    projection_diagnostics.record_step(index, step.diagnostics.updated_variance_projection);
    step_diagnostics.push(step.diagnostics);
  }

  Ok(HestonCekfFilterResult {
    variance_path,
    error_covariance_bound_path: covariance_path,
    step_diagnostics,
    projection_diagnostics,
  })
}

fn validate_state(value: f64) -> Result<(), StatsError> {
  if value.is_finite() && value > 0.0 {
    Ok(())
  } else {
    Err(StatsError::Numerical {
      stage: "previous state",
    })
  }
}

#[track_caller]
pub(super) fn assert_finite(name: &str, value: f64) {
  assert!(
    value.is_finite(),
    "{name} must satisfy `{name}.is_finite()`, got {name} = {value:?}"
  );
}

#[track_caller]
pub(super) fn assert_positive(name: &str, value: f64) {
  assert_finite(name, value);
  assert!(
    value > 0.0,
    "{name} must satisfy `{name} > 0.0`, got {name} = {value:?}"
  );
}

#[track_caller]
pub(super) fn assert_nonnegative(name: &str, value: f64) {
  assert_finite(name, value);
  assert!(
    value >= 0.0,
    "{name} must satisfy `{name} >= 0.0`, got {name} = {value:?}"
  );
}

#[track_caller]
pub(super) fn assert_noise(q11: f64, q12: f64, q22: f64) {
  assert_nonnegative("q11", q11);
  assert_finite("q12", q12);
  assert_nonnegative("q22", q22);
  let determinant = q11 * q22 - q12 * q12;
  assert!(
    determinant >= -EPS,
    "q11 * q22 - q12 * q12 must satisfy `q11 * q22 - q12 * q12 >= -{EPS:?}`, got q11 * q22 - q12 * q12 = {determinant:?}"
  );
}

#[track_caller]
fn assert_bound(coefficient: &str, actual: f64, bound_name: &str, bound: f64) {
  assert!(
    actual <= bound + EPS,
    "{coefficient} must satisfy `{coefficient} <= {bound_name} + {EPS:?}`, got {coefficient} = {actual:?}, {bound_name} = {bound:?}"
  );
}
