use std::f64::consts::PI;

use ndarray::ArrayView1;

use super::LogRealizedVarianceParameters;
use super::math::measurement_moments;
use super::math::parameters_admissible;
use super::math::validate_observations;
use super::math::validate_parameters;
use crate::StatsError;

/// Causal Kalman filter outputs at fixed state-space parameters.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceFilterResult {
  /// Causal posterior log-state means aligned with input observations.
  pub filtered_log_variance_path: Vec<f64>,
  /// Causal posterior state covariances aligned with input observations.
  pub filtered_state_covariance_path: Vec<f64>,
  /// One-step log-measurement innovations aligned with input observations.
  pub innovation_path: Vec<f64>,
  /// Per-observation Gaussian quasi-log-likelihood contributions.
  pub log_likelihood_contribution_path: Vec<f64>,
  /// Root mean square of the one-step log-measurement innovations.
  pub innovation_rmse: f64,
  /// Gaussian Kalman quasi-log-likelihood at the supplied parameters.
  pub log_likelihood: f64,
}

/// Causal Kalman filter over `block_degrees_of_freedom`-return RV; `Err` on an empty, non-finite or
/// non-positive RV or a breakdown; panics unless that size is positive and `parameters` admissible.
pub fn filter_log_realized_variance(
  realized_variance: ArrayView1<f64>,
  block_degrees_of_freedom: usize,
  parameters: LogRealizedVarianceParameters,
) -> Result<LogRealizedVarianceFilterResult, StatsError> {
  validate_parameters(parameters);
  let measurement = measurement_moments(block_degrees_of_freedom);
  let realized_variance = realized_variance.to_vec();
  validate_observations(&realized_variance, 1)?;
  let observations = realized_variance
    .iter()
    .map(|value| value.ln() - measurement.log_bias)
    .collect::<Vec<_>>();
  filter_centered_log_observations(&observations, measurement.log_variance, parameters)
}

pub(super) fn filter_centered_log_observations(
  observations: &[f64],
  measurement_variance: f64,
  parameters: LogRealizedVarianceParameters,
) -> Result<LogRealizedVarianceFilterResult, StatsError> {
  let mut filtered_log_variance_path = Vec::with_capacity(observations.len());
  let mut filtered_state_covariance_path = Vec::with_capacity(observations.len());
  let mut innovation_path = Vec::with_capacity(observations.len());
  let mut log_likelihood_contribution_path = Vec::with_capacity(observations.len());
  let (log_likelihood, innovation_rmse) = filter(
    observations,
    measurement_variance,
    parameters,
    |mean, covariance, innovation, contribution| {
      filtered_log_variance_path.push(mean);
      filtered_state_covariance_path.push(covariance);
      innovation_path.push(innovation);
      log_likelihood_contribution_path.push(contribution);
    },
  )?;
  Ok(LogRealizedVarianceFilterResult {
    filtered_log_variance_path,
    filtered_state_covariance_path,
    innovation_path,
    log_likelihood_contribution_path,
    innovation_rmse,
    log_likelihood,
  })
}

pub(super) fn log_likelihood(
  observations: &[f64],
  measurement_variance: f64,
  parameters: LogRealizedVarianceParameters,
) -> Result<f64, StatsError> {
  filter(
    observations,
    measurement_variance,
    parameters,
    |_, _, _, _| {},
  )
  .map(|(value, _)| value)
}

// Even likelihood-only calls validate the innovation RMSE so they reject the same candidates.
pub(super) fn filter(
  observations: &[f64],
  measurement_variance: f64,
  parameters: LogRealizedVarianceParameters,
  mut observe: impl FnMut(f64, f64, f64, f64),
) -> Result<(f64, f64), StatsError> {
  if !(parameters_admissible(parameters)
    && measurement_variance.is_finite()
    && measurement_variance > 0.0)
  {
    return Err(StatsError::Numerical { stage: "filter" });
  }
  let stationary_covariance = parameters.q / (1.0 - parameters.phi * parameters.phi);
  if !(stationary_covariance.is_finite() && stationary_covariance > 0.0) {
    return Err(StatsError::Numerical { stage: "filter" });
  }

  let mut predicted_mean = parameters.mu;
  let mut predicted_covariance = stationary_covariance;
  let mut squared_innovations = 0.0;
  let mut log_likelihood = 0.0;

  for observation in observations.iter().copied() {
    let innovation = observation - predicted_mean;
    let innovation_variance = predicted_covariance + measurement_variance;
    if !(innovation.is_finite() && innovation_variance.is_finite() && innovation_variance > 0.0) {
      return Err(StatsError::Numerical {
        stage: "innovation",
      });
    }
    let gain = predicted_covariance / innovation_variance;
    let filtered_mean = predicted_mean + gain * innovation;
    let filtered_covariance = predicted_covariance * measurement_variance / innovation_variance;
    if !(filtered_mean.is_finite() && filtered_covariance.is_finite() && filtered_covariance > 0.0)
    {
      return Err(StatsError::Numerical {
        stage: "filter update",
      });
    }
    squared_innovations += innovation * innovation;
    let contribution = -0.5
      * ((2.0 * PI * innovation_variance).ln() + innovation * innovation / innovation_variance);
    log_likelihood += contribution;
    observe(filtered_mean, filtered_covariance, innovation, contribution);

    predicted_mean = parameters.mu + parameters.phi * (filtered_mean - parameters.mu);
    predicted_covariance = parameters.phi * parameters.phi * filtered_covariance + parameters.q;
  }
  let innovation_rmse = (squared_innovations / observations.len() as f64).sqrt();
  if !(innovation_rmse.is_finite() && log_likelihood.is_finite()) {
    return Err(StatsError::Numerical {
      stage: "likelihood accumulation",
    });
  }
  Ok((log_likelihood, innovation_rmse))
}
