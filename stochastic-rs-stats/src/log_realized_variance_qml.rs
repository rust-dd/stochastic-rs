//! Scalar Gaussian QML for latent log variance observed through block realized variance.
//!
//! $$
//! \frac{RV}{e^{h}} \sim \frac{\chi^2_m}{m},\qquad \ln RV - b_m = h + \varepsilon,\qquad
//! b_m = \psi(m/2) - \ln(m/2),\qquad \mathrm{Var}(\varepsilon) = \psi\'(m/2)
//! $$
//!
//! $$
//! h_{t+1} = \mu + \phi\\,(h_t - \mu) + \eta_{t+1},\qquad \mathrm{Var}(\eta) = q
//! $$
//!
//! The Kalman quasi-likelihood is Harvey, Ruiz & Shephard's; the covariance is White's `H⁻¹ B H⁻¹`.
//!
//! Reference: Harvey et al. (1994), REStud 61(2), 247-264, <https://doi.org/10.2307/2297980>
//! Reference: White (1982), Econometrica 50(1), 1-25, <https://doi.org/10.2307/1912526>

mod filter;
mod fit;
mod math;
mod uncertainty;

pub use filter::LogRealizedVarianceFilterResult;
pub use filter::filter_log_realized_variance;
pub use fit::fit_log_realized_variance_qml;

/// Exact mean and variance of `ln(chi_squared(m) / m)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogChiSquareMoments {
  /// Bias `E[ln(chi_squared(m) / m)]` subtracted from log RV.
  pub log_bias: f64,
  /// Measurement variance `Var[ln(chi_squared(m) / m)]`.
  pub log_variance: f64,
}

/// The log-chi-square measurement moments of a block size; panics unless
/// `block_degrees_of_freedom > 0`.
pub fn log_chi_square_moments(block_degrees_of_freedom: usize) -> LogChiSquareMoments {
  math::measurement_moments(block_degrees_of_freedom)
}

/// Bounds of the QML search: `min_mu < max_mu` with a finite difference,
/// `-1 < min_phi < max_phi < 1` and `0 < min_q < max_q < ∞`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceQmlBounds {
  /// Smallest admissible stationary mean log variance.
  pub min_mu: f64,
  /// Largest admissible stationary mean log variance.
  pub max_mu: f64,
  /// Smallest admissible stationary AR coefficient, strictly above `-1`.
  pub min_phi: f64,
  /// Largest admissible stationary AR coefficient, strictly below `1`.
  pub max_phi: f64,
  /// Smallest admissible positive latent innovation variance.
  pub min_q: f64,
  /// Largest admissible latent innovation variance.
  pub max_q: f64,
}

impl Default for LogRealizedVarianceQmlBounds {
  fn default() -> Self {
    Self {
      min_mu: -20.0,
      max_mu: 5.0,
      min_phi: -0.99,
      max_phi: 0.999,
      min_q: 1e-8,
      max_q: 4.0,
    }
  }
}

impl LogRealizedVarianceQmlBounds {
  /// Sets the lower search bound on the stationary mean log variance.
  #[must_use]
  pub fn with_min_mu(mut self, min_mu: f64) -> Self {
    self.min_mu = min_mu;
    self
  }

  /// Sets the upper search bound on the stationary mean log variance.
  #[must_use]
  pub fn with_max_mu(mut self, max_mu: f64) -> Self {
    self.max_mu = max_mu;
    self
  }

  /// Sets the lower search bound on the stationary AR coefficient.
  #[must_use]
  pub fn with_min_phi(mut self, min_phi: f64) -> Self {
    self.min_phi = min_phi;
    self
  }

  /// Sets the upper search bound on the stationary AR coefficient.
  #[must_use]
  pub fn with_max_phi(mut self, max_phi: f64) -> Self {
    self.max_phi = max_phi;
    self
  }

  /// Sets the lower search bound on the latent innovation variance.
  #[must_use]
  pub fn with_min_q(mut self, min_q: f64) -> Self {
    self.min_q = min_q;
    self
  }

  /// Sets the upper search bound on the latent innovation variance.
  #[must_use]
  pub fn with_max_q(mut self, max_q: f64) -> Self {
    self.max_q = max_q;
    self
  }
}

/// Fit controls and parameter bounds: `block_degrees_of_freedom > 0`, `minimum_observations >= 4`
/// and `max_iterations_per_start > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceQmlConfig {
  /// Effective chi-square degrees of freedom in each non-overlapping RV block.
  pub block_degrees_of_freedom: usize,
  /// Minimum number of RV blocks required by the fit.
  pub minimum_observations: usize,
  /// Simplex iteration cap of each deterministic start; a start that reaches it is not converged.
  pub max_iterations_per_start: usize,
  /// Structural parameter bounds used by the constrained transform.
  pub bounds: LogRealizedVarianceQmlBounds,
}

impl Default for LogRealizedVarianceQmlConfig {
  fn default() -> Self {
    Self {
      block_degrees_of_freedom: 5,
      minimum_observations: 32,
      max_iterations_per_start: 1_000,
      bounds: LogRealizedVarianceQmlBounds::default(),
    }
  }
}

impl LogRealizedVarianceQmlConfig {
  /// Sets the degrees of freedom per realized variance block. Panics on zero.
  #[must_use]
  pub fn with_block_degrees_of_freedom(mut self, block_degrees_of_freedom: usize) -> Self {
    math::assert_block_size(block_degrees_of_freedom);
    self.block_degrees_of_freedom = block_degrees_of_freedom;
    self
  }

  /// Sets the minimum block count for a fit. Panics unless at least four.
  #[must_use]
  pub fn with_minimum_observations(mut self, minimum_observations: usize) -> Self {
    math::assert_minimum_observations(minimum_observations);
    self.minimum_observations = minimum_observations;
    self
  }

  /// Limits each simplex run separately. Panics on zero.
  #[must_use]
  pub fn with_max_iterations_per_start(mut self, max_iterations_per_start: usize) -> Self {
    math::assert_max_iterations_per_start(max_iterations_per_start);
    self.max_iterations_per_start = max_iterations_per_start;
    self
  }

  /// Panics if the supplied intervals violate [`LogRealizedVarianceQmlBounds`].
  #[must_use]
  pub fn with_bounds(mut self, bounds: LogRealizedVarianceQmlBounds) -> Self {
    math::validate_bounds(bounds);
    self.bounds = bounds;
    self
  }
}

/// Latent log-variance state parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceParameters {
  /// Stationary mean of latent log variance.
  pub mu: f64,
  /// Stationary AR(1) persistence in `(-1, 1)`.
  pub phi: f64,
  /// Positive latent log-state innovation variance.
  pub q: f64,
}

impl LogRealizedVarianceParameters {
  /// Supply latent parameters. Panics for non-finite inputs, `|phi| >= 1` or `q <= 0`.
  #[track_caller]
  pub fn new(mu: f64, phi: f64, q: f64) -> Self {
    let parameters = Self { mu, phi, q };
    math::validate_parameters(parameters);
    parameters
  }
}

/// Deterministic multi-start optimiser and innovation diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceQmlDiagnostics {
  /// Exact log-chi-square bias removed from every observation.
  pub log_measurement_bias: f64,
  /// Exact log-chi-square measurement variance used by the Kalman filter.
  pub log_measurement_variance: f64,
  /// Root mean square of the one-step log-measurement innovations.
  pub innovation_rmse: f64,
  /// Maximised Gaussian Kalman quasi-log-likelihood.
  pub log_likelihood: f64,
  /// Number of deterministic starts searched.
  pub starts_attempted: usize,
  /// Number of valid starts whose search converged, as `converged` reads the selected one.
  pub converged_starts: usize,
  /// Zero-based index of the selected start: the likeliest converged one, else the likeliest.
  pub selected_start_index: usize,
  /// Iterations of the selected start: its simplex, every L-BFGS polish and refit at a bound.
  pub selected_iterations: usize,
  /// Sum of iterations over all deterministic starts.
  pub total_iterations: usize,
  /// No step along one parameter gains `1e-7` in quasi-log-likelihood beside the selected start's
  /// point, and none rests on a bound of the box or fits as well there: stationary, not global.
  pub converged: bool,
}

/// Structural-bound proximity flags in natural parameter coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LogRealizedVarianceParameterBoundaryFlags {
  /// Whether the fitted `mu` reached its lower search bound.
  pub mu_at_lower_bound: bool,
  /// Whether the fitted `mu` reached its upper search bound.
  pub mu_at_upper_bound: bool,
  /// Whether the fitted `phi` reached its lower search bound.
  pub phi_at_lower_bound: bool,
  /// Whether the fitted `phi` reached its upper search bound.
  pub phi_at_upper_bound: bool,
  /// Whether the fitted `q` reached its lower search bound.
  pub q_at_lower_bound: bool,
  /// Whether the fitted `q` reached its upper search bound.
  pub q_at_upper_bound: bool,
}

impl LogRealizedVarianceParameterBoundaryFlags {
  /// Whether any fitted parameter is within the structural boundary tolerance.
  pub fn any(self) -> bool {
    self.mu_at_lower_bound
      || self.mu_at_upper_bound
      || self.phi_at_lower_bound
      || self.phi_at_upper_bound
      || self.q_at_lower_bound
      || self.q_at_upper_bound
  }
}

/// Numerical observed-information uncertainty in `[mu, phi, q]` order.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceParameterUncertainty {
  /// Central-difference observed information, absent if it is not finite.
  pub observed_information: Option<[[f64; 3]; 3]>,
  /// Sum of per-observation natural-parameter score outer products.
  pub score_outer_product: Option<[[f64; 3]; 3]>,
  /// Inverse observed-information covariance, absent when singular.
  pub observed_information_covariance: Option<[[f64; 3]; 3]>,
  /// Robust `H^-1 B H^-1` QML covariance, absent when unusable.
  pub robust_sandwich_covariance: Option<[[f64; 3]; 3]>,
  /// Robust natural-parameter standard errors in `[mu, phi, q]` order.
  pub robust_standard_errors: Option<[f64; 3]>,
  /// Infinity-norm condition estimate after diagonal information scaling.
  pub scaled_condition_number: f64,
  /// True when the scaled observed information is not positive definite.
  pub singular: bool,
  /// True when the scaled condition number exceeds the numerical quality cap.
  pub ill_conditioned: bool,
  /// True when the robust sandwich covariance is finite and positive definite.
  pub robust_covariance_usable: bool,
  /// Proximity to every configured structural parameter bound.
  pub boundary: LogRealizedVarianceParameterBoundaryFlags,
}

/// Statistical quality gates for accepting a fitted model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LogRealizedVarianceQmlQuality {
  /// The selected start's search converged, as `diagnostics.converged`.
  pub optimizer_converged: bool,
  /// No parameter is within the structural boundary tolerance.
  pub parameters_interior: bool,
  /// The numerical observed information is positive definite.
  pub observed_information_nonsingular: bool,
  /// The scaled information condition number passes its numerical cap.
  pub observed_information_well_conditioned: bool,
  /// The robust sandwich covariance is finite and positive definite.
  pub robust_covariance_usable: bool,
  /// All quality gates pass.
  pub accepted: bool,
}

/// Fitted state, causal filter paths, and arithmetic-variance forecasts.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogRealizedVarianceQmlFit {
  /// Selected QML parameters.
  pub parameters: LogRealizedVarianceParameters,
  /// Final causal posterior mean of latent log variance.
  pub current_filtered_log_variance: f64,
  /// Final causal posterior covariance of latent log variance.
  pub current_filtered_state_covariance: f64,
  /// Causal posterior log-state means aligned with the RV observations.
  pub filtered_log_variance_path: Vec<f64>,
  /// Causal posterior covariances aligned with the RV observations.
  pub filtered_state_covariance_path: Vec<f64>,
  /// Posterior `E[exp(h_t) | RV_0, ..., RV_t]`.
  pub current_arithmetic_variance: f64,
  /// Unconditional stationary `E[exp(h)]` under the fitted AR(1).
  pub stationary_arithmetic_variance: f64,
  /// Conditional one-step-ahead `E[exp(h_{t+1}) | RV_0, ..., RV_t]`.
  pub one_step_arithmetic_variance_forecast: f64,
  /// Numerical observed-information parameter uncertainty.
  pub parameter_uncertainty: LogRealizedVarianceParameterUncertainty,
  /// Structural, optimiser, and identification quality gates.
  pub quality: LogRealizedVarianceQmlQuality,
  /// Likelihood, measurement, and optimiser audit values.
  pub diagnostics: LogRealizedVarianceQmlDiagnostics,
  /// `converged`, or why the selected start is not: `not stationary`, `stopped at the bound of
  /// phi` (or `mu`, `q`), `iteration cap reached`…
  pub message: String,
}

#[cfg(test)]
mod tests;
