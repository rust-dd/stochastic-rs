use stochastic_rs_distributions::RealExt;

use super::ETA_MIN;
use super::H_MAX;
use super::H_MIN;
use super::RHO_BOUND;
use super::XI0_MIN;
use crate::QuantError;
use crate::calibration::finite_or_nan;
use crate::error::check_nonnegative;
use crate::error::check_positive;

/// Initial forward variance as a function of time to maturity.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum RBergomiXi0 {
  /// $\xi_0(t)=\theta_0$
  Constant(f64),
  /// $\xi\_0(t)=\sum\_{l=1}^L \theta\_l \mathbf{1}\_{\[T\_{l-1},T\_l)}(t)$
  PiecewiseConstant {
    /// At least two strictly increasing knot times in years.
    maturities: Vec<f64>,
    /// One finite, positive forward variance per interval between successive knots.
    values: Vec<f64>,
  },
  /// $\xi_0(t)=\beta_0+\beta_1e^{-t/\tau}+\beta_2(t/\tau)e^{-t/\tau}$
  NelsonSiegel {
    /// Long-end level of the initial forward variance curve.
    beta0: f64,
    /// Loading on the short-end slope of the curve.
    beta1: f64,
    /// Loading on the curvature term.
    beta2: f64,
    /// Decay time of the initial forward variance curve.
    tau: f64,
  },
}

impl RBergomiXi0 {
  /// Forward variance at time `t` in years. A NaN in the evaluated variance propagates.
  pub fn value(&self, t: f64) -> f64 {
    match self {
      Self::Constant(level) => level.max_or_nan(XI0_MIN),
      Self::PiecewiseConstant { maturities, values } => {
        if maturities.len() < 2 || values.is_empty() {
          return XI0_MIN;
        }
        if t < maturities[0] {
          return values[0].max_or_nan(XI0_MIN);
        }
        for i in 1..maturities.len() {
          if t < maturities[i] {
            return values[i - 1].max_or_nan(XI0_MIN);
          }
        }
        values[values.len() - 1].max_or_nan(XI0_MIN)
      }
      Self::NelsonSiegel {
        beta0,
        beta1,
        beta2,
        tau,
      } => {
        let tau = tau.abs().max_or_nan(1e-6);
        let x = (t.max_or_nan(0.0)) / tau;
        (beta0 + beta1 * (-x).exp() + beta2 * x * (-x).exp()).max_or_nan(XI0_MIN)
      }
    }
  }

  pub(super) fn project_in_place(&mut self) {
    match self {
      Self::Constant(level) => {
        *level = level.abs().max_or_nan(XI0_MIN);
      }
      Self::PiecewiseConstant { values, .. } => {
        for v in values.iter_mut() {
          *v = v.abs().max_or_nan(XI0_MIN);
        }
      }
      Self::NelsonSiegel { tau, .. } => {
        *tau = tau.abs().max_or_nan(1e-6);
      }
    }
  }

  pub(super) fn flattened_len(&self) -> usize {
    match self {
      Self::Constant(_) => 1,
      Self::PiecewiseConstant { values, .. } => values.len(),
      Self::NelsonSiegel { .. } => 4,
    }
  }

  pub(super) fn flatten_into(&self, out: &mut Vec<f64>) {
    match self {
      Self::Constant(level) => out.push(*level),
      Self::PiecewiseConstant { values, .. } => out.extend(values.iter().copied()),
      Self::NelsonSiegel {
        beta0,
        beta1,
        beta2,
        tau,
      } => {
        out.push(*beta0);
        out.push(*beta1);
        out.push(*beta2);
        out.push(*tau);
      }
    }
  }

  pub(super) fn assign_from_flattened(&mut self, values: &[f64], offset: &mut usize) {
    match self {
      Self::Constant(level) => {
        *level = values[*offset];
        *offset += 1;
      }
      Self::PiecewiseConstant { values: out, .. } => {
        let end = *offset + out.len();
        out.copy_from_slice(&values[*offset..end]);
        *offset = end;
      }
      Self::NelsonSiegel {
        beta0,
        beta1,
        beta2,
        tau,
      } => {
        *beta0 = values[*offset];
        *beta1 = values[*offset + 1];
        *beta2 = values[*offset + 2];
        *tau = values[*offset + 3];
        *offset += 4;
      }
    }
  }

  pub(super) fn validate(&self) -> Result<(), QuantError> {
    match self {
      Self::Constant(level) => {
        if !level.is_finite() || *level <= 0.0 {
          return Err(QuantError::invalid(
            "RBergomiXi0::Constant",
            format!("must be finite and positive, got {level}"),
          ));
        }
      }
      Self::PiecewiseConstant { maturities, values } => {
        const WHAT: &str = "RBergomiXi0::PiecewiseConstant";
        if maturities.len() < 2 {
          return Err(QuantError::invalid(
            WHAT,
            format!(
              "requires at least two maturity pillars, got {}",
              maturities.len()
            ),
          ));
        }
        if values.len() + 1 != maturities.len() {
          return Err(QuantError::DimensionMismatch {
            what: "RBergomiXi0::PiecewiseConstant values, one per maturity interval",
            expected: maturities.len() - 1,
            got: values.len(),
          });
        }
        if !maturities.windows(2).all(|w| w[0] < w[1]) {
          return Err(QuantError::invalid(
            WHAT,
            format!("maturities must be strictly increasing, got {maturities:?}"),
          ));
        }
        if let Some((i, v)) = values
          .iter()
          .enumerate()
          .find(|(_, v)| !v.is_finite() || **v <= 0.0)
        {
          return Err(QuantError::invalid(
            WHAT,
            format!("value {i} must be finite and positive, got {v}"),
          ));
        }
      }
      Self::NelsonSiegel {
        beta0,
        beta1,
        beta2,
        tau,
      } => {
        if !beta0.is_finite() || !beta1.is_finite() || !beta2.is_finite() || !tau.is_finite() {
          return Err(QuantError::invalid(
            "RBergomiXi0::NelsonSiegel",
            format!(
              "parameters must be finite, got beta0 = {beta0}, beta1 = {beta1}, beta2 = {beta2}, \
               tau = {tau}"
            ),
          ));
        }
        if *tau <= 0.0 {
          return Err(QuantError::invalid(
            "RBergomiXi0::NelsonSiegel",
            format!("tau must be positive, got {tau}"),
          ));
        }
      }
    }
    Ok(())
  }
}

/// Rough Bergomi kernel, leverage and initial forward variance.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RBergomiParams {
  /// Hurst exponent in $(0,\frac12)$ for rough volatility.
  pub hurst: f64,
  /// Instantaneous leverage correlation.
  pub rho: f64,
  /// Vol-of-vol parameter.
  pub eta: f64,
  /// Forward variance curve parameterization.
  pub xi0: RBergomiXi0,
}

impl RBergomiParams {
  /// A start with user-supplied leverage and forward variance, before projection.
  pub const fn new(hurst: f64, rho: f64, eta: f64, xi0: RBergomiXi0) -> Self {
    Self {
      hurst,
      rho,
      eta,
      xi0,
    }
  }

  /// A start for the projected Adam fit from a fractional-OU fit: the Hurst exponent transfers,
  /// `eta` is `|sigma|`, `xi0` a flat `|mu|` (a long-run variance proxy) and `rho` is `-0.7`.
  pub fn seed_from_fou(fou: stochastic_rs_stats::fou::FouFit) -> Self {
    Self {
      hurst: finite_or_nan(fou.hurst).clamp(H_MIN, H_MAX),
      rho: -0.7,
      eta: fou.sigma.abs().max_or_nan(ETA_MIN),
      xi0: RBergomiXi0::Constant(fou.mu.abs().max_or_nan(1e-4)),
    }
  }

  /// Projects finite parameters into the fit box. Invalid coordinates remain non-finite.
  pub fn project_in_place(&mut self) {
    self.hurst = finite_or_nan(self.hurst).clamp(H_MIN, H_MAX);
    self.rho = finite_or_nan(self.rho).clamp(-RHO_BOUND, RHO_BOUND);
    self.eta = self.eta.abs().max_or_nan(ETA_MIN);
    self.xi0.project_in_place();
  }

  /// Returns a copy projected onto the parameter bounds.
  pub fn projected(mut self) -> Self {
    self.project_in_place();
    self
  }

  /// Number of scalar coordinates needed by the optimizer.
  pub fn flattened_len(&self) -> usize {
    3 + self.xi0.flattened_len()
  }

  /// Concatenates the model parameters into optimizer coordinates.
  pub fn flatten(&self) -> Vec<f64> {
    let mut out = Vec::with_capacity(self.flattened_len());
    out.push(self.hurst);
    out.push(self.rho);
    out.push(self.eta);
    self.xi0.flatten_into(&mut out);
    out
  }

  /// Assigns optimizer coordinates in place. Panics unless `values.len() == self.flattened_len()`.
  pub fn assign_flattened(&mut self, values: &[f64]) {
    assert_eq!(
      values.len(),
      self.flattened_len(),
      "Flattened parameter vector length mismatch"
    );
    self.hurst = values[0];
    self.rho = values[1];
    self.eta = values[2];
    let mut offset = 3usize;
    self.xi0.assign_from_flattened(values, &mut offset);
  }

  pub(super) fn validate(&self) -> Result<(), QuantError> {
    if !self.hurst.is_finite() || self.hurst <= 0.0 || self.hurst >= 0.5 {
      return Err(QuantError::invalid(
        "RBergomiParams.hurst",
        format!("must be finite and in (0, 0.5), got {}", self.hurst),
      ));
    }
    if !self.rho.is_finite() || self.rho.abs() > 1.0 {
      return Err(QuantError::invalid(
        "RBergomiParams.rho",
        format!("must be finite and in [-1, 1], got {}", self.rho),
      ));
    }
    if !self.eta.is_finite() || self.eta <= 0.0 {
      return Err(QuantError::invalid(
        "RBergomiParams.eta",
        format!("must be finite and positive, got {}", self.eta),
      ));
    }
    self.xi0.validate()
  }
}

/// Market observations sharing one rough Bergomi expiry.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RBergomiMarketSlice {
  /// Time to maturity in years.
  pub tau: f64,
  /// Market terminal samples $\\{S_{T_j}^{\mathrm{MKT},(m)}\\}$.
  pub terminal_samples: Vec<f64>,
}

impl RBergomiMarketSlice {
  /// Each sample is a terminal spot at the same expiry in years.
  pub const fn new(tau: f64, terminal_samples: Vec<f64>) -> Self {
    Self {
      tau,
      terminal_samples,
    }
  }

  pub(super) fn validate(&self, index: usize) -> Result<(), QuantError> {
    if !self.tau.is_finite() || self.tau <= 0.0 {
      return Err(QuantError::invalid(
        "RBergomiMarketSlice.tau",
        format!(
          "slice {index}: must be finite and positive, got {}",
          self.tau
        ),
      ));
    }
    if self.terminal_samples.is_empty() {
      return Err(QuantError::invalid(
        "RBergomiMarketSlice.terminal_samples",
        format!("slice {index}: cannot be empty"),
      ));
    }
    if let Some((m, x)) = self
      .terminal_samples
      .iter()
      .enumerate()
      .find(|(_, x)| !x.is_finite())
    {
      return Err(QuantError::invalid(
        "RBergomiMarketSlice.terminal_samples",
        format!("slice {index}: sample {m} must be finite, got {x}"),
      ));
    }
    Ok(())
  }
}

/// Simulation settings used to compare rough Bergomi parameters on the same quotes.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RBergomiCalibrationConfig {
  /// Monte Carlo path count per maturity in each objective evaluation.
  pub n_paths: usize,
  /// Time discretization granularity, total steps = ceil(T * steps_per_year).
  pub steps_per_year: usize,
  /// Number of exponentials in mSOE kernel approximation.
  pub msoe_terms: usize,
  /// Base learning rate for projected Adam.
  pub learning_rate: f64,
  /// Relative finite-difference bump for numeric gradient.
  pub finite_diff_eps: f64,
  /// Adam $\beta_1$.
  pub adam_beta1: f64,
  /// Adam $\beta_2$.
  pub adam_beta2: f64,
  /// Adam numerical epsilon.
  pub adam_eps: f64,
  /// Optional target tolerance (e.g. bid-ask derived) for early stop.
  pub stop_loss: Option<f64>,
  /// Stop if absolute loss improvement drops below this threshold.
  pub improvement_tol: f64,
}

impl Default for RBergomiCalibrationConfig {
  fn default() -> Self {
    Self {
      n_paths: 1_024,
      steps_per_year: 128,
      msoe_terms: 12,
      learning_rate: 0.05,
      finite_diff_eps: 1e-3,
      adam_beta1: 0.9,
      adam_beta2: 0.999,
      adam_eps: 1e-8,
      stop_loss: None,
      improvement_tol: 1e-6,
    }
  }
}

impl RBergomiCalibrationConfig {
  /// Set the number of paths per maturity. Panics on zero.
  #[must_use]
  pub fn with_n_paths(mut self, n_paths: usize) -> Self {
    Self::check_count("config.n_paths", n_paths);
    self.n_paths = n_paths;
    self
  }

  /// Choose the number of time steps per year. Panics on zero.
  #[must_use]
  pub fn with_steps_per_year(mut self, steps_per_year: usize) -> Self {
    Self::check_count("config.steps_per_year", steps_per_year);
    self.steps_per_year = steps_per_year;
    self
  }

  /// Choose the number of exponentials in the kernel approximation. Panics on zero.
  #[must_use]
  pub fn with_msoe_terms(mut self, msoe_terms: usize) -> Self {
    Self::check_count("config.msoe_terms", msoe_terms);
    self.msoe_terms = msoe_terms;
    self
  }

  /// Set the projected Adam learning rate. Panics unless finite and positive.
  #[must_use]
  pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
    check_positive("config.learning_rate", learning_rate);
    self.learning_rate = learning_rate;
    self
  }

  /// Set the relative gradient bump. Panics unless finite and positive.
  #[must_use]
  pub fn with_finite_diff_eps(mut self, finite_diff_eps: f64) -> Self {
    check_positive("config.finite_diff_eps", finite_diff_eps);
    self.finite_diff_eps = finite_diff_eps;
    self
  }

  /// Set the first moment decay. Panics outside `[0, 1)`.
  #[must_use]
  pub fn with_adam_beta1(mut self, adam_beta1: f64) -> Self {
    assert!(
      (0.0..1.0).contains(&adam_beta1),
      "adam_beta1 must satisfy `(0.0..1.0).contains(&adam_beta1)`, got adam_beta1 = {adam_beta1:?}"
    );
    self.adam_beta1 = adam_beta1;
    self
  }

  /// Set the second moment decay. Panics outside `[0, 1)`.
  #[must_use]
  pub fn with_adam_beta2(mut self, adam_beta2: f64) -> Self {
    assert!(
      (0.0..1.0).contains(&adam_beta2),
      "adam_beta2 must satisfy `(0.0..1.0).contains(&adam_beta2)`, got adam_beta2 = {adam_beta2:?}"
    );
    self.adam_beta2 = adam_beta2;
    self
  }

  /// Set the denominator offset. Panics unless finite and positive.
  #[must_use]
  pub fn with_adam_eps(mut self, adam_eps: f64) -> Self {
    check_positive("config.adam_eps", adam_eps);
    self.adam_eps = adam_eps;
    self
  }

  /// Set or clear the loss level for early stopping. Panics on a negative or non-finite target.
  #[must_use]
  pub fn with_stop_loss(mut self, stop_loss: Option<f64>) -> Self {
    if let Some(stop_loss) = stop_loss {
      check_nonnegative("stop_loss", stop_loss);
    }
    self.stop_loss = stop_loss;
    self
  }

  /// Set the absolute improvement threshold. Panics on a negative or non-finite value.
  #[must_use]
  pub fn with_improvement_tol(mut self, improvement_tol: f64) -> Self {
    check_nonnegative("config.improvement_tol", improvement_tol);
    self.improvement_tol = improvement_tol;
    self
  }

  pub(super) fn check(&self) {
    Self::check_count("config.n_paths", self.n_paths);
    Self::check_count("config.steps_per_year", self.steps_per_year);
    Self::check_count("config.msoe_terms", self.msoe_terms);
    check_positive("config.learning_rate", self.learning_rate);
    check_positive("config.finite_diff_eps", self.finite_diff_eps);
    check_nonnegative("config.improvement_tol", self.improvement_tol);
  }

  fn check_count(name: &str, count: usize) {
    assert!(
      count > 0,
      "{name} must satisfy `{name} > 0`, got {name} = {count}"
    );
  }
}
