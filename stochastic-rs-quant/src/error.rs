//! One error type for quant's data-dependent failures; a broken precondition panics instead.

use std::fmt;

/// Why a quant computation could not produce a result from the data it was given.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum QuantError {
  /// A value carried by the data (a start, a config knob, a model input) lies outside its domain.
  InvalidInput {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Explanation of why the requested operation failed.
    reason: String,
  },
  /// Quote `index` cannot be used: a non-finite or non-positive strike, price or maturity, or an
  /// unknown maturity.
  InvalidQuote {
    /// Position of the invalid observation in the input.
    index: usize,
    /// Explanation of why the requested operation failed.
    reason: String,
  },
  /// Input sizes disagree with the required shape.
  DimensionMismatch {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Required dimension of the input.
    expected: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// Too few observations for the requested calculation.
  InsufficientData {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Minimum number of observations required by the method.
    needed: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// An input the computation needs was not supplied (a forward for a maturity, a derivative grid).
  MissingInput {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Additional context for the failed numerical operation.
    detail: String,
  },
  /// Matrix factorization encountered a non-positive pivot.
  NotPositiveDefinite {
    /// Name of the input or operation that failed.
    what: &'static str,
  },
  /// The optimiser produced no usable iterate; non-convergence is `Ok(converged = false)` instead.
  Optimizer {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Explanation of why the requested operation failed.
    reason: String,
  },
  /// Overflow, a non-finite intermediate or a degenerate covariance where a finite number was due.
  Numerical {
    /// Name of the input or operation that failed.
    what: &'static str,
    /// Explanation of why the requested operation failed.
    reason: String,
  },
  /// A required market observation could not be obtained.
  MarketData {
    /// Identifier of the requested market series.
    symbol: String,
    /// Explanation of why the requested operation failed.
    reason: String,
  },
  /// This model or backend does not implement the requested operation.
  Unsupported {
    /// Name of the input or operation that failed.
    what: &'static str,
  },
}

impl QuantError {
  pub(crate) fn invalid(what: &'static str, reason: impl Into<String>) -> Self {
    Self::InvalidInput {
      what,
      reason: reason.into(),
    }
  }
}

#[track_caller]
pub(crate) fn check_finite(name: &str, value: f64) {
  assert!(
    value.is_finite(),
    "{name} must satisfy `{name}.is_finite()`, got {name} = {value:?}"
  );
}

#[track_caller]
pub(crate) fn check_positive(name: &str, value: f64) {
  assert!(
    value.is_finite() && value > 0.0,
    "{name} must satisfy `{name}.is_finite() && {name} > 0.0`, got {name} = {value:?}"
  );
}

#[track_caller]
pub(crate) fn check_nonnegative(name: &str, value: f64) {
  assert!(
    value.is_finite() && value >= 0.0,
    "{name} must satisfy `{name}.is_finite() && {name} >= 0.0`, got {name} = {value:?}"
  );
}

pub(crate) fn check_grid_shape(
  axes: [&'static str; 2],
  expected: (usize, usize),
  got: (usize, usize),
) -> Result<(), QuantError> {
  for (what, (expected, got)) in axes
    .into_iter()
    .zip([(expected.0, got.0), (expected.1, got.1)])
  {
    if got != expected {
      return Err(QuantError::DimensionMismatch {
        what,
        expected,
        got,
      });
    }
  }
  Ok(())
}

impl fmt::Display for QuantError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidInput { what, reason } => write!(f, "invalid {what}: {reason}"),
      Self::InvalidQuote { index, reason } => write!(f, "quote {index} cannot be used: {reason}"),
      Self::DimensionMismatch {
        what,
        expected,
        got,
      } => write!(f, "{what}: expected {expected}, got {got}"),
      Self::InsufficientData { what, needed, got } => {
        write!(f, "{what}: needs at least {needed}, got {got}")
      }
      Self::MissingInput { what, detail } => write!(f, "missing {what}: {detail}"),
      Self::NotPositiveDefinite { what } => write!(f, "{what} is not positive definite"),
      Self::Optimizer { what, reason } => {
        write!(f, "{what}: the optimiser produced no result ({reason})")
      }
      Self::Numerical { what, reason } => write!(f, "{what}: {reason}"),
      Self::MarketData { symbol, reason } => write!(f, "market data for {symbol}: {reason}"),
      Self::Unsupported { what } => write!(f, "{what} is not supported"),
    }
  }
}

impl std::error::Error for QuantError {}
