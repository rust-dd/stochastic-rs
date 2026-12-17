//! One error type for every failure the crate returns.

use std::fmt;

/// Why an estimator or test could not answer; a validated precondition panics instead.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum StatsError {
  /// Fewer observations, series or bins than the method needs.
  InsufficientData {
    /// Minimum number of observations required by the method.
    needed: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// Two inputs that must agree in length or shape do not.
  DimensionMismatch {
    /// Required dimension of the input.
    expected: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// An observation outside the input's domain: non-finite, or non-positive where positivity is
  /// needed.
  InvalidObservation {
    /// Position of the invalid observation in the input.
    index: usize,
    /// Observed value that failed validation.
    value: f64,
    /// Condition violated by the reported value.
    constraint: &'static str,
  },
  /// The data carry nothing the method can use: a constant series, zero variance, no valid scales.
  DegenerateData(&'static str),
  /// A configuration value outside its range, for estimators built by struct literal and checked
  /// at `estimate`.
  InvalidParameter {
    /// Parameter that failed validation.
    name: &'static str,
    /// Observed value that failed validation.
    value: f64,
    /// Condition violated by the reported value.
    constraint: &'static str,
  },
  /// A regression or linear system without a finite solution.
  Singular(&'static str),
  /// An optimiser or filter that produced no usable value at `stage`.
  Numerical {
    /// Numerical step at which the computation failed.
    stage: &'static str,
  },
}

impl fmt::Display for StatsError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InsufficientData { needed, got } => {
        write!(f, "needs at least {needed}, got {got}")
      }
      Self::DimensionMismatch { expected, got } => {
        write!(f, "expected {expected} entries, got {got}")
      }
      Self::InvalidObservation {
        index,
        value,
        constraint,
      } => {
        write!(
          f,
          "observation {index} = {value:?} must satisfy `{constraint}`"
        )
      }
      Self::DegenerateData(what) => write!(f, "{what}"),
      Self::InvalidParameter {
        name,
        value,
        constraint,
      } => {
        write!(
          f,
          "{name} must satisfy `{constraint}`, got {name} = {value:?}"
        )
      }
      Self::Singular(what) => write!(f, "{what} has no finite solution"),
      Self::Numerical { stage } => write!(f, "{stage} produced no usable value"),
    }
  }
}

impl std::error::Error for StatsError {}
