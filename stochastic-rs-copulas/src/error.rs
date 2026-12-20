//! The crate's one error type: `#[non_exhaustive]` and `Send + Sync`, so it crosses threads and
//! `?` converts it into `anyhow::Error`.

use std::fmt;

/// Why a copula operation could not produce a value.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CopulaError {
  /// A parameter outside its domain; `constraint` is the failed predicate, in the assert form.
  InvalidParameter {
    /// Parameter that failed validation.
    name: &'static str,
    /// Observed value that failed validation.
    value: f64,
    /// Condition violated by the reported value.
    constraint: String,
  },
  /// The copula was queried before `fit`, `set_theta` or a correlation matrix gave it parameters.
  NotFitted,
  /// The data's column count does not match the copula's dimension.
  DimensionMismatch {
    /// Required dimension of the input.
    expected: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// Fewer observations than the fit needs.
  InsufficientData {
    /// Minimum number of observations required by the method.
    needed: usize,
    /// Observed size of the supplied input.
    got: usize,
  },
  /// A value outside `[0, 1]` or a NaN, including a NaN in raw marginal data.
  MarginalOutOfRange {
    /// Zero-based row within the supplied view.
    row: usize,
    /// Zero-based input column, or argument index for separate series.
    column: usize,
    /// The offending value, including any NaN payload.
    value: f64,
  },
  /// A pseudo-observation at 0 or 1, which every parametric fit and the gof test refuse, as ranks
  /// `k/(n + 1)` never reach an end; the empirical copula ranks raw series itself, so takes none.
  MarginalOnBoundary {
    /// Row containing the invalid observation.
    row: usize,
    /// Column of the offending coordinate in the observation matrix.
    column: usize,
    /// Observed value that failed validation.
    value: f64,
  },
  /// A column fails the uniformity test of
  /// [`check_marginal`](crate::traits::BivariateExt::check_marginal), which no fit runs.
  MarginalNotUniform,
  /// Not well-formed: a correlation matrix, a vine or NAC tree, fewer than two dimensions, or data
  /// with no variation (a constant or non-finite margin, an undefined Kendall's τ).
  InvalidStructure(String),
  /// The family has no such operation (an Archimedean generator, an unimplemented fit).
  Unsupported(String),
  /// A numerical inversion did not converge, or a result came out non-finite.
  Numerical(String),
}

impl fmt::Display for CopulaError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      CopulaError::InvalidParameter {
        name,
        value,
        constraint,
      } => write!(
        f,
        "{name} must satisfy `{constraint}`, got {name} = {value:?}"
      ),
      CopulaError::NotFitted => {
        f.write_str("the copula has no parameters yet: fit it or set them first")
      }
      CopulaError::DimensionMismatch { expected, got } => {
        write!(
          f,
          "dimension mismatch: the copula has dim {expected}, the input has {got}"
        )
      }
      CopulaError::InsufficientData { needed, got } => {
        write!(f, "too few observations: {got}, at least {needed} needed")
      }
      CopulaError::MarginalOutOfRange { row, column, value } => {
        if !value.is_nan() {
          f.write_str("marginal values must lie in [0, 1]: ")?;
        }
        write!(f, "column {column} holds {value:?} at row {row}")
      }
      CopulaError::MarginalOnBoundary { row, column, value } => write!(
        f,
        "pseudo-observations must lie inside (0, 1): column {column} holds {value:?} at row {row}"
      ),
      CopulaError::MarginalNotUniform => {
        f.write_str("marginal values do not follow a uniform distribution")
      }
      CopulaError::InvalidStructure(why) => write!(f, "invalid structure: {why}"),
      CopulaError::Unsupported(what) => write!(f, "{what}"),
      CopulaError::Numerical(why) => write!(f, "numerical failure: {why}"),
    }
  }
}

impl std::error::Error for CopulaError {}
