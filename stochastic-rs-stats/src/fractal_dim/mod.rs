//! Fractal-dimension estimators behind `FractalDimEstimator`: Higuchi curve length and variogram.
//!
//! [`Higuchi`] and [`Variogram`] also answer `H = 2 − D` through [`crate::hurst::HurstEstimator`].

use ndarray::ArrayView1;

use crate::StatsError;
use crate::traits::FloatExt;

pub mod higuchi;
pub mod variogram;

pub use higuchi::Higuchi;
pub use variogram::Variogram;

/// A fractal-dimension estimator: it owns its configuration and reads one series into an [`FdFit`];
/// implemented by [`Higuchi`] and [`Variogram`].
pub trait FractalDimEstimator<T: FloatExt> {
  /// `D` of `x`; `Err` on a constant series, a configuration out of range or too few points.
  fn estimate(&self, x: ArrayView1<T>) -> Result<FdFit<T>, StatsError>;
}

/// Point estimate plus method-specific diagnostics for the fractal
/// dimension `D`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FdFit<T: FloatExt = f64> {
  /// Point estimate of the fractal dimension.
  pub d: T,
  /// Number of observations consumed.
  pub nobs: usize,
  /// Method-specific auxiliary information.
  pub diagnostic: FdDiagnostic<T>,
}

impl<T: FloatExt> FdFit<T> {
  /// A custom [`FractalDimEstimator`] can pass [`FdDiagnostic::None`] without auxiliary data.
  pub const fn new(d: T, nobs: usize, diagnostic: FdDiagnostic<T>) -> Self {
    Self {
      d,
      nobs,
      diagnostic,
    }
  }
}

/// Method-specific auxiliary information returned alongside the
/// fractal-dimension estimate.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum FdDiagnostic<T: FloatExt> {
  /// Higuchi log-log regression diagnostics.
  LogLogRegression {
    /// Fitted change in the log statistic per unit change in log scale.
    slope: T,
    /// Fitted offset of the log-scale regression.
    intercept: T,
    /// Fraction of variation explained by the fitted log-scale relationship.
    r_squared: T,
    /// Logarithms of the scales used as regression inputs.
    log_scales: Vec<T>,
    /// Logarithms of the measured statistics at those scales.
    log_stats: Vec<T>,
  },
  /// Variogram-ratio diagnostics.
  VariogramRatio {
    /// Variation measured at the shorter lag.
    v_short: T,
    /// Variation measured at the longer lag.
    v_long: T,
  },
  /// No diagnostic available.
  None,
}
