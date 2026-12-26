//! `MultivariateExt` — multivariate copula trait.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;

use crate::error::CopulaError;
use crate::multivariate::MultivariateFamily;

/// `cdf`, `pdf` and `log_pdf` answer `MarginalOutOfRange` for a value outside `[0, 1]` or NaN, and
/// `pdf` and `log_pdf` are NaN on the boundary; `fit` answers `MarginalOnBoundary` for a 0 or 1.
pub trait MultivariateExt {
  /// Which family this copula is.
  fn family(&self) -> MultivariateFamily;

  /// `n` rows from `seed` inside `(0, 1)` (a rounded 0 or 1 moves one ulp in): a fresh
  /// `Deterministic` replays them, a shared one advances; generic over the seed, so not on `dyn`.
  fn sample<S: SeedExt>(&self, n: usize, seed: &S) -> Result<ndarray::Array2<f64>, CopulaError>
  where
    Self: Sized;

  /// Estimates dependence from one observation per row.
  fn fit(&mut self, x: ndarray::ArrayView2<f64>) -> Result<(), CopulaError>;

  /// Checks the model parameters alone. Returns `NotFitted` if they have yet to be set.
  fn check_fit(&self) -> Result<(), CopulaError>;

  /// Checks the model parameters, the column count and then the closed unit cube, in that order.
  fn check_input(&self, x: ndarray::ArrayView2<f64>) -> Result<(), CopulaError>;

  /// Joint density for each row of marginal probabilities.
  fn pdf(&self, x: ndarray::ArrayView2<f64>) -> Result<Array1<f64>, CopulaError>;

  /// Natural logarithm of the joint density on the unit cube.
  fn log_pdf(&self, x: ndarray::ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
    Ok(self.pdf(x)?.ln())
  }

  /// Joint cumulative probability for each row of marginal probabilities.
  fn cdf(&self, x: ndarray::ArrayView2<f64>) -> Result<Array1<f64>, CopulaError>;
}
