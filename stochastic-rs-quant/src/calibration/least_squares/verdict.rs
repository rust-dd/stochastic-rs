//! What a least-squares fit's verdict rests on: the bound on a stationary point's measure, the
//! exact fit, the first-order check of a fit without a Jacobian, and a report's words.

use stochastic_rs_stats::optim::SolverStop;
use stochastic_rs_stats::optim::squares_stop;

use super::LmReport;

/// The bound on the measure of a converged fit: the crate's own fits read 6.6e-4 or less at a
/// minimum, 1.7e-2 resting on a clamp, which stays converged, and 7.2e-2 or more short of one.
pub(super) const STATIONARY: f64 = 3e-3;

/// The pricers' relative accuracy, the Fourier integrals' own tolerance: an rmse this share of
/// the quotes' root mean square is noise, and its angle to the Jacobian means nothing.
pub(crate) const PRICER_ACCURACY: f64 = 1e-8;

/// Whether `rmse` is within `accuracy` of `market`'s root mean square.
pub(crate) fn exact(rmse: f64, market: &[f64], accuracy: f64) -> bool {
  let size = (market.iter().map(|q| q * q).sum::<f64>() / market.len() as f64).sqrt();
  rmse <= accuracy * size
}

/// The first-order check of a sum of squares over its box for a fit with no Jacobian: a gain counts
/// above `floor` and `STATIONARY²` of the cost, what a column's step at that measure lowers it by.
pub(crate) fn boxed_stop(
  cost: impl Fn(&[f64]) -> Option<f64>,
  at: &[f64],
  boxed: &[(&str, f64, f64)],
  floor: f64,
  search: SolverStop,
) -> (bool, String) {
  squares_stop(cost, at, boxed, floor, STATIONARY * STATIONARY, search)
}

impl LmReport {
  /// Why the fit stopped, in the crate's own words: a `CalibrationResult::message` that basin's
  /// renames do not reach.
  pub fn message(&self) -> &'static str {
    match self.reason {
      _ if self.flat => "flat objective",
      SolverStop::Converged if self.converged => "converged",
      SolverStop::Converged => "not stationary",
      stop => stop.words(),
    }
  }

  /// Whether the solver itself stopped on its tolerances, before the first-order check.
  pub(crate) fn solver_converged(&self) -> bool {
    self.reason == SolverStop::Converged
  }

  /// Where the solver stopped, a fit whose `rmse` is within `accuracy` of `market`'s root mean
  /// square is converged: the pricers' accuracy is `1e-8`, an f32 surrogate's `8·f32::EPSILON`.
  pub fn settled(self, rmse: f64, market: &[f64], accuracy: f64) -> Self {
    let repriced = self.solver_converged() && !self.flat && exact(rmse, market, accuracy);
    Self {
      converged: self.converged || repriced,
      ..self
    }
  }
}
