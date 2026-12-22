//! The accepted point, kept with the objective until its final prices are known.

use basin::Jacobian;
use basin::Residual;

use super::LeastSquaresProblem;
use super::LmReport;
use super::Objective;
use super::PRICER_ACCURACY;
use super::Run;
use super::STATIONARY;
use super::SolverStop;
use super::exact;
use crate::loss;

/// A completed solve awaiting the caller's unweighted market repricing.
#[must_use]
pub struct Solution<P> {
  pub(super) objective: Objective<P>,
  pub(super) run: Run,
}

impl<P: LeastSquaresProblem> Solution<P> {
  /// The accepted point, restored even if the last trial was rejected.
  pub fn problem(&mut self) -> &P {
    self.objective.model.get_mut()
  }

  /// Use the caller's final model prices, including any projection, to decide
  /// whether the first-order check is needed.
  pub(crate) fn repriced(
    mut self,
    model: &[f64],
    market: impl FnOnce(&P) -> &[f64],
  ) -> (P, LmReport) {
    let market = market(self.problem());
    let matched = exact(loss::rmse(market, model), market, PRICER_ACCURACY);
    self.finish(matched)
  }

  /// Finish at the accuracy of the caller's pricer. An exact fit still needs
  /// a non-flat objective. Its unread stationarity is reported as NaN.
  pub fn settled(self, rmse: f64, market: &[f64], accuracy: f64) -> (P, LmReport) {
    self.finish(exact(rmse, market, accuracy))
  }

  pub(super) fn finish(self, matched: bool) -> (P, LmReport) {
    let Self { objective, run } = self;
    let solved = objective.evaluations.get();
    let stationarity = if !run.started {
      0.0
    } else if matched {
      // A budget can stop the solve on a step, before the Jacobian at its
      // endpoint. The original flatness rule uses the full, pulled rows.
      if !objective.flat.get() && !objective.checked_here.get() {
        // A caller may have consumed the forward pass during repricing.
        // Refresh the model's cache even when basin still has its residuals.
        if (&objective).residual(&run.best).is_ok() {
          let _ = (&objective).jacobian(&run.best);
        }
      }
      f64::NAN
    } else {
      objective.stationarity(&run.best)
    };
    let flat = objective.flat.get();
    let evaluations = objective.evaluations.get();
    let mut model = objective.model.into_inner();
    if solved > 0 {
      // The first-order check may have evaluated a neighbouring point.
      model.set_params(run.best.view());
    }
    (
      model,
      LmReport {
        converged: run.started && !flat && (matched || stationarity <= STATIONARY),
        evaluations,
        checked: evaluations - solved,
        iterations: run.iterations,
        reason: run.reason,
        started: run.started || flat,
        flat,
        stationarity,
      },
    )
  }

  pub(in crate::calibration) fn iterations(&self) -> usize {
    self.run.iterations
  }

  pub(in crate::calibration) fn solver_converged(&self) -> bool {
    self.run.reason == SolverStop::Converged
  }

  /// A reseat inspects the final slopes. Its restart decision depends on the
  /// solver stop, so no stationarity walk is needed on discarded passes.
  pub(in crate::calibration) fn stopped(&mut self) -> Option<&mut P> {
    (self.run.started || self.objective.flat.get()).then(|| self.objective.model.get_mut())
  }

  pub(in crate::calibration) fn into_problem(self) -> P {
    self.objective.model.into_inner()
  }
}
