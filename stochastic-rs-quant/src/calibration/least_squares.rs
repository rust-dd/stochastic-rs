//! Adapts stateful calibration objectives to basin's residual and Jacobian callbacks, solving
//! `min ½‖r(x)‖²` by trust-region LM, pivoted QR for the larger fits and Cholesky for the others.
//!
//! Reference: Moré (1978), Lect. Notes Math., 105–116, DOI 10.1007/BFb0067700

use std::cell::Cell;
use std::cell::RefCell;

use basin::EvaluationKind;
use basin::Executor;
use basin::Jacobian;
use basin::LevenbergMarquardt;
use basin::LmDamping;
use basin::PointState;
use basin::Residual;
use basin::Solver;
use basin::State;
use basin::StepOutcome;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use crate::LossMetric;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationHistory;
use crate::calibration::Regularization;

/// Internal bridge shared by the quant calibrators and the AI surrogate.
/// Model coordinates and parameter projections remain owned by the calibrator.
pub trait LeastSquaresProblem {
  fn set_params(&mut self, params: ArrayView1<f64>);

  fn params(&self) -> Array1<f64>;

  /// `&mut self` so a problem can keep the evaluation that [`accept`](Self::accept) records.
  fn residuals(&mut self) -> Option<Array1<f64>>;

  fn jacobian(&self) -> Option<Array2<f64>>;

  /// The point of the last `residuals` call is the start or a step the optimiser accepted; a
  /// recorded trail keeps it.
  fn accept(&mut self) {}

  /// The parameters a Tikhonov pull acts on, in the calibrator's natural order; by default the
  /// optimiser's coordinates.
  fn natural_params(&self) -> Vec<f64> {
    self.params().to_vec()
  }

  /// `∂θ/∂x` of [`natural_params`](Self::natural_params): a row per parameter, a column per
  /// coordinate; the identity by default.
  fn natural_jacobian(&self) -> Array2<f64> {
    Array2::eye(self.params().len())
  }
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LmOptions {
  pub tolerance: Option<f64>,
  pub patience: usize,
  /// Use pivoted QR for fits that need its additional rank robustness.
  pub pivoted_qr: bool,
  /// Iteration cap under the evaluation budget; `None` caps at the budget itself.
  pub max_iterations: Option<usize>,
  /// Rows `√λⱼ(θⱼ − θ⁰ⱼ)` on the problem's natural parameters, appended to its residuals.
  pub regularization: Option<Regularization>,
}

impl Default for LmOptions {
  fn default() -> Self {
    Self {
      tolerance: None,
      patience: 100,
      pivoted_qr: true,
      max_iterations: None,
      regularization: None,
    }
  }
}

impl LmOptions {
  /// The stepper iterations a fit of `dimension` coordinates may take: `max_iterations` under
  /// the evaluation budget.
  pub(crate) fn iteration_cap(&self, dimension: usize) -> usize {
    let budget = self.patience.saturating_mul(dimension.saturating_add(1));
    self.max_iterations.map_or(budget, |n| n.min(budget))
  }
}

#[derive(Clone, Copy, Debug)]
pub struct LmReport {
  /// The returned point is stationary, or a fit [`settled`](Self::settled) as exact, whatever
  /// stopped the solve; `message()` is `converged` exactly then.
  pub converged: bool,
  /// Residual evaluations, the budget's unit: the solve's, which the budget bounds, and `checked`.
  pub evaluations: usize,
  /// Those of `evaluations` the first-order check at the returned point made, outside the budget:
  /// at most `1 + 8p + 35` for `p` coordinates, zero or one when repricing settles an exact fit.
  pub checked: usize,
  /// Stepper iterations, one that rejects its trial included: the cap's unit.
  pub iterations: usize,
  reason: SolverStop,
  /// The start's residuals and Jacobian evaluated finite; without them the fit has no iterate.
  pub started: bool,
  /// The fit stopped where `‖Dx‖ ≤ ε‖r‖`: no step the size of `x` moves a residual's last bit.
  pub flat: bool,
  /// The first-order reading at the returned point: `maxⱼ |Jⱼᵀr| / (‖Jⱼ‖‖r‖)` over the columns a
  /// step lowers the cost along, or the root of the share a path step lowers it by; NaN if unread.
  pub stationarity: f64,
}

/// `Jⱼᵀr / (‖Jⱼ‖‖r‖)` per column, signed; 0 for a zero column or a zero residual.
fn column_cosines(residuals: &Array1<f64>, jacobian: &Array2<f64>) -> Vec<f64> {
  let norm = residuals.dot(residuals).sqrt();
  let cosine = |column: ndarray::ArrayView1<f64>| {
    let scale = column.dot(&column).sqrt() * norm;
    if scale == 0.0 {
      0.0
    } else {
      column.dot(residuals) / scale
    }
  };
  jacobian.columns().into_iter().map(cosine).collect()
}

fn pulled_residuals<P: LeastSquaresProblem>(
  problem: &mut P,
  pull: Option<&Regularization>,
) -> Option<Array1<f64>> {
  let residuals = problem.residuals().filter(|r| !r.is_empty())?;
  Some(match pull {
    Some(reg) => reg.augment_residuals(residuals, &problem.natural_params()),
    None => residuals,
  })
}

fn pulled_jacobian<P: LeastSquaresProblem>(
  problem: &P,
  pull: Option<&Regularization>,
) -> Option<Array2<f64>> {
  let jacobian = problem.jacobian()?;
  Some(match pull {
    Some(reg) => reg.augment_jacobian(jacobian, reg.jacobian_rows(problem.natural_jacobian())),
    None => jacobian,
  })
}

/// The signed cosines of the first-order check at the problem's point, an active pull's rows
/// included as `minimize` appends them.
pub(crate) fn cosines<P: LeastSquaresProblem>(
  problem: &mut P,
  pull: Option<&Regularization>,
) -> Option<Vec<f64>> {
  let pull = pull.filter(|reg| reg.is_active());
  let residuals = pulled_residuals(problem, pull)?;
  Some(column_cosines(&residuals, &pulled_jacobian(problem, pull)?))
}

/// The cosines before logistic scaling, so a coordinate rounded onto its bound keeps a column.
/// Both the price and the pull must include any coupling between the bounded coordinates.
pub(crate) fn unscaled_cosines<P: LeastSquaresProblem>(
  problem: &mut P,
  jacobian: Array2<f64>,
  natural: impl FnOnce(&P) -> Array2<f64>,
  pull: Option<&Regularization>,
) -> Option<Vec<f64>> {
  let pull = pull.filter(|reg| reg.is_active());
  let residuals = pulled_residuals(problem, pull)?;
  let jacobian = match pull {
    Some(reg) => {
      let rows = reg.jacobian_rows(natural(problem));
      reg.augment_jacobian(jacobian, rows)
    }
    None => jacobian,
  };
  Some(column_cosines(&residuals, &jacobian))
}

impl LmReport {
  /// The fit as a `Calibrated`: loss and worst error of `model` against `market`, and this stop,
  /// converged if its point is stationary or exact; `Optimizer` when the start left none.
  pub(crate) fn calibrated<P>(
    &self,
    params: P,
    market: &[f64],
    model: &[f64],
    metrics: &[LossMetric],
    history: Vec<CalibrationHistory<P>>,
  ) -> Result<Calibrated<P>, QuantError> {
    if !self.started {
      return Err(QuantError::Optimizer {
        what: "levenberg-marquardt fit",
        reason: "the start's residuals or Jacobian are not finite".into(),
      });
    }
    Ok(self.fit(params, market, model, metrics, history))
  }

  /// The fit as [`calibrated`](Self::calibrated) builds it, a start it could not evaluate included:
  /// that one reads `solver failed` at the start's parameters.
  pub(crate) fn fit<P>(
    &self,
    params: P,
    market: &[f64],
    model: &[f64],
    metrics: &[LossMetric],
    history: Vec<CalibrationHistory<P>>,
  ) -> Calibrated<P> {
    Calibrated::repriced(params, market, model, metrics, self.converged)
      .with_iterations(self.iterations)
      .with_message(self.message())
      .with_history(history)
  }
}

struct Objective<P> {
  model: RefCell<P>,
  coordinates: RefCell<Option<Array1<f64>>>,
  evaluations: Cell<usize>,
  /// The rows of the last residual call at `coordinates`; basin asks for each Jacobian after them.
  rows: RefCell<Option<Array1<f64>>>,
  /// The largest `|xⱼ|` a Jacobian was asked at, the size the flat rule gives each column.
  sizes: RefCell<Array1<f64>>,
  flat: Cell<bool>,
  /// The flatness test has run on the current coordinates.
  checked_here: Cell<bool>,
  /// An active pull only, so a zero-weight one leaves the fit as it is without one.
  regularization: Option<Regularization>,
  bounds: Option<Bounds>,
  /// The Jacobian at `coordinates` before a column is held, for a restart from the same point.
  slopes: RefCell<Option<Array2<f64>>>,
}

impl<P: LeastSquaresProblem> Objective<P> {
  fn at(&self, x: &Array1<f64>) -> std::cell::RefMut<'_, P> {
    let mut coordinates = self.coordinates.borrow_mut();
    let mut model = self.model.borrow_mut();
    if coordinates.as_ref() != Some(x) {
      model.set_params(x.view());
      *coordinates = Some(x.clone());
      self.checked_here.set(false);
      *self.rows.borrow_mut() = None;
      *self.slopes.borrow_mut() = None;
    }
    // Reusing the same coordinates preserves the surrogate's cached forward pass.
    model
  }
}

impl<P: LeastSquaresProblem> Residual for &Objective<P> {
  type Param = Array1<f64>;
  type Output = Array1<f64>;
  type Error = ();

  fn residual(&self, x: &Self::Param) -> Result<Self::Output, Self::Error> {
    self.evaluations.set(self.evaluations.get() + 1);
    let mut model = self.at(x);
    let residuals = pulled_residuals(&mut *model, self.regularization.as_ref()).ok_or(())?;
    // Nonfinite trial residuals reject the step and shrink basin's trust radius.
    // A nonfinite starting point has no accepted fit to recover from.
    if self.evaluations.get() == 1 && residuals.iter().any(|v| !v.is_finite()) {
      return Err(());
    }
    *self.rows.borrow_mut() = Some(residuals.clone());
    Ok(residuals)
  }
}

impl<P: LeastSquaresProblem> Jacobian for &Objective<P> {
  type Jacobian = Array2<f64>;

  fn jacobian(&self, x: &Self::Param) -> Result<Self::Jacobian, Self::Error> {
    let mut model = self.at(x);
    let pull = self.regularization.as_ref();
    let mut jacobian = match self.slopes.borrow_mut().take() {
      Some(jacobian) => jacobian,
      None => pulled_jacobian(&*model, pull).ok_or(())?,
    };
    if jacobian.iter().any(|v| !v.is_finite()) {
      return Err(());
    }
    let mut rows = self.rows.borrow_mut();
    let residuals = match rows.take() {
      Some(residuals) => residuals,
      None => pulled_residuals(&mut *model, pull).ok_or(())?,
    };
    // Moré's ‖Dx‖ of (8.3), D the column norms, x at its largest so far: a minimum near the
    // origin is not flat. A fit that never left the origin is sized by ‖D‖ alone.
    let mut sizes = self.sizes.borrow_mut();
    sizes.zip_mut_with(x, |size, x| *size = size.max(x.abs()));
    let origin = sizes.iter().all(|v| *v == 0.0);
    let scaled = jacobian
      .columns()
      .into_iter()
      .zip(sizes.iter())
      .map(|(column, x)| {
        let size = if origin { 1.0 } else { *x };
        column.dot(&column) * size * size
      });
    let norm = residuals.dot(&residuals).sqrt();
    if norm > 0.0 && scaled.sum::<f64>().sqrt() <= f64::EPSILON * norm {
      self.flat.set(true);
      return Err(());
    }
    self.checked_here.set(true);
    let held = match &self.bounds {
      Some(bounds) => {
        *self.slopes.borrow_mut() = Some(jacobian.clone());
        bounds.hold(x, &mut jacobian, &residuals)
      }
      None => Ok(()),
    };
    *rows = Some(residuals);
    held.map(|()| jacobian)
  }
}

/// Runs basin with the calibrators' existing relative tolerances and residual budget.
pub fn minimize<P: LeastSquaresProblem>(problem: P, options: LmOptions) -> (P, LmReport) {
  solve(problem, options).finish(false)
}

/// Solve now and check the returned point after the caller reprices its market.
pub fn solve<P: LeastSquaresProblem>(problem: P, options: LmOptions) -> Solution<P> {
  drive(problem, options, None, RestartPolicy::Immediate)
}

/// The eager boxed solve used by the direct stationarity tests.
#[cfg(test)]
fn minimize_in_box<P: LeastSquaresProblem>(
  problem: P,
  options: LmOptions,
  rooms: impl Fn(ArrayView1<f64>) -> Room + 'static,
) -> (P, LmReport) {
  solve_in_box(problem, options, rooms).finish(false)
}

/// [`solve`] for a problem whose map folds or clamps at a box: a coordinate whose step reaches
/// a bound the cost falls across, as `rooms` and `in_box::cut` tell, is set on it and held there.
pub(crate) fn solve_in_box<P: LeastSquaresProblem>(
  problem: P,
  options: LmOptions,
  rooms: impl Fn(ArrayView1<f64>) -> Room + 'static,
) -> Solution<P> {
  solve_in_box_with_policy(problem, options, rooms, RestartPolicy::Immediate)
}

/// How a boxed solve handles repeated active-set changes within the original budget.
#[derive(Clone, Copy)]
pub(super) enum RestartPolicy {
  Immediate,
  LimitRadius(f64),
  SettleReentries,
}

/// As [`solve_in_box`], with an optional initial trust radius factor for repeated
/// changes of the active set. Each new solve still uses the remaining budget.
pub(super) fn solve_in_box_with_restart_bound<P: LeastSquaresProblem>(
  problem: P,
  options: LmOptions,
  rooms: impl Fn(ArrayView1<f64>) -> Room + 'static,
  restart_bound: Option<f64>,
) -> Solution<P> {
  let policy = restart_bound.map_or(RestartPolicy::Immediate, RestartPolicy::LimitRadius);
  solve_in_box_with_policy(problem, options, rooms, policy)
}

pub(super) fn solve_in_box_with_policy<P: LeastSquaresProblem>(
  problem: P,
  options: LmOptions,
  rooms: impl Fn(ArrayView1<f64>) -> Room + 'static,
  policy: RestartPolicy,
) -> Solution<P> {
  drive(problem, options, Some(Box::new(rooms)), policy)
}

fn drive<P: LeastSquaresProblem>(
  problem: P,
  options: LmOptions,
  rooms: Option<Rooms>,
  policy: RestartPolicy,
) -> Solution<P> {
  let initial = problem.params();
  let max_iter = options.iteration_cap(initial.len());
  let objective = Objective {
    model: RefCell::new(problem),
    coordinates: RefCell::new(None),
    evaluations: Cell::new(0),
    rows: RefCell::new(None),
    sizes: RefCell::new(Array1::zeros(initial.len())),
    flat: Cell::new(false),
    checked_here: Cell::new(false),
    regularization: options.regularization.filter(Regularization::is_active),
    bounds: rooms.map(|rooms| Bounds::new(rooms, initial.len(), policy)),
    slopes: RefCell::new(None),
  };
  let tolerance = options.tolerance.unwrap_or(30.0 * f64::EPSILON);
  let gradient_tolerance = if options.tolerance.is_some() {
    0.0
  } else {
    tolerance
  };
  let budget = options
    .patience
    .saturating_mul(initial.len().saturating_add(1));
  if options.patience == 0 || !tolerance.is_finite() || tolerance < 0.0 || initial.is_empty() {
    return Solution {
      objective,
      run: Run {
        best: initial,
        reason: SolverStop::Failed,
        iterations: 0,
        started: false,
      },
    };
  }
  let dimension = initial.len();
  let mut restarts = 0;
  let solve = |from, budget, max_iter, opens: bool| {
    let lm = LevenbergMarquardt::<Array1<f64>, Array2<f64>>::new()
      .with_damping(LmDamping::TrustRegion)
      .with_absolute_gradient_infinity_tolerance(None)
      .with_gradient_orthogonality_tolerance(gradient_tolerance)
      .with_relative_model_reduction_tolerance(tolerance)
      .with_relative_trust_radius_tolerance(tolerance);
    // Allow one restart per coordinate. Even a refused projection resets the trust radius.
    restarts += usize::from(!opens);
    let lm = match policy {
      RestartPolicy::LimitRadius(factor) if restarts > dimension => {
        lm.with_initial_step_bound(factor)
      }
      _ => lm,
    };
    if options.pivoted_qr {
      run(
        &objective,
        lm.with_pivoted_qr(),
        from,
        budget,
        max_iter,
        opens,
      )
    } else {
      run(&objective, lm, from, budget, max_iter, opens)
    }
  };
  let mut run = restarted(&objective, initial, (budget, max_iter), solve);
  if let Some(bounds) = &objective.bounds {
    run.best = bounds.settled(&objective, run.best);
  }
  if objective.flat.get() && !run.started {
    objective.model.borrow_mut().accept();
  }
  // The caller must reprice the accepted point, even after a rejected trial.
  drop(objective.at(&run.best));
  Solution { objective, run }
}

/// One solve: the last point it accepted, why it stopped, and its stepper iterations.
struct Run {
  best: Array1<f64>,
  reason: SolverStop,
  iterations: usize,
  started: bool,
}

/// `opens`: the start is a point the trail does not hold yet.
fn run<'a, P, So>(
  objective: &'a Objective<P>,
  solver: So,
  initial: Array1<f64>,
  budget: usize,
  max_iter: usize,
  opens: bool,
) -> Run
where
  P: LeastSquaresProblem,
  So: Solver<&'a Objective<P>, PointState<Array1<f64>>, Error = ()>,
{
  let mut best = initial.clone();
  let mut iterations = 0;
  let mut started = false;
  let reason = match Executor::new(objective, solver, PointState::new(initial))
    .max_iter(max_iter as u64)
    .max_evaluations(EvaluationKind::Residual, budget as u64)
    .into_stepper()
  {
    Err(()) => SolverStop::Failed,
    Ok(mut stepper) => {
      started = true;
      // `into_stepper` evaluated the start last, so the trail opens with it.
      if opens {
        objective.model.borrow_mut().accept();
      }
      loop {
        let cost = stepper
          .state()
          .best()
          .map_or(f64::INFINITY, |(_, cost)| cost);
        match stepper.step() {
          Err(()) => break SolverStop::Failed,
          Ok(outcome) => {
            // basin's LM moves its iterate only to a trial that lowers the cost.
            let improved = stepper.state().best().filter(|(_, lower)| *lower < cost);
            if let Some((point, _)) = improved {
              best.clone_from(point);
              objective.model.borrow_mut().accept();
            }
            match outcome {
              // The step that stops a solve is not counted: a converged pass ends under its cap.
              StepOutcome::Continue => iterations = stepper.state().iter() as usize,
              StepOutcome::Stopped(report) => break SolverStop::from(&report.termination),
            }
          }
        }
      }
    }
  };
  Run {
    best,
    reason,
    iterations,
    started,
  }
}

mod in_box;
mod solution;
mod trail;
mod verdict;

use in_box::Bounds;
#[cfg(test)]
pub(crate) use in_box::HELD;
pub(crate) use in_box::Room;
use in_box::Rooms;
use in_box::restarted;
pub use solution::Solution;
use stochastic_rs_stats::optim::SolverStop;
pub(crate) use trail::Trail;
pub(crate) use verdict::PRICER_ACCURACY;
use verdict::STATIONARY;
pub(crate) use verdict::boxed_stop;
pub(crate) use verdict::exact;

#[cfg(test)]
pub(crate) mod checks;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod verdict_tests;
