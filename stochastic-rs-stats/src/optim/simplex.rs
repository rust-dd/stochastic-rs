//! Nelder–Mead with Kelley's (1999, §3) test: a step missing the decrease below restarts the
//! simplex down its gradient, a third miss is stagnation; a stop passes O'Neill's (1971) AS 47.
//!
//! $$
//! \bar f^{k+1}-\bar f^k<-\alpha\\,\lVert D(f:S^k)\rVert^2,\qquad D(f:S)=V^{-T}\delta(f:S)
//! $$
//!
//! Reference: Kelley (1999), SIAM J. Optim. 10(1), 43–55
//! Reference: O'Neill (1971), Appl. Stat. 20(3), 338–345, DOI 10.2307/2346772

use std::cell::Cell;
use std::convert::Infallible;
use std::rc::Rc;

use basin::ApplicationStop;
use basin::CostFunction;
use basin::Executor;
use basin::NelderMead;
use basin::SimplexProgress;
use basin::SimplexState;
use basin::State;
use basin::StepOutcome;
use basin::Termination;

use super::SolverStop;
use crate::traits::RealExt;

/// Kelley's `α`; his `nelder.m` scales it by the first simplex's `σ₊/‖D‖`, which makes the test
/// invariant to the units of the objective and of the parameters.
const SUFFICIENT_DECREASE: f64 = 1e-4;

/// Kelley's §4 takes a third failed decrease test as stagnation.
const MAX_RESTARTS: usize = 3;

/// O'Neill's `0.001` of the start simplex's steps, his factorial probe and restart edge; the
/// crate's own choice reuses it as the extent a simplex has contracted to when it may stop.
const FACTORIAL_STEP: f64 = 1e-3;

/// The code of a [`SimplexStandardDeviation`] stop on a small spread; the driver reads it back.
const SPREAD_SMALL: &str = "simplex spread small";

/// The code of its stop on a spread no finite number measures.
const SPREAD_UNDEFINED: &str = "simplex spread undefined";

/// What a small spread of the vertex costs is measured against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spread {
  /// `tolerance·(|f₀| + tolerance)`, `f₀` the start's best cost (R's `nmmin`).
  Relative(f64),
  /// The tolerance itself, in the cost's own unit: what a likelihood's first-order check reads.
  Absolute(f64),
}

/// A stop: the vertex costs' sample standard deviation under its [`Spread`], on a simplex within
/// `0.001` of the start's step per axis.
#[derive(Debug, Clone)]
pub struct SimplexStandardDeviation {
  spread: Spread,
  start: Rc<Cell<Option<f64>>>,
  steps: Rc<Vec<f64>>,
}

impl SimplexStandardDeviation {
  pub fn new(tolerance: f64, steps: Vec<f64>) -> Option<Self> {
    Self::within(Spread::Relative(tolerance), steps)
  }

  pub fn within(spread: Spread, steps: Vec<f64>) -> Option<Self> {
    let (start, steps) = (Rc::new(Cell::new(None)), Rc::new(steps));
    let (Spread::Relative(tolerance) | Spread::Absolute(tolerance)) = spread;
    let valid = tolerance.is_finite() && tolerance >= 0.0;
    valid.then_some(Self {
      spread,
      start,
      steps,
    })
  }

  fn check<S>(&self, state: &S) -> Option<ApplicationStop>
  where
    S: SimplexState<Float = f64, Param = Vec<f64>>,
  {
    let start = self.start.get().unwrap_or(state.costs()[0]);
    self.start.set(Some(start));
    let threshold = match self.spread {
      Spread::Relative(tolerance) => tolerance * (start.abs() + tolerance),
      Spread::Absolute(tolerance) => tolerance,
    };
    let contracted = extents(state.vertices())
      .zip(self.steps.iter())
      .all(|(extent, step)| extent <= FACTORIAL_STEP * step);
    match sample_standard_deviation(state.costs()) {
      Some(sd) => (sd < threshold && contracted).then(|| ApplicationStop::new(SPREAD_SMALL)),
      // Undefined spread must not silently disable the stopping rule.
      None => Some(ApplicationStop::new(SPREAD_UNDEFINED)),
    }
  }
}

/// The largest distance of a vertex from the first along each axis.
fn extents(vertices: &[Vec<f64>]) -> impl Iterator<Item = f64> {
  let distance = move |axis: usize| {
    vertices
      .iter()
      .map(move |v| (v[axis] - vertices[0][axis]).abs())
  };
  (0..vertices[0].len()).map(move |axis| f64::max_or_nan_fold(distance(axis)))
}

pub fn sample_standard_deviation(values: &[f64]) -> Option<f64> {
  if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
    return None;
  }
  // Scaling keeps finite costs from overflowing the mean or squared deviations.
  let scale = f64::max_or_nan_fold(values.iter().map(|value| value.abs()));
  if scale == 0.0 {
    return Some(0.0);
  }
  let mean = values.iter().map(|value| value / scale).sum::<f64>() / values.len() as f64;
  let squared_deviations = values
    .iter()
    .map(|value| (value / scale - mean).powi(2))
    .sum::<f64>();
  let sd = scale * (squared_deviations / (values.len() - 1) as f64).sqrt();
  sd.is_finite().then_some(sd)
}

/// Why a simplex fit stopped; only `Converged` is a convergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplexStop {
  /// The spread and the simplex are small and no point `0.001` of a start step away is lower.
  Converged,
  /// No such point costs another value: the cost does not depend on its parameters there.
  Flat,
  IterationCap,
  /// Three steps missed Kelley's sufficient decrease.
  Stagnated,
  /// The simplex directions are linearly dependent, so it has no gradient.
  Collapsed,
  /// A vertex cost or the tolerance is not finite.
  Undefined,
}

impl SimplexStop {
  pub fn message(self) -> &'static str {
    match self {
      Self::Converged => "converged",
      Self::Flat => "flat objective",
      Self::IterationCap => "iteration cap reached",
      Self::Stagnated | Self::Collapsed => SolverStop::NoProgress.words(),
      Self::Undefined => SolverStop::Failed.words(),
    }
  }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SimplexRun {
  pub best: Vec<f64>,
  pub converged: bool,
  pub stop: SimplexStop,
  pub iterations: u64,
  /// The best vertex at the start and after each iteration; empty unless recorded.
  pub trail: Vec<Vec<f64>>,
}

/// Kelley's simplex gradient `V⁻ᵀδ` of a sorted simplex, with the edge lengths `‖xⱼ − x₁‖`;
/// `None` when the edges are linearly dependent.
fn simplex_gradient(
  vertices: &[Vec<f64>],
  costs: &[f64],
  rows: &mut [Vec<f64>],
  gradient: &mut [f64],
  edges: &mut [f64],
) -> Option<()> {
  let n = rows.len();
  for (j, row) in rows.iter_mut().enumerate() {
    for (i, value) in row[..n].iter_mut().enumerate() {
      *value = vertices[j + 1][i] - vertices[0][i];
    }
    row[n] = costs[j + 1] - costs[0];
    edges[j] = row[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
  }
  for column in 0..n {
    let pivot = (column..n).max_by(|&a, &b| {
      let (a, b) = (rows[a][column].abs(), rows[b][column].abs());
      a.nan_last(&b)
    })?;
    rows.swap(column, pivot);
    let lead = rows[column][column];
    if lead == 0.0 || !lead.is_finite() {
      return None;
    }
    let (pivots, below) = rows.split_at_mut(column + 1);
    let pivot = &pivots[column][column..=n];
    for row in below {
      let factor = row[column] / lead;
      let reduced = row[column..=n].iter_mut().zip(pivot);
      reduced.for_each(|(value, pivot)| *value -= factor * pivot);
    }
  }
  for row in (0..n).rev() {
    let tail = (row + 1..n)
      .map(|k| rows[row][k] * gradient[k])
      .sum::<f64>();
    gradient[row] = (rows[row][n] - tail) / rows[row][row];
  }
  gradient.iter().all(|g| g.is_finite()).then_some(())
}

/// Kelley's oriented restart (3.5): the best vertex and one step of half the shortest edge along
/// each axis, against the gradient's sign as his `nelder.m` takes it (the paper prints it with).
fn oriented_restart(vertices: &[Vec<f64>], gradient: &[f64], edges: &[f64]) -> Vec<Vec<f64>> {
  let step = 0.5 * edges.iter().copied().fold(f64::INFINITY, f64::min);
  let mut simplex = vec![vertices[0].clone()];
  for (axis, slope) in gradient.iter().enumerate() {
    let mut vertex = vertices[0].clone();
    vertex[axis] += if *slope < 0.0 { step } else { -step };
    simplex.push(vertex);
  }
  simplex
}

enum Factorial {
  Minimum,
  Flat,
  Lower(Vec<f64>),
}

/// O'Neill's factorial test: the cost `0.001·step` to each side of `best` along every axis.
fn factorial_test<P>(problem: &P, best: &[f64], cost: f64, steps: &[f64]) -> Factorial
where
  P: CostFunction<Param = Vec<f64>, Output = f64, Error = Infallible>,
{
  let mut moved = false;
  let mut probe = best.to_vec();
  for (axis, step) in steps.iter().enumerate() {
    for side in [FACTORIAL_STEP * step, -FACTORIAL_STEP * step] {
      probe[axis] = best[axis] + side;
      let Ok(beside) = problem.cost(&probe);
      if beside < cost {
        return Factorial::Lower(probe);
      }
      probe[axis] = best[axis];
      moved |= beside != cost;
    }
  }
  if moved {
    Factorial::Minimum
  } else {
    Factorial::Flat
  }
}

/// Nelder–Mead at its standard coefficients with basin's own simplex stops off: the spread
/// criterion and the factorial test alone end a run.
fn standard_simplex() -> NelderMead<Vec<f64>> {
  NelderMead::new()
    .with_absolute_simplex_size_tolerance(None)
    .with_relative_simplex_size_tolerance(None)
    .with_absolute_simplex_cost_tolerance(None)
    .with_relative_simplex_cost_tolerance(None)
}

fn mean(values: &[f64]) -> f64 {
  values.iter().sum::<f64>() / values.len() as f64
}

/// Nelder–Mead from `simplex` under Kelley's decrease test, to a stop that passes O'Neill's
/// factorial test; each restart from a lower point counts as an iteration, so the cap bounds them.
pub fn run_nelder_mead<P>(
  problem: P,
  simplex: Vec<Vec<f64>>,
  max_iters: u64,
  sd_tolerance: f64,
  record: bool,
) -> SimplexRun
where
  P: CostFunction<Param = Vec<f64>, Output = f64, Error = Infallible>,
{
  run_nelder_mead_within(
    problem,
    simplex,
    max_iters,
    Spread::Relative(sd_tolerance),
    record,
  )
}

/// [`run_nelder_mead`] to a stated [`Spread`] of the vertex costs.
pub fn run_nelder_mead_within<P>(
  problem: P,
  simplex: Vec<Vec<f64>>,
  max_iters: u64,
  spread: Spread,
  record: bool,
) -> SimplexRun
where
  P: CostFunction<Param = Vec<f64>, Output = f64, Error = Infallible>,
{
  assert!(
    simplex.len() >= 2,
    "simplex must contain at least two vertices"
  );
  let mut trail = Vec::new();
  let steps = extents(&simplex).collect::<Vec<_>>();
  let Some(criterion) = SimplexStandardDeviation::within(spread, steps.clone()) else {
    let best = simplex[0].clone();
    trail.extend(record.then(|| best.clone()));
    return SimplexRun {
      best,
      converged: false,
      stop: SimplexStop::Undefined,
      iterations: 0,
      trail,
    };
  };
  let mut workspace = None;
  let mut vertices = Vec::new();
  let mut costs = Vec::new();
  let mut simplex = simplex;
  let (mut iterations, mut restarts) = (0, 0);
  let mut alpha = None;
  let (stop, best) = 'run: loop {
    let state = SimplexProgress::from_simplex(simplex);
    let mut stepper = Executor::new(&problem, standard_simplex(), state)
      .max_iter(max_iters - iterations)
      .into_local()
      .stop_when({
        let criterion = criterion.clone();
        move |state| criterion.check(state)
      })
      .into_stepper()
      .expect("calibration objective is infallible");
    loop {
      if record {
        trail.push(stepper.state().param().clone());
      }
      // The step mutates basin's simplex. Reuse the pre-step snapshot across restarts.
      if iterations < max_iters {
        stepper.state().vertices().clone_into(&mut vertices);
        stepper.state().costs().clone_into(&mut costs);
      }
      let outcome = stepper.step().expect("calibration objective is infallible");
      let state = stepper.state();
      if let StepOutcome::Stopped(report) = outcome {
        let best = state.param().clone();
        let stop = match &report.termination {
          Termination::Application(spread) if spread.code == SPREAD_SMALL => {
            match factorial_test(&problem, &best, state.costs()[0], &steps) {
              Factorial::Minimum => SimplexStop::Converged,
              Factorial::Flat => SimplexStop::Flat,
              Factorial::Lower(_) if iterations == max_iters => SimplexStop::IterationCap,
              Factorial::Lower(lower) => {
                iterations += 1;
                simplex = vec![lower.clone()];
                for (axis, step) in steps.iter().enumerate() {
                  let mut vertex = lower.clone();
                  vertex[axis] += FACTORIAL_STEP * step;
                  simplex.push(vertex);
                }
                continue 'run;
              }
            }
          }
          Termination::Limit(_) => SimplexStop::IterationCap,
          _ => SimplexStop::Undefined,
        };
        break 'run (stop, best);
      }
      iterations += 1;
      let (rows, gradient, edges) = workspace.get_or_insert_with(|| {
        let n = vertices.len() - 1;
        (vec![vec![0.0; n + 1]; n], vec![0.0; n], vec![0.0; n])
      });
      let Some(()) = simplex_gradient(&vertices, &costs, rows, gradient, edges) else {
        trail.extend(record.then(|| state.param().clone()));
        break 'run (SimplexStop::Collapsed, state.param().clone());
      };
      let squared_norm = gradient.iter().map(|g| g * g).sum::<f64>();
      let alpha = *alpha.get_or_insert_with(|| {
        let longest = f64::max_or_nan_fold(edges.iter().copied());
        match squared_norm > 0.0 {
          true => SUFFICIENT_DECREASE * longest / squared_norm.sqrt(),
          false => 0.0,
        }
      });
      // A shrink moves every vertex but the best, and Kelley's test reads the other steps.
      let replaced = state.vertices().iter().filter(|v| !vertices.contains(v));
      let decrease = mean(state.costs()) - mean(&costs);
      if replaced.count() == 1 && decrease > -alpha * squared_norm / gradient.len() as f64 {
        restarts += 1;
        if restarts == MAX_RESTARTS {
          trail.extend(record.then(|| state.param().clone()));
          break 'run (SimplexStop::Stagnated, state.param().clone());
        }
        simplex = oriented_restart(&vertices, gradient, edges);
        continue 'run;
      }
    }
  };
  SimplexRun {
    best,
    converged: stop == SimplexStop::Converged,
    stop,
    iterations,
    trail,
  }
}

#[cfg(test)]
mod tests;
