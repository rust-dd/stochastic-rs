use super::in_box::tests::folded;
use super::in_box::tests::outward;
use super::*;
use crate::calibration::stencil::room;

/// `r = [(a − 1) + (b − 1), ε(b − 1) + 1, (a − 1)² + (b − 1)²]`: at `(1, 1)` the columns `(1, 0)`
/// and `(1, ε)` meet the residual `(0, 1)` at cosines 0 and `ε`, and it lies in their span.
struct Valley {
  x: Array1<f64>,
}

const SLANT: f64 = 1e-3;

impl LeastSquaresProblem for Valley {
  fn set_params(&mut self, x: ArrayView1<f64>) {
    self.x.assign(&x);
  }

  fn params(&self) -> Array1<f64> {
    self.x.clone()
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let (a, b) = (self.x[0] - 1.0, self.x[1] - 1.0);
    Some(ndarray::array![a + b, SLANT * b + 1.0, a * a + b * b])
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let (a, b) = (self.x[0] - 1.0, self.x[1] - 1.0);
    Some(ndarray::array![
      [1.0, 1.0],
      [0.0, SLANT],
      [2.0 * a, 2.0 * b]
    ])
  }
}

/// `r = [x − 3, 1]`: one Gauss–Newton step from anywhere lands on the minimum, at cost 1.
struct Offset {
  x: f64,
}

impl LeastSquaresProblem for Offset {
  fn set_params(&mut self, x: ArrayView1<f64>) {
    self.x = x[0];
  }

  fn params(&self) -> Array1<f64> {
    Array1::from_vec(vec![self.x])
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    Some(ndarray::array![self.x - 3.0, 1.0])
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    Some(ndarray::array![[1.0], [0.0]])
  }
}

/// A tolerance of 1e3 stops basin on its own tolerances after one trial, which from `(1, 1)` is a
/// step of the trust region's size, where the third row has raised the cost: the fit stays.
fn valley() -> (Valley, LmReport) {
  let options = LmOptions {
    tolerance: Some(1e3),
    ..LmOptions::default()
  };
  let start = Valley {
    x: ndarray::array![1.0, 1.0],
  };
  minimize(start, options)
}

/// Neither column's own step can lower the cost by `9e-6` of it, `ε² = 1e-6` at most; a step along
/// both at a damping of a sixty-fourth of `σ₁²` lowers it by `3e-5`.
#[test]
fn a_valley_no_column_runs_along_is_not_stationary() {
  let (fitted, report) = valley();
  assert!(report.solver_converged(), "{report:?}");
  assert_eq!(fitted.x, ndarray::array![1.0, 1.0]);
  assert!(
    !report.converged && report.stationarity > STATIONARY,
    "{report:?}"
  );
  assert_eq!(report.message(), "not stationary");
}

/// `Valley` with a third coordinate `c` beside the first, `θ = −|c|` folded at a cap of 0 and
/// started `gap` under it: `r₁ = (a − 1) + (b − 1) + (θ + gap)` is 0 there, and so is `c`'s slope.
struct Jammed {
  x: Array1<f64>,
  gap: f64,
}

impl LeastSquaresProblem for Jammed {
  fn set_params(&mut self, x: ArrayView1<f64>) {
    self.x.assign(&x);
  }

  fn params(&self) -> Array1<f64> {
    self.x.clone()
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let (a, b, theta) = (self.x[0] - 1.0, self.x[1] - 1.0, -self.x[2].abs());
    Some(ndarray::array![
      a + b + (theta + self.gap),
      SLANT * b + 1.0,
      a * a + b * b
    ])
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let (a, b) = (self.x[0] - 1.0, self.x[1] - 1.0);
    let fold = if self.x[2] > 0.0 { -1.0 } else { 1.0 };
    Some(ndarray::array![
      [1.0, 1.0, fold],
      [0.0, SLANT, 0.0],
      [2.0 * a, 2.0 * b, 0.0]
    ])
  }
}

fn capped_rooms(x: ArrayView1<f64>) -> Room {
  let values = ndarray::array![x[0], x[1], -x[2].abs()];
  let free = (f64::NEG_INFINITY, f64::INFINITY);
  let folds = ndarray::array![1.0, 1.0, if x[2] > 0.0 { -1.0 } else { 1.0 }];
  room(
    &values,
    &[free, free, (f64::NEG_INFINITY, 0.0)],
    folds.view(),
  )
}

/// `1e-9` under the cap every path step carries `c` over it and the fold turns `r₁` back; the
/// path holds `c` and steps over the valley's own columns. A quarter under, `c` stays in its box.
#[test]
fn a_valley_jammed_beside_a_cap_is_not_stationary() {
  let options = LmOptions {
    tolerance: Some(1e3),
    ..LmOptions::default()
  };
  for gap in [1e-9, 0.25] {
    let start = ndarray::array![1.0, 1.0, -gap];
    let jammed = Jammed {
      x: start.clone(),
      gap,
    };
    let (fitted, report) = minimize_in_box(jammed, options.clone(), capped_rooms);
    assert!(report.solver_converged(), "{gap}: {report:?}");
    assert_eq!(fitted.x, start, "{gap}");
    assert!(
      !report.converged && report.stationarity > STATIONARY,
      "{gap}: {report:?}"
    );
    assert_eq!(report.message(), "not stationary", "{gap}");
  }
}

/// One iteration is the cap and the step onto the minimum: the solver has not stopped itself.
#[test]
fn a_minimum_reached_at_the_cap_is_converged() {
  let capped = LmOptions {
    max_iterations: Some(1),
    ..LmOptions::default()
  };
  let (fitted, report) = minimize(Offset { x: 1.0 }, capped);
  assert!(!report.solver_converged(), "{report:?}");
  assert!((fitted.x - 3.0).abs() < 1e-12, "{}", fitted.x);
  assert!(report.converged, "{report:?}");
  assert_eq!((report.message(), report.checked), ("converged", 1));
}

/// A cap, a budget and a failed trial: stops that are not the solver's own, short of a minimum.
fn stops() -> [(SolverStop, LmReport); 3] {
  let stopped = |options: LmOptions, fail_at: Option<usize>| {
    let mut problem = tests::Rosenbrock::new();
    problem.fail_at = fail_at;
    let (_, report) = minimize(problem, options);
    (report.reason, report)
  };
  let capped = LmOptions {
    max_iterations: Some(2),
    ..LmOptions::default()
  };
  let short = LmOptions {
    patience: 1,
    ..LmOptions::default()
  };
  [
    stopped(capped, None),
    stopped(short, None),
    stopped(LmOptions::default(), Some(5)),
  ]
}

#[test]
fn an_exact_fit_is_converged_whatever_stopped_the_solve() {
  let reasons = [
    SolverStop::IterationCap,
    SolverStop::EvaluationBudget,
    SolverStop::Failed,
  ];
  for ((reason, report), want) in stops().into_iter().zip(reasons) {
    assert_eq!(reason, want, "{report:?}");
    assert_eq!(
      (report.converged, report.message()),
      (false, want.words()),
      "{report:?}"
    );
    let exact = report.settled(3e-8, &[3.0], PRICER_ACCURACY);
    assert_eq!((exact.converged, exact.message()), (true, "converged"));
    let short = report.settled(4e-8, &[3.0], PRICER_ACCURACY);
    assert_eq!((short.converged, short.message()), (false, want.words()));
  }
}

/// A start with no value and a Jacobian no parameter moves have no point to call exact.
#[test]
fn a_fit_without_a_point_or_with_a_flat_jacobian_is_never_exact() {
  let mut unstarted = tests::Rosenbrock::new();
  unstarted.fail_at = Some(1);
  let (_, report) = minimize(unstarted, LmOptions::default());
  let settled = report.settled(0.0, &[3.0], PRICER_ACCURACY);
  assert_eq!(
    (settled.converged, settled.message()),
    (false, "solver failed")
  );
  let (_, report) = minimize(tests::Flat, LmOptions::default());
  let settled = report.settled(0.0, &[3.0], PRICER_ACCURACY);
  assert_eq!(
    (settled.converged, settled.message()),
    (false, "flat objective")
  );
}

/// One residual at the point, eight for a column whose cosine is over the bound and
/// thirty-five rungs.
#[test]
fn the_check_spends_at_most_its_bound_and_one_evaluation_at_a_minimum() {
  let bound = |dimension: usize| 1 + 8 * dimension + 35;
  let mut optimum = tests::Rosenbrock::new();
  optimum.set_params(ndarray::array![1.0, 1.0].view());
  let (_, rested) = minimize(optimum, LmOptions::default());
  assert_eq!((rested.converged, rested.checked), (true, 1));
  let (_, held) = minimize_in_box(folded([1.0, 0.0], -0.5), LmOptions::default(), outward);
  assert!(held.converged && held.checked <= bound(2), "{held:?}");
  let (_, open) = valley();
  assert!(open.checked > 1 && open.checked <= bound(2), "{open:?}");
  for (_, report) in stops() {
    assert!(
      report.checked >= 1 && report.checked <= bound(2),
      "{report:?}"
    );
  }
}
