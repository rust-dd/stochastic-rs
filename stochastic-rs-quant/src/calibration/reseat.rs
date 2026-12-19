use crate::calibration::least_squares::LeastSquaresProblem;
use crate::calibration::least_squares::LmOptions;
use crate::calibration::least_squares::LmReport;
use crate::calibration::least_squares::minimize;

/// Restarts of a fit that stopped on a saturated coordinate the cost pulls inward, each from
/// inside the box; the Nelder–Mead driver's count.
const MAX_RESEATS: usize = 3;

/// Within this of an end of its box a coordinate's logistic slope is under 1e-3 of the box; the
/// same bound on its orthogonality measure tells a stop on the box from one against it.
const SATURATED: f64 = 1e-3;

/// Where a saturated coordinate restarts: the slope there is 0.005 of the box.
const RESEAT: f64 = 0.005;

/// `units`, each coordinate's place in its box, with every saturated one whose descent direction
/// points into the box moved `RESEAT` inside; the first such coordinate, `None` when none is.
pub(crate) fn reseat(units: &mut [f64], cosines: &[f64]) -> Option<usize> {
  let mut first = None;
  for (j, unit) in units.iter_mut().enumerate() {
    let (low, high) = (*unit < SATURATED, *unit > 1.0 - SATURATED);
    // The cost falls along −Jⱼᵀr, which is inward for a negative cosine at the lower end.
    let inward = if low { -cosines[j] } else { cosines[j] };
    if (low || high) && inward > SATURATED {
      *unit = if low { RESEAT } else { 1.0 - RESEAT };
      first.get_or_insert(j);
    }
  }
  first
}

/// `minimize`, restarted from `reseated`'s start up to `MAX_RESEATS` times on one iteration budget;
/// the last pass, its report, every pass's iterations and the coordinate `reseated` names there.
pub(crate) fn minimize_reseated<P: LeastSquaresProblem, S>(
  problem: P,
  lm: &LmOptions,
  mut reseated: impl FnMut(&mut P) -> Option<(S, usize)>,
  mut restart: impl FnMut(P, S) -> P,
) -> (P, LmReport, usize, Option<usize>) {
  let cap = lm.iteration_cap(problem.params().len());
  let (mut fitted, mut report) = minimize(problem, lm.clone());
  let (mut iterations, mut restarts) = (report.iterations, 0);
  loop {
    let bound = report.started.then(|| reseated(&mut fitted)).flatten();
    let Some((start, coordinate)) = bound else {
      return (fitted, report, iterations, None);
    };
    // Only the solver's own stop restarts: a pass a limit cut short has spent what a restart needs.
    if !report.solver_converged() || restarts == MAX_RESEATS {
      return (fitted, report, iterations, Some(coordinate));
    }
    let left = cap.saturating_sub(iterations);
    // basin stops a pass on its cap before its own convergence, so a converged pass leaves one.
    debug_assert!(
      left > 0,
      "a converged pass spent the whole iteration budget"
    );
    let rest = LmOptions {
      max_iterations: Some(left),
      ..lm.clone()
    };
    (fitted, report) = minimize(restart(fitted, start), rest);
    iterations += report.iterations;
    restarts += 1;
  }
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use ndarray::Array2;
  use ndarray::ArrayView1;

  use super::*;

  /// Rosenbrock's residuals, zero at `(1, 1)`: a pass restarted there stops on its own test.
  struct Rosenbrock {
    x: Array1<f64>,
  }

  impl LeastSquaresProblem for Rosenbrock {
    fn set_params(&mut self, x: ArrayView1<f64>) {
      self.x.assign(&x);
    }

    fn params(&self) -> Array1<f64> {
      self.x.clone()
    }

    fn residuals(&mut self) -> Option<Array1<f64>> {
      let (a, b) = (self.x[0], self.x[1]);
      Some(ndarray::array![10.0 * (b - a * a), 1.0 - a])
    }

    fn jacobian(&self) -> Option<Array2<f64>> {
      Some(ndarray::array![[-20.0 * self.x[0], 10.0], [-1.0, 0.0]])
    }
  }

  /// A reading that names the first coordinate at every point: a pass its cap cut short is asked
  /// and not restarted, and the solver's own stop is restarted until the re-seats are spent.
  #[test]
  fn every_stop_is_asked_its_bound_and_only_the_solvers_own_is_restarted() {
    for (cap, asks, restarts) in [(Some(1), 1, 0), (None, MAX_RESEATS + 1, MAX_RESEATS)] {
      let lm = LmOptions {
        max_iterations: cap,
        ..LmOptions::default()
      };
      let start = Rosenbrock {
        x: ndarray::array![-1.2, 1.0],
      };
      let (mut asked, mut restarted) = (0, 0);
      let (_, report, _, stop) = minimize_reseated(
        start,
        &lm,
        |_| {
          asked += 1;
          Some(((), 0))
        },
        |problem, ()| {
          restarted += 1;
          problem
        },
      );
      assert_eq!(
        report.solver_converged(),
        cap.is_none(),
        "{cap:?}: {report:?}"
      );
      assert_eq!(
        (asked, restarted, stop),
        (asks, restarts, Some(0)),
        "{cap:?}"
      );
    }
  }
}
