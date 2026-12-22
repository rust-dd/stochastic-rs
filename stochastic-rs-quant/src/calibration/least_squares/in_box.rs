//! The bounds side of `solve_in_box`: the set a fit holds on its bounds through each solve,
//! after Bertsekas's projected Newton method, a restart standing for its step.
//!
//! Reference: Bertsekas (1982), SIAM J. Control Optim., eqs. (32), (81)–(84), DOI 10.1137/0320018

use std::cell::Cell;
use std::cell::RefCell;

use basin::Jacobian;
use basin::Residual;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use super::LeastSquaresProblem;
use super::Objective;
use super::RestartPolicy;
use super::Run;
use super::SolverStop;

/// How far each coordinate of the optimiser's point can fall and rise before its value meets a
/// bound its map folds or clamps at, and `strip`, its stencil step: the paper's `ε`.
pub(crate) struct Room {
  pub(crate) down: Array1<f64>,
  pub(crate) up: Array1<f64>,
  pub(crate) strip: Array1<f64>,
}

pub(super) type Rooms = Box<dyn Fn(ArrayView1<f64>) -> Room>;

/// The coordinates of (81)'s set whose diagonal step, `M = 1/‖Jⱼ‖²`, is cut at the bound: the
/// step onto it. Such a step is its own term of `wₖ`, so `εₖ` holds whatever the other terms.
pub(super) fn cut(
  jacobian: &Array2<f64>,
  residuals: &Array1<f64>,
  room: &Room,
) -> Vec<Option<f64>> {
  let columns = jacobian.columns().into_iter().enumerate();
  let onto = columns.map(|(j, column)| {
    let (slope, square) = (column.dot(residuals), column.dot(&column));
    let onto = if slope > 0.0 {
      -room.down[j]
    } else {
      room.up[j]
    };
    let reaches = slope.abs() >= onto.abs() * square && onto.abs() <= room.strip[j];
    (slope != 0.0 && reaches).then_some(onto)
  });
  onto.collect()
}

#[cfg(test)]
thread_local! {
  /// Each point a solve stepped from, with the set held there: what a test reads of a fit.
  pub(crate) static HELD: RefCell<Vec<(Array1<f64>, Vec<bool>)>> =
    const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
  Solve,
  Check,
  Verdict,
}

/// The bounds' side of a fit: the set held on its bounds through one solve, and what ends it.
pub(super) struct Bounds {
  pub(super) rooms: Rooms,
  /// The coordinates on a bound, their columns zero: the scaling matrix diagonal in the set.
  active: RefCell<Vec<bool>>,
  /// The set and the cost at the iterate whose set is not `active`, which stopped the solve.
  change: RefCell<Option<(Vec<Option<f64>>, f64)>>,
  /// After a release and re-entry, finish the free solve before testing the sign again.
  released: Option<RefCell<Vec<bool>>>,
  phase: Cell<Phase>,
  /// The iterate whose step onto the bounds raised the cost: nothing enters the set there.
  refused: RefCell<Option<Array1<f64>>>,
}

impl Bounds {
  pub(super) fn new(rooms: Rooms, dimension: usize, policy: RestartPolicy) -> Self {
    Self {
      rooms,
      active: RefCell::new(vec![false; dimension]),
      change: RefCell::new(None),
      released: matches!(policy, RestartPolicy::SettleReentries)
        .then(|| RefCell::new(vec![false; dimension])),
      phase: Cell::new(Phase::Solve),
      refused: RefCell::new(None),
    }
  }

  /// Zeroes the active columns; `Err`, with the change kept, where the set at `x` is another.
  pub(super) fn hold(
    &self,
    x: &Array1<f64>,
    jacobian: &mut Array2<f64>,
    residuals: &Array1<f64>,
  ) -> Result<(), ()> {
    let active = self.active.borrow();
    let mut set = cut(jacobian, residuals, &(self.rooms)(x.view()));
    if self.phase.get() != Phase::Verdict {
      // A weak column can alternate signs as the others improve. After re-entry, let them
      // settle before releasing it again. The end of every solve checks all signs afresh.
      if let Some(released) = &self.released
        && self.phase.get() == Phase::Solve
      {
        let released = released.borrow();
        for (j, step) in set.iter_mut().enumerate() {
          if active[j] && released[j] {
            *step = Some(0.0);
          }
        }
      }
      if self.refused.borrow().as_ref() == Some(x) {
        let entering = set
          .iter_mut()
          .zip(active.iter())
          .filter(|(_, active)| !**active);
        entering.for_each(|(step, _)| *step = None);
      }
      if set
        .iter()
        .zip(active.iter())
        .any(|(step, active)| step.is_some() != *active)
      {
        *self.change.borrow_mut() = Some((set, residuals.dot(residuals)));
        return Err(());
      }
      #[cfg(test)]
      HELD.with_borrow_mut(|held| held.push((x.clone(), active.to_vec())));
    }
    // A cap can stop a solve before the check. Never hide an inward column from the verdict.
    for (j, mut column) in jacobian.columns_mut().into_iter().enumerate() {
      if active[j] && set[j].is_some() {
        column.fill(0.0);
      }
    }
    Ok(())
  }

  /// A sum can miss the bound by a rounding; the rest of the way is the nearer room, twice.
  fn land(&self, x: &mut Array1<f64>, j: usize) {
    for _ in 0..2 {
      let room = (self.rooms)(x.view());
      x[j] += if room.down[j] <= room.up[j] {
        -room.down[j]
      } else {
        room.up[j]
      };
    }
  }

  /// The fit's point folded, where a bound's own `f64` is a raw value, with each held coordinate
  /// landed on it: far from its box a raw value reaches a bound only to its own spacing.
  pub(super) fn settled<P: LeastSquaresProblem>(
    &self,
    objective: &Objective<P>,
    best: Array1<f64>,
  ) -> Array1<f64> {
    self.phase.set(Phase::Verdict);
    let mut settled = objective.at(&best).params();
    let active = self.active.borrow();
    let held = (0..settled.len()).filter(|j| active[*j]);
    held.for_each(|j| self.land(&mut settled, j));
    settled
  }

  /// `best` with each entering coordinate of `set` on its bound, the projection of (82), where
  /// that does not raise `cost`; `best` otherwise, with nothing entering. The rest is released.
  fn seat<P: LeastSquaresProblem>(
    &self,
    objective: &Objective<P>,
    best: Array1<f64>,
    set: &[Option<f64>],
    cost: f64,
  ) -> Array1<f64> {
    let mut active = self.active.borrow_mut();
    let folded = objective.at(&best).params();
    let mut seated = best.clone();
    let entering = |j: usize| !active[j] && set[j].is_some();
    for j in (0..set.len()).filter(|j| entering(*j)) {
      seated[j] += set[j].unwrap_or(0.0);
      self.land(&mut seated, j);
    }
    let on = |x: &Array1<f64>| Residual::residual(&objective, x).map(|r| r.dot(&r));
    // An ulp of every folded value moves the cost by `2‖r‖·ε‖Dθ‖`: a seat worse by no more than
    // twice that is taken, as (82)'s projection onto the bound.
    let slopes = objective.slopes.borrow();
    let columns = slopes
      .iter()
      .flat_map(|slopes| slopes.columns().into_iter().zip(&folded));
    let reach = columns.map(|(column, value)| column.dot(&column) * value * value);
    let allowance = 4.0 * cost.sqrt() * f64::EPSILON * reach.sum::<f64>().sqrt();
    drop(slopes);
    let kept = seated == best || on(&seated).is_ok_and(|on| on <= cost + allowance);
    let mut released = self.released.as_ref().map(RefCell::borrow_mut);
    for (j, active) in active.iter_mut().enumerate() {
      if let Some(released) = &mut released {
        released[j] |= *active && set[j].is_none();
      }
      *active = set[j].is_some() && (kept || *active);
    }
    *self.refused.borrow_mut() = (!kept).then(|| best.clone());
    if kept && seated != best {
      objective.model.borrow_mut().accept();
    }
    if kept { seated } else { best }
  }
}

/// `solve` from `start`, and again from each iterate whose set is not the one held, its entering
/// coordinates seated; a restart spends an evaluation, so the budget bounds their number.
pub(super) fn restarted<P: LeastSquaresProblem>(
  objective: &Objective<P>,
  start: Array1<f64>,
  (budget, cap): (usize, usize),
  mut solve: impl FnMut(Array1<f64>, usize, usize, bool) -> Run,
) -> Run {
  let mut total = solve(start, budget, cap, true);
  let Some(bounds) = &objective.bounds else {
    return total;
  };
  if !total.started && bounds.change.borrow().is_some() {
    // A start whose own set stopped the solve was evaluated last, so the trail opens with it.
    objective.model.borrow_mut().accept();
  }
  loop {
    let own = matches!(total.reason, SolverStop::Converged | SolverStop::NoProgress);
    let spent = || objective.evaluations.get();
    if own && bounds.change.borrow().is_none() && spent() < budget {
      // The solver stops on a step, before the Jacobian that tells the set where it stopped.
      bounds.phase.set(Phase::Check);
      let _ = Residual::residual(&objective, &total.best)
        .and_then(|_| Jacobian::jacobian(&objective, &total.best));
      bounds.phase.set(Phase::Solve);
    }
    let Some((set, cost)) = bounds.change.borrow_mut().take() else {
      return total;
    };
    let out = |best: Array1<f64>| Run {
      best,
      reason: match spent() >= budget {
        true => SolverStop::EvaluationBudget,
        false => SolverStop::IterationCap,
      },
      iterations: total.iterations,
      started: true,
    };
    if spent() >= budget || total.iterations >= cap {
      return out(total.best);
    }
    let from = bounds.seat(objective, total.best.clone(), &set, cost);
    if spent() >= budget {
      return out(from);
    }
    let next = solve(from, budget - spent(), cap - total.iterations, false);
    total = Run {
      iterations: total.iterations + next.iterations,
      started: true,
      ..next
    };
  }
}

#[cfg(test)]
pub(super) mod tests;
