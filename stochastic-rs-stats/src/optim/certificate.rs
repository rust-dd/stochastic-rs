//! The first-order check a fit's verdict rests on: what a step along one parameter gains beside the
//! estimate, in the objective's own units, and the stop that reading gives.

use super::SolverStop;
use super::simplex::SimplexStop;
use crate::traits::RealExt;

/// The most a step along one parameter gains in log-likelihood beside a converged estimate: on
/// 117,768 fits the stationary ones read `2.3e-9` or less, and a stall anything up to 94.
const STATIONARY: f64 = 1e-7;

/// Roundings of the sum a gain must clear: on 366 fits of `1e4` to `3e6` points the walks beside
/// an optimum gain `0.30` of one or less, and beside the stalls they flag `1.2` or more.
const ROUNDINGS: f64 = 1.0;

/// The least count of roundings a sum is given: below 256 terms a walk needs this allowance to
/// cross a flat stretch, as one census stall of 100 points shows.
const SHORT: f64 = 16.0;

/// Quarterings of a first step that has no value, down to `4⁻⁸` of it.
const SHORTENINGS: usize = 8;

/// Steps of a walk beside an estimate, the last `4⁶³` times the first: past any box met.
const FURTHEST: usize = 64;

/// One coordinate the walks step along: its box and the size it varies on, the first step's unit.
pub(crate) struct Axis {
  pub(crate) low: f64,
  pub(crate) high: f64,
  pub(crate) scale: f64,
}

/// The check's first step along an axis of size `scale`: `ε^{1/3}` of it.
pub(crate) fn first_step(scale: f64) -> f64 {
  f64::EPSILON.cbrt() * scale
}

/// Whether `value` is within the check's first step of `zero`, which no step tells it from.
pub(crate) fn rests(value: f64, zero: f64, scale: f64) -> bool {
  value <= zero + first_step(scale)
}

/// What the walks of [`beside`] found.
pub(crate) struct Beside {
  /// The most one of them gains in the objective.
  pub(crate) gain: f64,
  /// The parameter that walk steps along.
  pub(crate) along: usize,
  /// The rounding of the summed objective at the estimate, `ε max(√N, 16) (1 + |f|)`.
  pub(crate) rounding: f64,
  /// The first step of a walk met a point without a value.
  pub(crate) walled: bool,
  /// The point of that gain, the estimate itself where nothing gains.
  pub(crate) best: Vec<f64>,
}

/// Why a fit stopped, `Converged` alone being `converged = true`.
pub(crate) enum Stop {
  Converged,
  Search(SolverStop),
  NotStationary,
  /// Every bound the point rests on, by name.
  Bound(Vec<usize>),
  Edge,
  Outside,
  Unidentified(usize),
  Capped,
}

impl Stop {
  pub(crate) fn converged(&self) -> bool {
    matches!(self, Self::Converged)
  }

  /// The stop at one bound.
  pub(crate) fn bound(held: usize) -> Self {
    Self::Bound(vec![held])
  }

  /// The stop of a search that started from a capped stage's point: no convergence either.
  pub(crate) fn after(self, capped: bool) -> Self {
    if capped && self.converged() {
      Self::Capped
    } else {
      self
    }
  }

  /// The stop in the words of quant's calibrators, `names` the fit's parameters.
  pub(crate) fn message(&self, names: &[&str]) -> String {
    let words = match self {
      Self::Converged => "converged",
      Self::Search(SolverStop::Converged) | Self::Outside => SolverStop::Other.words(),
      Self::Search(stop) => stop.words(),
      Self::NotStationary => "not stationary",
      Self::Bound(held) => {
        let each = held.iter().map(|name| names[*name]).collect::<Vec<_>>();
        return format!("stopped at the bound of {}", each.join(" and "));
      }
      Self::Unidentified(open) => return format!("{} is not identified", names[*open]),
      Self::Capped => SimplexStop::IterationCap.message(),
      Self::Edge => "stopped at the edge of the law's support",
    };
    words.into()
  }
}

impl Beside {
  /// The reading of a point no walk was taken beside.
  pub(crate) fn nothing(at: &[f64]) -> Self {
    Self {
      gain: 0.0,
      along: 0,
      rounding: 0.0,
      walled: false,
      best: at.to_vec(),
    }
  }

  /// What a gain must clear: the crate's bound, or the sum's own rounding where that is larger.
  pub(crate) fn bar(&self) -> f64 {
    STATIONARY.max(ROUNDINGS * self.rounding)
  }

  /// The stop the walks read, `held` saying that the parameter of the largest gain is on a bound.
  pub(crate) fn stop(&self, held: bool) -> Stop {
    match () {
      _ if self.gain <= self.bar() => Stop::Converged,
      _ if held => Stop::bound(self.along),
      _ if self.walled => Stop::Edge,
      _ => Stop::NotStationary,
    }
  }
}

/// The rounding of a sum of `additions` terms near `cost`: `ε max(√N, 16) (1 + |f|)`.
pub(crate) fn rounding(cost: f64, additions: usize) -> f64 {
  f64::EPSILON * (additions as f64).sqrt().max(SHORT) * (1.0 + cost.abs())
}

/// What one cost must be under another by to count as lower: the check's bar at that cost.
pub(crate) fn bar(cost: f64, additions: usize) -> f64 {
  STATIONARY.max(ROUNDINGS * rounding(cost, additions))
}

/// The largest gain a step along one axis realises beside `at`: `ε^{1/3}` of its scale either way,
/// four times further while `objective` (`None`: no value) does not rise, or its parabola's low.
pub(crate) fn beside(
  objective: impl Fn(&[f64]) -> Option<f64>,
  at: &[f64],
  axes: &[Axis],
  additions: usize,
) -> Beside {
  let Some(here) = objective(at) else {
    return Beside {
      gain: f64::INFINITY,
      along: 0,
      rounding: 0.0,
      walled: true,
      best: at.to_vec(),
    };
  };
  // `N` additions each round a partial sum near `|f|` by `ε/2`, and the roundings add as a walk.
  beside_within(
    objective,
    at,
    here,
    axes,
    rounding(here, additions),
    bar(here, additions),
    false,
  )
}

/// [`beside`] from `here`, the objective at `at`: a rise within `rounding` is none, a gain counts
/// above `bar`, and with `once` a walk ends on its first such gain, which a verdict needs.
fn beside_within(
  objective: impl Fn(&[f64]) -> Option<f64>,
  at: &[f64],
  here: f64,
  axes: &[Axis],
  rounding: f64,
  bar: f64,
  once: bool,
) -> Beside {
  let mut beside = Beside {
    gain: 0.0,
    along: 0,
    rounding,
    walled: false,
    best: at.to_vec(),
  };
  // A sum's rounding is no rise: below it the walk goes on, across a flat stretch.
  let rise = ROUNDINGS * beside.rounding;
  // Half the two first steps' difference along each axis they are whole on: the slope there.
  let mut slopes = vec![0.0; at.len()];
  for (i, axis) in axes.iter().enumerate() {
    let first = first_step(axis.scale);
    // What each first step costs where it is a whole step onto a point with a value.
    let mut whole = [None, None];
    for (side, whole) in [1.0, -1.0].into_iter().zip(&mut whole) {
      let mut step = side * first;
      let mut moved = at.to_vec();
      for nth in 0..FURTHEST {
        let to = (at[i] + step).clamp(axis.low, axis.high);
        if to == moved[i] || !to.is_finite() {
          break;
        }
        moved[i] = to;
        let mut cost = objective(&moved);
        beside.walled |= nth == 0 && cost.is_none();
        if nth == 0 && to == at[i] + step {
          *whole = cost;
        }
        // A first step past the edge of the objective's domain is shortened until it has a
        // value: a slope into the edge is a gain no whole step can read.
        for _ in 0..SHORTENINGS {
          if nth > 0 || cost.is_some() {
            break;
          }
          step *= 0.25;
          moved[i] = at[i] + step;
          cost = objective(&moved);
        }
        let Some(cost) = cost.filter(|cost| *cost <= here + rise) else {
          break;
        };
        if here - cost > beside.gain {
          (beside.gain, beside.along) = (here - cost, i);
          beside.best.clone_from(&moved);
        }
        if once && here - cost > bar {
          break;
        }
        step *= 4.0;
      }
    }
    // Both steps rise: a Newton step under half the first is past the walks, and the three
    // points' parabola predicts its gain `g²/2H`, which counts only as its minimum realises it.
    let [Some(up), Some(down)] = whole else {
      continue;
    };
    slopes[i] = 0.5 * (up - down);
    let curvature = up + down - 2.0 * here;
    if !(up > here + rise && down > here + rise) || (up - down).powi(2) <= 8.0 * curvature * bar {
      continue;
    }
    let mut moved = at.to_vec();
    moved[i] = at[i] - first * (up - down) / (2.0 * curvature);
    let realised = objective(&moved).map_or(0.0, |cost| here - cost);
    if realised > beside.gain {
      (beside.gain, beside.along) = (realised, i);
      beside.best = moved;
    }
  }
  // A valley no axis runs along: one walk down the slopes, the steepest axis by its first step.
  let steepest = f64::max_or_nan_fold(slopes.iter().map(|g| g.abs()));
  if steepest > 0.0 {
    let along = (0..at.len())
      .find(|i| slopes[*i].abs() == steepest)
      .unwrap_or(0);
    let down = |i: usize| first_step(-slopes[i] / steepest) * axes[i].scale;
    let mut reach = 1.0;
    for _ in 0..FURTHEST {
      let step = |i: usize| (at[i] + reach * down(i)).clamp(axes[i].low, axes[i].high);
      let moved = (0..at.len()).map(step).collect::<Vec<_>>();
      let Some(cost) = objective(&moved).filter(|cost| *cost <= here + rise) else {
        break;
      };
      if here - cost > beside.gain {
        (beside.gain, beside.along) = (here - cost, along);
        beside.best = moved;
      }
      if once && here - cost > bar {
        break;
      }
      reach *= 4.0;
    }
  }
  beside
}

/// The check of a sum of squares in its `(name, low, high)` boxes: a gain counts above `share` of
/// the cost and `floor`, a fit's cost at its quotes' accuracy, and a rise within `floor` is none.
pub fn squares_stop(
  cost: impl Fn(&[f64]) -> Option<f64>,
  at: &[f64],
  boxed: &[(&str, f64, f64)],
  floor: f64,
  share: f64,
  search: SolverStop,
) -> (bool, String) {
  assert!(
    boxed.len() == at.len(),
    "boxed must satisfy `boxed.len() == at.len()`, got boxed.len() = {} for at.len() = {}",
    boxed.len(),
    at.len()
  );
  let Some(here) = cost(at) else {
    return (false, SolverStop::Failed.words().into());
  };
  // A sum of squares gains at most its cost: within the floor no step can clear the bar.
  if here <= floor {
    return (true, Stop::Converged.message(&[]));
  }
  let axis = |&(_, low, high): &(&str, f64, f64)| Axis {
    low,
    high,
    scale: high - low,
  };
  let axes = boxed.iter().map(axis).collect::<Vec<_>>();
  let bar = (share * here).max_or_nan(floor);
  let read = beside_within(cost, at, here, &axes, floor, bar, true);
  let (_, low, high) = boxed[read.along];
  let (value, scale) = (at[read.along], high - low);
  let stop = match () {
    _ if read.gain <= bar => Stop::Converged,
    _ if rests(value, low, scale) || rests(-value, -high, scale) => Stop::bound(read.along),
    _ if search != SolverStop::Converged => Stop::Search(search),
    _ => Stop::NotStationary,
  };
  let names = boxed.iter().map(|(name, ..)| *name).collect::<Vec<_>>();
  (stop.converged(), stop.message(&names))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The first step on an axis of scale 1.
  const ROOT: f64 = 6.055454452393343e-6;

  fn axis(low: f64, high: f64) -> [Axis; 1] {
    [Axis {
      low,
      high,
      scale: 1.0,
    }]
  }

  /// A Newton step of a quarter of the first step: both first steps rise, so no walk gains, and
  /// the three points give `g²/2H = ½·H·(h/4)²` to the rounding of their differences.
  #[test]
  fn a_newton_step_shorter_than_half_the_first_step_is_read() {
    let (curvature, level, terms) = (2e9, 1e4, 1_000_000);
    let optimum = 0.3 - 0.25 * ROOT;
    let objective = |z: &[f64]| Some(level + 0.5 * curvature * (z[0] - optimum).powi(2));
    let read = beside(objective, &[0.3], &axis(-1.0, 1.0), terms);
    let decrement = 0.5 * curvature * (0.25 * ROOT).powi(2);
    assert!(decrement > 1e-3 && read.rounding < 1e-8);
    assert!(
      (read.gain - decrement).abs() <= 0.5 * read.rounding,
      "{} against {decrement}",
      read.gain
    );
    assert!(matches!(read.stop(false), Stop::NotStationary));
  }

  /// Two slopes at a true minimum predict a gain and realise none.
  #[test]
  fn a_kink_at_a_minimum_reads_no_gain() {
    let objective = |z: &[f64]| {
      let d = z[0] - 0.3;
      Some(1e4 + if d > 0.0 { 5e3 * d } else { -1e3 * d })
    };
    let read = beside(objective, &[0.3], &axis(-1.0, 1.0), 1000);
    assert_eq!(read.gain, 0.0);
    assert!(matches!(read.stop(false), Stop::Converged));
  }

  /// A first step onto a point without a value is no rise to fit a parabola through.
  #[test]
  fn a_wall_beside_the_estimate_is_not_read_as_curvature() {
    let objective =
      |z: &[f64]| (z[0] <= 0.3 + 0.5 * ROOT).then(|| 1e4 + 2e9 * (z[0] - 0.3).powi(2));
    let read = beside(objective, &[0.3], &axis(-1.0, 1.0), 1000);
    assert!(read.walled && read.gain == 0.0, "{}", read.gain);
  }

  /// The objective falls into the edge of its domain an eighth of a first step away: the
  /// shortened step reads the fall, and the stop is the edge's.
  #[test]
  fn a_fall_into_the_edge_of_the_domain_is_read() {
    let objective = |z: &[f64]| (z[0] <= 0.3 + 0.125 * ROOT).then(|| 1e4 - 1e3 * (z[0] - 0.3));
    let read = beside(objective, &[0.3], &axis(-1.0, 1.0), 1000);
    assert!(read.walled && read.gain > read.bar(), "{}", read.gain);
    assert!(matches!(read.stop(false), Stop::Edge));
  }

  /// A valley along `x = y` falling by `2e-3` a unit: a step along either axis climbs its wall,
  /// and the walk down the two slopes gains what neither can.
  #[test]
  fn a_valley_no_axis_runs_along_is_walked_down_its_slopes() {
    let objective = |z: &[f64]| Some(1e6 * (z[0] - z[1]).powi(2) - 1e-3 * (z[0] + z[1]));
    let axes = [axis(-1.0, 1.0), axis(-1.0, 1.0)].map(|[axis]| axis);
    let read = beside(objective, &[0.0, 0.0], &axes, 1000);
    assert!(read.gain > read.bar(), "{}", read.gain);
    assert_eq!(read.best[0], read.best[1]);
    assert!(matches!(read.stop(false), Stop::NotStationary));
  }

  #[test]
  fn each_stop_of_a_search_has_its_words() {
    let names = ["mu", "sigma"];
    assert_eq!(Stop::Converged.message(&names), "converged");
    assert_eq!(Stop::NotStationary.message(&names), "not stationary");
    assert_eq!(
      Stop::bound(1).message(&names),
      "stopped at the bound of sigma"
    );
    assert_eq!(
      Stop::Bound(vec![0, 1]).message(&names),
      "stopped at the bound of mu and sigma"
    );
    assert_eq!(
      Stop::Unidentified(1).message(&names),
      "sigma is not identified"
    );
    let capped = Stop::Capped;
    assert_eq!(capped.message(&names), "iteration cap reached");
    assert!(!capped.converged() && Stop::Converged.converged());
  }

  /// `size·(1 + (a − 1)² + (b − target)²)` over `a ∈ [0, 4]`, `b ∈ [−2, 2]` at `at`; its floor is
  /// three residuals off by `1e-8` of their unit, `√size`, in the cost's own units.
  fn squares(size: f64, target: f64, at: [f64; 2], search: SolverStop) -> (bool, String) {
    let cost = |z: &[f64]| Some(size * (1.0 + (z[0] - 1.0).powi(2) + (z[1] - target).powi(2)));
    let boxed = [("a", 0.0, 4.0), ("b", -2.0, 2.0)];
    squares_stop(cost, &at, &boxed, 3.0 * 1e-16 * size, 9e-6, search)
  }

  #[test]
  fn a_sum_of_squares_at_its_minimum_in_the_box_passes_whatever_stopped_the_search() {
    for search in [SolverStop::Converged, SolverStop::EvaluationBudget] {
      let read = squares(1.0, 0.5, [1.0, 0.5], search);
      assert_eq!(read, (true, "converged".to_owned()));
    }
  }

  #[test]
  fn a_free_parameter_off_its_minimum_reads_the_search_s_stop_or_not_stationary() {
    let stops = [
      (SolverStop::Converged, "not stationary"),
      (SolverStop::EvaluationBudget, "evaluation budget exhausted"),
      (SolverStop::NoProgress, "no numerical progress"),
    ];
    for (search, words) in stops {
      let read = squares(1.0, 0.5, [1.1, 0.5], search);
      assert_eq!(read, (false, words.to_owned()));
    }
  }

  /// `b`'s minimum is at 3, outside its box: on the bound no feasible step gains.
  #[test]
  fn a_parameter_resting_on_the_bound_its_minimum_lies_beyond_passes() {
    let read = squares(1.0, 3.0, [1.0, 2.0], SolverStop::Converged);
    assert_eq!(read, (true, "converged".to_owned()));
  }

  #[test]
  fn a_parameter_on_a_bound_the_cost_falls_away_from_is_named_ahead_of_the_search_s_stop() {
    let read = squares(1.0, 0.5, [1.0, 2.0], SolverStop::EvaluationBudget);
    assert_eq!(read, (false, "stopped at the bound of b".to_owned()));
  }

  #[test]
  fn a_point_without_a_cost_is_a_failed_solve() {
    let boxed = [("a", 0.0, 1.0)];
    let read = squares_stop(|_| None, &[0.5], &boxed, 1e-16, 9e-6, SolverStop::Converged);
    assert_eq!(read, (false, "solver failed".to_owned()));
  }

  /// The largest gain is the whole `0.01·size` of the first and at most `1e-6·size` of the second,
  /// against `9e-6·size` over a floor of `3e-16·size`: a log-likelihood's `1e-7` misreads both.
  #[test]
  fn a_gain_is_measured_against_its_share_of_the_cost() {
    let small = squares(1e-12, 0.5, [1.1, 0.5], SolverStop::Converged);
    assert_eq!(small, (false, "not stationary".to_owned()));
    let large = squares(1e6, 0.5, [1.001, 0.5], SolverStop::Converged);
    assert_eq!(large, (true, "converged".to_owned()));
  }

  /// At `a` off by 0.1 a step to its minimum gains the whole cost, `0.01`: over a floor under that
  /// it reads `not stationary`, and over one above it `converged`, from the one cost at the point.
  #[test]
  fn a_cost_within_its_floor_is_converged_without_a_walk() {
    let calls = std::cell::Cell::new(0);
    let cost = |z: &[f64]| {
      calls.set(calls.get() + 1);
      Some((z[0] - 1.0).powi(2))
    };
    let boxed = [("a", 0.0, 4.0)];
    let read = |floor| squares_stop(cost, &[1.1], &boxed, floor, 9e-6, SolverStop::Converged);
    assert_eq!(read(1e-16), (false, "not stationary".to_owned()));
    calls.set(0);
    assert_eq!(read(0.02), (true, "converged".to_owned()));
    assert_eq!(calls.get(), 1);
  }

  /// A floor in the cost's own units scales with it: in units `4^±40` apart each point keeps its
  /// verdict, and `a` off by `0.1`, a gain of `1 %` of the cost, is not stationary in all three.
  #[test]
  fn a_verdict_does_not_move_with_the_cost_s_unit() {
    for at in [[1.0, 0.5], [1.001, 0.5], [1.1, 0.5], [2.0, 0.5]] {
      let unit = squares(1.0, 0.5, at, SolverStop::Converged);
      for size in [4f64.powi(-40), 4f64.powi(40)] {
        assert_eq!(
          squares(size, 0.5, at, SolverStop::Converged),
          unit,
          "{at:?} at {size:e}"
        );
      }
    }
  }

  /// Within a first step of a bound the two steps are unequal, and the three points no parabola's.
  #[test]
  fn a_step_cut_at_a_bound_is_not_read_as_curvature() {
    let optimum = 0.3 - 0.25 * ROOT;
    let objective = |z: &[f64]| Some(1e4 + 1e9 * (z[0] - optimum).powi(2));
    let read = beside(objective, &[0.3], &axis(-1.0, 0.3 + 0.5 * ROOT), 1000);
    assert_eq!(read.gain, 0.0);
  }
}
