//! The estimators' one search: the simplex from the best start, the first-order check with a
//! finisher where it finds a gain, and the fit at each limit of the family that words the answer.

use std::convert::Infallible;

use basin::CostFunction;
use basin::Gradient;

use super::best_start;
use super::certificate::Axis;
use super::certificate::Stop;
use super::certificate::bar;
use super::certificate::beside;
use super::costed_start;
use super::polish;
use super::simplex::SimplexStop;
use super::simplex::Spread;
use super::simplex::run_nelder_mead_within;
use crate::traits::RealExt;

mod chart;
mod limits;

pub(crate) use chart::Coordinate;
pub(crate) use chart::Far;
pub(crate) use chart::LOGIT;
pub(crate) use chart::Parameter;
pub(crate) use chart::Weight;
pub(crate) use limits::AT_LIMIT;
use limits::fitting;
use limits::named;

/// What an objective answers where it has no value, above every sum it returns.
pub(crate) const NO_VALUE: f64 = 1e300;

/// Simplex iterations at most.
const CAP: u64 = 5_000;

/// The simplex's first step along a coordinate, in its scale.
const STEP: f64 = 0.1;

/// The spread of the vertex costs a simplex stops at where no finisher follows. Measured: the
/// point is up to `7e-11` above the minimum, `1.2e-5` model-based standard errors.
const SPREAD: f64 = 1e-11;

/// The spread where a finisher follows, or a search where the point is kept: either takes it the
/// rest of the way.
const FINISHED_SPREAD: f64 = 1e-9;

/// Searches from the point of a gain the check found, `fit_mle`'s count.
const RESEATS: usize = 3;

/// Searches from a fit on a limit's path that is lower than the answer; each lowers the cost.
const RESTARTS: usize = 3;

/// Where a search ended and what the first-order check says of the point.
pub(crate) struct Found {
  pub(crate) at: Vec<f64>,
  pub(crate) stop: Stop,
  pub(crate) iterations: usize,
  /// The start the search began from.
  pub(crate) from: Vec<f64>,
}

struct Cost<'a>(&'a dyn Fn(&[f64]) -> f64);

impl CostFunction for Cost<'_> {
  type Param = Vec<f64>;
  type Output = f64;
  type Error = Infallible;

  fn cost(&self, p: &Vec<f64>) -> Result<f64, Infallible> {
    Ok((self.0)(p))
  }
}

impl Gradient for Cost<'_> {
  type Gradient = Vec<f64>;

  fn gradient(&self, p: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
    let slope = |i: usize| {
      let step = 1e-6 * (1.0 + p[i].abs());
      let (mut plus, mut minus) = (p.clone(), p.clone());
      plus[i] += step;
      minus[i] -= step;
      ((self.0)(&plus) - (self.0)(&minus)) / (2.0 * step)
    };
    Ok((0..p.len()).map(slope).collect())
  }
}

/// The L-BFGS polish of `objective` from `theta` by central differences: the finisher of a fit
/// that has no gradient of its own.
pub(crate) fn by_differences(
  objective: &dyn Fn(&[f64]) -> f64,
  theta: Vec<f64>,
) -> (Vec<f64>, usize) {
  polish(Cost(objective), theta)
}

/// A finisher: a point no higher than the one it is given, and the iterations it took.
pub(crate) trait Finish: Fn(&dyn Fn(&[f64]) -> f64, Vec<f64>) -> (Vec<f64>, usize) {}

impl<F: Fn(&dyn Fn(&[f64]) -> f64, Vec<f64>) -> (Vec<f64>, usize)> Finish for F {}

/// `objective` inside the coordinates' bounds, [`NO_VALUE`] outside.
fn boxed<'a>(
  objective: &'a dyn Fn(&[f64]) -> f64,
  coordinates: &'a [Coordinate],
) -> impl Fn(&[f64]) -> f64 + 'a {
  let inside =
    move |p: &[f64]| (p.iter().zip(coordinates)).all(|(v, c)| (c.low..=c.high).contains(v));
  move |p: &[f64]| if inside(p) { objective(p) } else { NO_VALUE }
}

/// `finish` from `from` with each coordinate that starts on an end of its box held there, as a
/// limit's pin holds one: a difference about an end has one side off the box.
pub(super) fn within(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  from: Vec<f64>,
  coordinates: &[Coordinate],
) -> (Vec<f64>, usize) {
  let ends = coordinates.iter().zip(&from);
  let ends = ends
    .map(|(c, v)| *v == c.low || *v == c.high)
    .collect::<Vec<_>>();
  if !ends.contains(&true) {
    return finish(boxed, from);
  }
  let pin = |p: &[f64]| {
    let pinned = (0..p.len()).map(|i| if ends[i] { from[i] } else { p[i] });
    pinned.collect::<Vec<_>>()
  };
  let (fit, steps) = finish(&|p: &[f64]| boxed(&pin(p)), from.clone());
  (pin(&fit), steps)
}

/// A simplex about `from`, each coordinate `step` of its scale away.
fn simplex(from: &[f64], coordinates: &[Coordinate], step: f64) -> Vec<Vec<f64>> {
  let mut simplex = vec![from.to_vec(); from.len() + 1];
  for (i, coordinate) in coordinates.iter().enumerate() {
    simplex[i + 1][i] += step * coordinate.scale;
  }
  simplex
}

/// The simplex from `start` to `spread` or `cap` iterations, and the finisher where it capped or
/// `finished`: the point, the iterations, and whether the simplex ran into its cap.
fn descent(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  start: &[f64],
  coordinates: &[Coordinate],
  ((spread, finished), cap): ((Spread, bool), u64),
) -> (Vec<f64>, usize, bool) {
  let first = simplex(start, coordinates, STEP);
  let run = run_nelder_mead_within(Cost(boxed), first, cap, spread, false);
  let capped = run.stop == SimplexStop::IterationCap;
  let (at, polished) = if capped || finished {
    within(boxed, finish, run.best, coordinates)
  } else {
    (run.best, 0)
  };
  (at, run.iterations as usize + polished, capped)
}

/// The simplex alone from `start`, its first steps `step` of each scale, to [`SPREAD`] or `cap`
/// iterations: its point, its iterations and whether it capped. For an objective with no slope.
pub(crate) fn simplex_from(
  objective: &dyn Fn(&[f64]) -> f64,
  start: &[f64],
  coordinates: &[Coordinate],
  step: f64,
  cap: u64,
) -> (Vec<f64>, usize, bool) {
  let boxed = boxed(objective, coordinates);
  let first = simplex(start, coordinates, step);
  let run = run_nelder_mead_within(Cost(&boxed), first, cap, Spread::Absolute(SPREAD), false);
  let capped = run.stop == SimplexStop::IterationCap;
  (run.best, run.iterations as usize, capped)
}

/// A stage whose point another stage starts from: the simplex alone, and no verdict but whether
/// it capped.
pub(crate) fn descend(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  starts: &[Vec<f64>],
  coordinates: &[Coordinate],
) -> (Vec<f64>, usize, bool) {
  stage(objective, finish, starts, coordinates, SPREAD)
}

/// [`descend`] stopped at the spread a finisher follows, with none: a point to compare, which a
/// search takes the rest of the way where it is kept.
pub(crate) fn approach(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  starts: &[Vec<f64>],
  coordinates: &[Coordinate],
) -> (Vec<f64>, usize, bool) {
  stage(objective, finish, starts, coordinates, FINISHED_SPREAD)
}

/// The simplex alone from the best of `starts` to `spread`, the finisher only where it capped.
fn stage(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  starts: &[Vec<f64>],
  coordinates: &[Coordinate],
  spread: f64,
) -> (Vec<f64>, usize, bool) {
  let boxed = boxed(&objective, coordinates);
  let stop = (Spread::Absolute(spread), false);
  let start = best_start(starts, &boxed).expect("a non-empty starting grid");
  descent(&boxed, &finish, start, coordinates, (stop, CAP))
}

/// The minimum of `objective`, a sum of `terms` and [`NO_VALUE`] where it has none: the best
/// start's descent, replaced by another group's or by `cover`'s only where lower by the bar.
pub(crate) fn minimise(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  groups: &[&[Vec<f64>]],
  cover: &[Vec<f64>],
  coordinates: &[Coordinate],
  weights: &[Weight],
  terms: usize,
) -> Found {
  tied(coordinates, weights.len());
  let boxed = boxed(&objective, coordinates);
  let own = chart::own(coordinates);
  let declared = weights.iter().map(|weight| &weight.parameter);
  let parameters = own.iter().chain(declared).collect::<Vec<_>>();
  let chart = Chart {
    coordinates,
    parameters: &parameters,
    weights,
    terms,
    cap: CAP,
  };
  let picks = groups.iter().map(|group| costed_start(*group, &boxed));
  let picks = picks
    .collect::<Option<Vec<_>>>()
    .expect("a start in every group");
  let first = (0..picks.len())
    .min_by(|a, b| picks[*a].0.nan_last(&picks[*b].0))
    .expect("a group of starts");
  let mut kept = restarting(&boxed, &finish, picks[first].1, &chart);
  let mut iterations = kept.iterations;
  for group in (0..groups.len()).filter(|group| *group != first) {
    let next = restarting(&boxed, &finish, picks[group].1, &chart);
    iterations += next.iterations;
    let cost = boxed(&kept.at);
    if boxed(&next.at) < cost - bar(cost, terms) {
      kept = next;
    }
  }
  let kept = Found { iterations, ..kept };
  covering(&boxed, &finish, kept, cover, &chart)
}

/// `kept`, or the search from the lowest end of the starts of `cover` it did not begin from, where
/// that is lower: for a family that reads its other starts once a fit has not converged.
pub(crate) fn covered(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  kept: Found,
  cover: &[Vec<f64>],
  coordinates: &[Coordinate],
  terms: usize,
) -> Found {
  let others = cover.iter().filter(|start| **start != kept.from);
  let others = others.cloned().collect::<Vec<_>>();
  let boxed = boxed(&objective, coordinates);
  let own = chart::own(coordinates);
  let chart = Chart {
    coordinates,
    parameters: &own.iter().collect::<Vec<_>>(),
    weights: &[],
    terms,
    cap: CAP,
  };
  covering(&boxed, &finish, kept, &others, &chart)
}

/// The simplex alone from each start of `cover`, and the whole search from the lowest end where
/// that end, and then its search, is below `kept` by the bar: the lower of the two answers.
fn covering(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  mut kept: Found,
  cover: &[Vec<f64>],
  chart: &Chart,
) -> Found {
  let (lowest, steps) = lowest_end(boxed, finish, cover, chart.coordinates);
  let mut iterations = kept.iterations + steps;
  if let Some((low, end)) = lowest {
    let cost = boxed(&kept.at);
    let below = |other: f64| other < cost - bar(cost, chart.terms);
    if below(low) {
      let next = restarting(boxed, finish, &end, chart);
      iterations += next.iterations;
      if below(boxed(&next.at)) {
        kept = next;
      }
    }
  }
  Found { iterations, ..kept }
}

/// [`minimise`] from one start alone, its simplex held to `cap` iterations: for a fit that reads
/// each of its starts.
pub(crate) fn minimise_from(
  objective: impl Fn(&[f64]) -> f64,
  finish: impl Finish,
  start: &[f64],
  cap: u64,
  coordinates: &[Coordinate],
  terms: usize,
) -> Found {
  tied(coordinates, 0);
  let boxed = boxed(&objective, coordinates);
  let own = chart::own(coordinates);
  let chart = Chart {
    coordinates,
    parameters: &own.iter().collect::<Vec<_>>(),
    weights: &[],
    terms,
    cap,
  };
  restarting(&boxed, &finish, start, &chart)
}

/// Panics where a split's end is the zero of a weight the family does not declare: no parameter
/// would read that limit.
fn tied(coordinates: &[Coordinate], weights: usize) {
  let mut limits = coordinates.iter().flat_map(|c| &c.limits);
  assert!(
    limits.all(|limit| limit.declared(weights)),
    "a split's weights are declared"
  );
}

/// The lowest end the simplex alone reaches from the starts of `cover`, its cost first, and the
/// iterations of them all: a start beside the groups earns a search only by ending below them.
fn lowest_end(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  cover: &[Vec<f64>],
  coordinates: &[Coordinate],
) -> (Option<(f64, Vec<f64>)>, usize) {
  let mut iterations = 0;
  let ends = cover.iter().map(|start| {
    let stop = (simplex_stop(coordinates), CAP);
    let (at, steps, _) = descent(boxed, finish, start, coordinates, stop);
    iterations += steps;
    (boxed(&at), at)
  });
  let lowest = ends.min_by(|a, b| a.0.nan_last(&b.0));
  (lowest, iterations)
}

/// Where a search's simplex stops and whether a finisher follows: short on a valley, with the
/// finisher; elsewhere at the tighter spread, where the check reads the simplex's own point.
fn simplex_stop(coordinates: &[Coordinate]) -> (Spread, bool) {
  if coordinates.iter().any(|c| c.valley) {
    (Spread::Absolute(FINISHED_SPREAD), true)
  } else {
    (Spread::Absolute(SPREAD), false)
  }
}

/// What a search reads of its family: the coordinates, the parameters of their limits, the
/// weights it declares among them, the objective's count of terms, and its simplex's cap.
struct Chart<'a> {
  coordinates: &'a [Coordinate],
  parameters: &'a [&'a Parameter<'a>],
  weights: &'a [Weight<'a>],
  terms: usize,
  cap: u64,
}

/// One descent from `start`, begun again from a lower point that a limit's path or parameter
/// shows, or the far end of a kind's total.
fn restarting(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  start: &[f64],
  chart: &Chart,
) -> Found {
  let (mut from, mut iterations) = (start.to_vec(), 0);
  for restart in 0..=RESTARTS {
    let (found, lower) = search(boxed, finish, &from, chart);
    iterations += found.iterations;
    match lower {
      Some(point) if restart < RESTARTS => from = point,
      // Out of restarts with a lower point still in sight: that point, and no convergence.
      Some(at) => {
        return Found {
          at,
          stop: Stop::NotStationary,
          iterations,
          from: start.to_vec(),
        };
      }
      None => {
        return Found {
          iterations,
          from: start.to_vec(),
          ..found
        };
      }
    }
  }
  unreachable!("the last restart returns")
}

/// One search from `start`: its answer, and the lowest point below it that a limit's path, a step
/// along a limit's parameter or the far end of a kind's total shows.
fn search(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  start: &[f64],
  chart: &Chart,
) -> (Found, Option<Vec<f64>>) {
  let (coordinates, terms) = (chart.coordinates, chart.terms);
  let valued = |p: &[f64]| Some(boxed(p)).filter(|cost| *cost < NO_VALUE);
  let stop = (simplex_stop(coordinates), chart.cap);
  let (mut at, mut iterations, capped) = descent(boxed, finish, start, coordinates, stop);
  let axes = coordinates.iter().map(|c| Axis {
    low: c.low,
    high: c.high,
    scale: c.scale,
  });
  let axes = axes.collect::<Vec<_>>();
  let read = |at: &[f64]| {
    let found = beside(valued, at, &axes, terms);
    let i = found.along;
    // A gain off an end of the box: the bound is named as its limit names it.
    let stop = match found.stop(at[i] <= axes[i].low || at[i] >= axes[i].high) {
      Stop::Bound(_) => Stop::Bound(coordinates[i].bound(i, at[i], chart.weights)),
      stop => stop,
    };
    (found, stop)
  };
  let (mut found, mut stop) = read(&at);
  // A gain beside the point: the finisher runs from the point of it, and the lower stays.
  for round in 0..=RESEATS {
    let lower = match stop {
      Stop::NotStationary | Stop::Bound(_) => found.best.clone(),
      _ => break,
    };
    // The last round has no search left: its gain is kept and its verdict stands.
    let (next, steps) = if round < RESEATS {
      within(boxed, finish, lower, coordinates)
    } else {
      (lower, 0)
    };
    iterations += steps;
    if boxed(&next) >= boxed(&at) {
      break;
    }
    at = next;
    if round < RESEATS {
      (found, stop) = read(&at);
    }
  }
  let mut lower = None;
  // A stop that names a parameter comes first, then the cap, which is never a convergence: the
  // check passes stalls a capped search leaves.
  if matches!(stop, Stop::Converged | Stop::NotStationary | Stop::Edge) {
    let fits = fitting(boxed, finish, &mut at, coordinates, found.bar());
    iterations += fits.iterations;
    lower = fits.lower;
    let named = named(&fits.as_well, &at, coordinates, chart.weights);
    stop = named.unwrap_or(if capped { Stop::Capped } else { stop });
  }
  let released = released(boxed, &at, chart);
  let (handed, steps) = handed(boxed, finish, &at, chart);
  iterations += steps;
  let lower = [lower, released, handed].into_iter().flatten();
  let lower = lower.min_by(|a, b| boxed(a).nan_last(&boxed(b)));
  let found = Found {
    at,
    stop,
    iterations,
    from: start.to_vec(),
  };
  (found, lower)
}

/// `point` with each coordinate inside its box, and at the box's middle where it is no number:
/// a parameter's own arithmetic can round past an end, or leave a share nothing tells.
fn held(mut point: Vec<f64>, coordinates: &[Coordinate]) -> Vec<f64> {
  for (value, c) in point.iter_mut().zip(coordinates) {
    let middle = 0.5 * (c.low + c.high);
    *value = if value.is_nan() {
      middle
    } else {
      value.clamp(c.low, c.high)
    };
  }
  point
}

/// The point of the largest gain past the bar that a step along one limit's parameter realises
/// beside `at`, the walks of [`beside`] on that axis alone.
fn released(boxed: &dyn Fn(&[f64]) -> f64, at: &[f64], chart: &Chart) -> Option<Vec<f64>> {
  let here = boxed(at);
  let mut best = (bar(here, chart.terms), None);
  for parameter in chart.parameters {
    let moved = |to: f64| Some(held((parameter.moved)(at, to)?, chart.coordinates));
    let cost = |value: &[f64]| Some(boxed(&moved(value[0])?)).filter(|cost| *cost < NO_VALUE);
    let axis = std::slice::from_ref(&parameter.axis);
    let read = beside(cost, &[(parameter.of)(at)], axis, chart.terms);
    let Some(moved) = moved(read.best[0]) else {
      continue;
    };
    let gain = here - boxed(&moved);
    if read.gain > read.bar() && gain > best.0 {
      best = (gain, Some(moved));
    }
  }
  best.1
}

/// The lowest refit more than the bar below `at` from where a parameter at rest on its bound
/// carries its kind's whole total: a second maximum, which a walk along the parameter falls to.
fn handed(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  at: &[f64],
  chart: &Chart,
) -> (Option<Vec<f64>>, usize) {
  let here = boxed(at);
  let (mut best, mut iterations) = ((here - bar(here, chart.terms), None), 0);
  for parameter in chart.parameters {
    let Some(far) = &parameter.far else {
      continue;
    };
    let far = held(far(at), chart.coordinates);
    // Nothing to hand over where the parameter holds its share, or its kind's total rests too.
    if !parameter.rests(at) || parameter.rests(&far) {
      continue;
    }
    let (fit, steps) = within(boxed, finish, far, chart.coordinates);
    iterations += steps;
    let cost = boxed(&fit);
    if cost < best.0 {
      best = (cost, Some(fit));
    }
  }
  (best.1, iterations)
}

#[cfg(test)]
mod tests;
