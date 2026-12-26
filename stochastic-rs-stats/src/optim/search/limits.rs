//! The fit at each limit a family declares, and the stop a limit that fits as well words.

use super::super::certificate::Stop;
use super::super::certificate::rests;
use super::super::curvature::standard_errors;
use super::Finish;
use super::STEP;
use super::chart::Coordinate;
use super::chart::FOLDS;
use super::chart::Limit;
use super::chart::SHAPE_FOLDS;
use super::chart::Weight;
use super::within;

/// How far above the estimate's cost a limit's fit may end and fit as well. A convention:
/// `z²/2` at `z = 0.1` model-based standard errors, in summed log-likelihood.
pub(crate) const AT_LIMIT: f64 = 5e-3;

/// Model-based standard errors past which a limit is not read, a convention. It assumes a limit
/// the model puts `K²/2 = 648` above the estimate is not in fact within `Δ` of it (`1.3e5`).
const SCREEN: f64 = FOLDS;

/// The second differences' steps in a coordinate's scale: the simplex's own, then an eighth of
/// it where that gives no model. At `1e-3` a likelihood's roughness at a large shape is curvature.
const CURVATURE_STEPS: [f64; 2] = [STEP, 0.125 * STEP];

/// Doublings of a first step that carry a pin from an estimate to any bound.
const STAGES: i32 = 6;

/// Where a pin toward `limit` along coordinate `i` ends: the limit, or short of it where a held
/// logarithm is `1/√ε` above its centre, its own limit as a shape's is.
pub(super) fn pin_end(limit: &Limit, i: usize, at: &[f64], coordinates: &[Coordinate]) -> f64 {
  let room = limit.held.map_or(f64::INFINITY, |held| {
    let other = &coordinates[held];
    (0.5 * (other.low + other.high) + SHAPE_FOLDS - at[held]).max(0.0)
  });
  // `at[i] + (limit.at - at[i])` can round past the limit, out of the box and of every value.
  if room >= (limit.at - at[i]).abs() {
    return limit.at;
  }
  at[i] + (limit.at - at[i]).signum() * room
}

/// Whether each coordinate has a limit whose pin ends within [`SCREEN`] standard errors of `at`
/// by the quadratic model there; with no such model (no value, no positive curvature) each is.
pub(super) fn screened(
  objective: &dyn Fn(&[f64]) -> f64,
  at: &[f64],
  coordinates: &[Coordinate],
) -> Vec<bool> {
  let limited = coordinates.iter().map(|c| !c.limits.is_empty());
  let limited = limited.collect::<Vec<_>>();
  if !limited.contains(&true) {
    return limited;
  }
  let model = CURVATURE_STEPS.iter().find_map(|step| {
    let steps = coordinates.iter().map(|c| step * c.scale);
    standard_errors(objective, at, &steps.collect::<Vec<_>>())
  });
  let Some(errors) = model else {
    return limited;
  };
  let near = |(i, c): (usize, &Coordinate)| {
    let reach = SCREEN * errors[i];
    let ends = c
      .limits
      .iter()
      .map(|limit| pin_end(limit, i, at, coordinates));
    ends.into_iter().any(|end| (end - at[i]).abs() <= reach)
  };
  coordinates.iter().enumerate().map(near).collect()
}

/// A limit by its coordinate.
pub(super) type Placed<'a> = (usize, &'a Limit);

/// What the fits at the limits of a point show.
pub(super) struct Fits<'a> {
  /// The limits whose fits are within [`AT_LIMIT`] of the point's cost and `bar` of the best of
  /// them, that one first.
  pub(super) as_well: Vec<Placed<'a>>,
  pub(super) iterations: usize,
  /// A fit on a pin's way that is more than `bar` below the answer.
  pub(super) lower: Option<Vec<f64>>,
}

/// The fit at each limit that is read, `at` moving to the best-fitting one where that is lower.
pub(super) fn fitting<'a>(
  boxed: &dyn Fn(&[f64]) -> f64,
  finish: &impl Finish,
  at: &mut Vec<f64>,
  coordinates: &'a [Coordinate],
  bar: f64,
) -> Fits<'a> {
  let (here, mut iterations) = (boxed(at), 0);
  let mut best = (here + AT_LIMIT, None, at.clone());
  let mut fits = Vec::new();
  let mut inside = (f64::INFINITY, at.clone());
  let read = screened(boxed, at, coordinates);
  for (i, coordinate) in coordinates.iter().enumerate().filter(|(i, _)| read[*i]) {
    for limit in &coordinate.limits {
      let end = pin_end(limit, i, at, coordinates);
      let toward = (end - at[i]).signum();
      let steps = (0..STAGES).map(|k| at[i] + toward * coordinate.scale * f64::from(1 << k));
      let short = steps.take_while(|value| (end - value) * toward > 0.0);
      let mut fit = at.clone();
      for value in short.chain([end]) {
        let pin = |p: &[f64]| {
          let mut pinned = p.to_vec();
          pinned[i] = value;
          pinned
        };
        let mut from = pin(&fit);
        if let Some(held) = limit.held {
          from[held] += fit[i] - value;
        }
        let (free, steps) = within(&|p: &[f64]| boxed(&pin(p)), finish, from, coordinates);
        iterations += steps;
        fit = pin(&free);
        let cost = boxed(&fit);
        if value != end && cost < inside.0 {
          inside = (cost, fit.clone());
        }
      }
      let cost = boxed(&fit);
      if cost <= here + AT_LIMIT {
        fits.push((cost, (i, limit)));
      }
      if cost <= best.0 && (best.1.is_none() || cost < best.0) {
        best = (cost, Some((i, limit)), fit);
      }
    }
  }
  if best.0 < here {
    *at = best.2;
  }
  let answer = best.0.min(here);
  // A corner's bounds fit alike to the rounding of their sums: each that ties the best is named.
  let ties = fits.into_iter().filter(|(cost, _)| *cost <= best.0 + bar);
  let ties = ties.map(|(_, placed)| placed);
  let other = ties.filter(|placed| best.1.is_none_or(|best| !same(best, *placed)));
  Fits {
    as_well: best.1.into_iter().chain(other).collect(),
    iterations,
    lower: (inside.0 < answer - bar).then_some(inside.1),
  }
}

fn same(a: Placed, b: Placed) -> bool {
  a.0 == b.0 && std::ptr::eq(a.1, b.1)
}

/// The stop of a point whose limits `as_well` fit as well, the best first, or that is within the
/// check's first step of a bound: the first's word, and for a bound every bound among them.
pub(super) fn named(
  as_well: &[Placed],
  at: &[f64],
  coordinates: &[Coordinate],
  weights: &[Weight],
) -> Option<Stop> {
  let read = |(i, limit): Placed| (limit.bounds(), limit.names(i, weights));
  let best = as_well.first().map(|best| read(*best));
  let mut all = best.into_iter().collect::<Vec<_>>();
  for (i, c) in coordinates.iter().enumerate() {
    let fits = |limit: &Limit| as_well.iter().any(|placed| same(*placed, (i, limit)));
    let here = c
      .limits
      .iter()
      .filter(|limit| limit.rests(c, at[i]) || fits(limit));
    all.extend(here.map(|limit| read((i, limit))));
    // An end of the box that no limit is declared at is the coordinate's own bound, at its place.
    let near = |end: f64| c.limit(end).is_none() && rests((at[i] - end).abs(), 0.0, c.scale);
    all.extend((near(c.low) || near(c.high)).then(|| (true, vec![i])));
  }
  // A fit moved to one limit can leave another weight at zero with its logit short of its end.
  let low = |weight: &&Weight| weight.parameter.rests(at);
  all.extend(weights.iter().filter(low).map(|w| (true, vec![w.names])));
  let (bound, first) = all.first()?;
  if !bound {
    return Some(Stop::Unidentified(first[0]));
  }
  let mut bounds = Vec::new();
  for name in all
    .iter()
    .filter(|(bound, _)| *bound)
    .flat_map(|(_, names)| names)
  {
    if !bounds.contains(name) {
      bounds.push(*name);
    }
  }
  // The family's weights first, in its order, then the other bounds as they were read.
  let declared = |name: &usize| weights.iter().position(|weight| weight.names == *name);
  bounds.sort_by_key(|name| declared(name).unwrap_or(weights.len()));
  Some(Stop::Bound(bounds))
}
