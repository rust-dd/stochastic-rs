//! The fit at each limit a family declares, and the stop a limit that fits as well words.

use super::super::certificate::Stop;
use super::super::curvature::standard_errors;
use super::Finish;
use super::STEP;
use super::chart::Coordinate;
use super::chart::FOLDS;
use super::chart::Limit;
use super::chart::Parameter;
use super::chart::SHAPE_FOLDS;

/// How far above the estimate's cost a limit's fit may end and fit as well. A convention:
/// `z²/2` at `z = 0.1` model-based standard errors, in summed log-likelihood.
const AT_LIMIT: f64 = 5e-3;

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
  /// The limit whose fit is the best of those within [`AT_LIMIT`] of the point's cost.
  pub(super) as_well: Option<Placed<'a>>,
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
        let (free, steps) = finish(&|p: &[f64]| boxed(&pin(p)), from);
        iterations += steps;
        fit = pin(&free);
        let cost = boxed(&fit);
        if value != end && cost < inside.0 {
          inside = (cost, fit.clone());
        }
      }
      let cost = boxed(&fit);
      if cost <= best.0 && (best.1.is_none() || cost < best.0) {
        best = (cost, Some((i, limit)), fit);
      }
    }
  }
  if best.0 < here {
    *at = best.2;
  }
  let answer = best.0.min(here);
  Fits {
    as_well: best.1,
    iterations,
    lower: (inside.0 < answer - bar).then_some(inside.1),
  }
}

/// The stop of a point a limit fits as well as, or that is within the check's first step of a
/// bound: no estimate, a limit, in the family's word for it where it declares one.
pub(super) fn named(
  as_well: Option<Placed>,
  at: &[f64],
  coordinates: &[Coordinate],
  weights: &[Parameter],
) -> Option<Stop> {
  let stop = |(i, limit): Placed| {
    let names = limit.names(i, weights);
    if limit.bounds() {
      Stop::Bound(names)
    } else {
      Stop::Unidentified(names[0])
    }
  };
  let near = |c: &Coordinate| f64::EPSILON.cbrt() * c.scale;
  let resting = || {
    (at.iter().zip(coordinates).enumerate()).find_map(|(i, (v, c))| {
      let end = [c.low, c.high]
        .into_iter()
        .find(|end| (v - end).abs() <= near(c))?;
      Some(
        c.limit(end)
          .map_or(Stop::bound(i), |limit| stop((i, limit))),
      )
    })
  };
  as_well.map(stop).or_else(resting)
}
