//! Lévy calibration coordinates. Variance Gamma uses variance and the share of ν's room
//! below the moment cap. NIG uses distances to the two moment boundaries.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_distributions::RealExt;

use super::DOMAIN_MARGIN;
use super::loss::NIG_SPAN;
use super::loss::param_bounds;
use super::types::LevyModelType;
use crate::calibration::least_squares::Room;
use crate::calibration::periodic_map;
use crate::calibration::periodic_slopes;
use crate::calibration::stencil::room;
use crate::calibration::stencil::step;

/// Variance Gamma's `ν` between its floor and its cap at `(σ², θ)`, `DOMAIN_MARGIN` inside
/// `1 − θν − σ²ν/2 > 0`; the cap is `ν`'s ceiling where the condition binds no lower.
fn variance_gamma_edges(variance: f64, theta: f64) -> (f64, f64) {
  // Reference: Madan, Carr & Chang (1998), eq. (22), DOI 10.1023/A:1009703431535.
  let bounds = param_bounds(LevyModelType::VarianceGamma);
  let (rate, (floor, ceiling)) = (theta + 0.5 * variance, bounds[2]);
  let binds = rate * ceiling > 1.0 - DOMAIN_MARGIN;
  let cap = if binds {
    (1.0 - DOMAIN_MARGIN) / rate
  } else {
    ceiling
  };
  (floor, cap)
}

/// NIG's `(u, v) = (α + β − 0.01, α − β − 1.01)`: `u ≥ 0` and `v ≥ 0` are `α > |β|` and
/// `α > |β + 1|`, `DOMAIN_MARGIN` inside.
fn nig_coordinates(alpha: f64, beta: f64) -> (f64, f64) {
  // Reference: Barndorff-Nielsen (1997), Scand. J. Stat. 24(1), 1–13, DOI 10.1111/1467-9469.00045.
  (
    alpha + beta - DOMAIN_MARGIN,
    alpha - beta - 1.0 - DOMAIN_MARGIN,
  )
}

/// [`nig_coordinates`]' inverse.
fn nig_values(u: f64, v: f64) -> (f64, f64) {
  (0.5 * (u + v) + 0.5 + DOMAIN_MARGIN, 0.5 * (u - v - 1.0))
}

/// Variance Gamma uses squared volatility and a share in [0, 1]. NIG uses [0, NIG_SPAN]
/// for each of `u` and `v`.
pub(super) fn coordinate_bounds(model_type: LevyModelType) -> Vec<(f64, f64)> {
  let mut bounds = param_bounds(model_type);
  match model_type {
    LevyModelType::VarianceGamma => {
      // The cap rate θ + σ²/2 is affine in variance, so a straight step can follow its level set.
      let (lo, hi) = bounds[0];
      bounds[0] = (lo * lo, hi * hi);
      bounds[2] = (0.0, 1.0);
    }
    LevyModelType::Nig => {
      bounds[0] = (0.0, NIG_SPAN);
      bounds[1] = (0.0, NIG_SPAN);
    }
    _ => {}
  }
  bounds
}

/// The model's parameters at the folded coordinates `c`, inside its `E[e^X] < ∞` at every one.
pub(super) fn to_values(model_type: LevyModelType, c: &[f64]) -> Vec<f64> {
  let mut values = c.to_vec();
  match model_type {
    LevyModelType::VarianceGamma => {
      let (floor, cap) = variance_gamma_edges(c[0], c[1]);
      values[0] = c[0].sqrt();
      // At a share of 1 the sum can round an ulp past the cap.
      values[2] = (floor + c[2] * (cap - floor)).min_or_nan(cap);
    }
    LevyModelType::Nig => (values[0], values[1]) = nig_values(c[0], c[1]),
    _ => {}
  }
  values
}

/// [`to_values`]'s inverse at `values`, clamped into the box: a coupled parameter past an edge
/// starts on it.
pub(super) fn to_coordinates(model_type: LevyModelType, values: &[f64]) -> Vec<f64> {
  let bounds = coordinate_bounds(model_type);
  let clamp = |x: f64, j: usize| x.clamp(bounds[j].0, bounds[j].1);
  let mut c = values.to_vec();
  match model_type {
    LevyModelType::VarianceGamma => {
      let (lo, hi) = param_bounds(model_type)[0];
      let sigma = c[0].clamp(lo, hi);
      c[0] = sigma * sigma;
      let (floor, cap) = variance_gamma_edges(c[0], clamp(c[1], 1));
      c[2] = (values[2] - floor) / (cap - floor);
    }
    LevyModelType::Nig => (c[0], c[1]) = nig_coordinates(values[0], values[1]),
    _ => {}
  }
  (0..c.len()).map(|j| clamp(c[j], j)).collect()
}

/// The ν cap changes formula at θ + v/2 = (1 − margin)/ceiling. At the kink use the
/// constant-cap side, unless the coordinate's lower bound only leaves the moving side.
fn variance_gamma_branches(c: &[f64]) -> [(f64, bool); 2] {
  let bounds = param_bounds(LevyModelType::VarianceGamma);
  let switch = (1.0 - DOMAIN_MARGIN) / bounds[2].1;
  let rate = c[1] + 0.5 * c[0];
  let edges = [2.0 * (switch - c[1]), switch - 0.5 * c[0]];
  let floors = [bounds[0].0 * bounds[0].0, bounds[1].0];
  [0, 1].map(|j| {
    let at_floor = c[j] == floors[j] && (rate == switch || edges[j] <= floors[j]);
    (edges[j], rate > switch || at_floor)
  })
}

/// Restrict only the finite differences. A solver step may cross the cap switch freely.
pub(super) fn stencil_bounds(model: LevyModelType, c: &[f64]) -> Vec<(f64, f64)> {
  let mut bounds = coordinate_bounds(model);
  if model == LevyModelType::VarianceGamma {
    for (j, (edge, moving)) in variance_gamma_branches(c).into_iter().enumerate() {
      let (lo, hi) = &mut bounds[j];
      if moving {
        *lo = lo.max_or_nan(edge.min_or_nan(c[j]));
      } else {
        *hi = hi.min_or_nan(edge.max_or_nan(c[j]));
      }
    }
  }
  bounds
}

/// Scale the share stencil by the distance to the singularity in log(1 − ν·rate) if closer.
pub(super) fn coordinate_step(model: LevyModelType, c: &[f64], j: usize) -> f64 {
  let h = step(c[j]);
  if model == LevyModelType::VarianceGamma && j == 2 {
    let rate = c[1] + 0.5 * c[0];
    if rate > 0.0 {
      let (floor, cap) = variance_gamma_edges(c[0], c[1]);
      let limit = (rate.recip() - floor) / (cap - floor);
      return h.min_or_nan(step(limit - c[2]));
    }
  }
  h
}

/// Each raw coordinate reflected into its box, so that no step leaves it unmoved, and the
/// reflections' slopes.
pub(super) fn fold(model_type: LevyModelType, x: ArrayView1<f64>) -> (Vec<f64>, Array1<f64>) {
  let bounds = coordinate_bounds(model_type);
  let folded = x.iter().zip(&bounds);
  let folded = folded.map(|(&x, &(lo, hi))| periodic_map(x, lo, hi));
  (folded.collect(), periodic_slopes(x, &bounds))
}

/// Each raw coordinate's room before its folded value meets a bound of its box.
pub(super) fn room_in_box(model_type: LevyModelType, x: ArrayView1<f64>) -> Room {
  let (folded, slopes) = fold(model_type, x);
  let bounds = coordinate_bounds(model_type);
  let share =
    (model_type == LevyModelType::VarianceGamma).then(|| coordinate_step(model_type, &folded, 2));
  let mut room = room(&Array1::from_vec(folded), &bounds, slopes.view());
  if let Some(h) = share {
    room.strip[2] = h;
  }
  room
}

/// The pull's chain rule includes the folds, Variance Gamma's square root and moving cap,
/// and the NIG transformation.
pub(super) fn natural_jacobian(
  model_type: LevyModelType,
  c: &[f64],
  folds: ArrayView1<f64>,
) -> Array2<f64> {
  let mut jacobian = Array2::from_diag(&folds);
  match model_type {
    LevyModelType::VarianceGamma => {
      let (floor, cap) = variance_gamma_edges(c[0], c[1]);
      jacobian[(0, 0)] = 0.5 * folds[0] / c[0].sqrt();
      jacobian[(2, 2)] = (cap - floor) * folds[2];
      for (j, (_, moving)) in variance_gamma_branches(c).into_iter().enumerate() {
        if moving {
          let rate = c[1] + 0.5 * c[0];
          jacobian[(2, j)] = -[0.5, 1.0][j] * c[2] * cap / rate * folds[j];
        }
      }
    }
    LevyModelType::Nig => {
      jacobian[(0, 0)] = 0.5 * folds[0];
      jacobian[(0, 1)] = 0.5 * folds[1];
      jacobian[(1, 0)] = 0.5 * folds[0];
      jacobian[(1, 1)] = -0.5 * folds[1];
    }
    _ => {}
  }
  jacobian
}
