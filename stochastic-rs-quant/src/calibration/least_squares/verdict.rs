//! What a least-squares fit's verdict rests on: the first-order reading at the point it returns,
//! the exact fit, the check of a fit without a Jacobian, and a report's words.

use std::ops::RangeInclusive;

use basin::Jacobian;
use basin::Residual;
use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_distributions::RealExt;
use stochastic_rs_stats::optim::SolverStop;
use stochastic_rs_stats::optim::squares_stop;

use super::LeastSquaresProblem;
use super::LmReport;
use super::Objective;
use super::column_cosines;
use crate::linalg::svd_thin;

/// The bound on the reading of a converged fit: read at every stop, the crate's own fits have
/// cosines of 6.6e-4 or less on a minimum and read 3.3e-3 or more short of one.
pub(super) const STATIONARY: f64 = 3e-3;

/// The shares of a column's Gauss–Newton step the first-order check tries: the whole step
/// overshoots where a bound's map bends the residual.
const STEP_LADDER: [f64; 4] = [1.0, 0.25, 0.0625, 0.015625];

/// The dampings `σ₁²·4⁻ᵏ` of the path's steps: `pred(λ) ≤ 2·4ᵏ‖r‖²` clears `9e-6·‖r‖²` only from
/// `k = −8`, and at `k = 26` each direction above `σ₁√ε` takes its whole Gauss–Newton step.
const RUNGS: RangeInclusive<i32> = -8..=26;

/// The pricers' relative accuracy, the Fourier integrals' own tolerance: an rmse this share of
/// the quotes' root mean square is noise, and its angle to the Jacobian means nothing.
pub(crate) const PRICER_ACCURACY: f64 = 1e-8;

/// Whether `rmse` is within `accuracy` of `market`'s root mean square.
pub(crate) fn exact(rmse: f64, market: &[f64], accuracy: f64) -> bool {
  let size = crate::loss::rms(market.iter().copied(), market.len());
  rmse.is_finite() && size.is_finite() && rmse <= accuracy * size
}

/// The first-order check of a sum of squares over its box for a fit with no Jacobian: a gain counts
/// above `floor` and `STATIONARY²` of the cost, what a column's step at that measure lowers it by.
pub(crate) fn boxed_stop(
  cost: impl Fn(&[f64]) -> Option<f64>,
  at: &[f64],
  boxed: &[(&str, f64, f64)],
  floor: f64,
  search: SolverStop,
) -> (bool, String) {
  squares_stop(cost, at, boxed, floor, STATIONARY * STATIONARY, search)
}

/// The Levenberg–Marquardt steps from a point over the columns `free`, `Ĵ = UΣVᵀ` those columns
/// of the Jacobian at unit norm.
///
/// $$
/// s(\lambda)=-V\\,\mathrm{diag}\Big(\frac{\sigma_i}{\sigma_i^2+\lambda}\Big)U^\top r,\qquad
/// \mathrm{pred}(\lambda)=\sum_i(u_i^\top r)^2\\,
/// \frac{\sigma_i^2(\sigma_i^2+2\lambda)}{(\sigma_i^2+\lambda)^2}
/// $$
struct Steps<'a> {
  free: Vec<usize>,
  norms: &'a [f64],
  sigma: Array1<f64>,
  along: Array1<f64>,
  vt: Array2<f64>,
}

impl<'a> Steps<'a> {
  /// `None` where the factorisation fails.
  fn over(j: &Array2<f64>, r: &Array1<f64>, norms: &'a [f64], free: Vec<usize>) -> Option<Self> {
    let unit = Array2::from_shape_fn((j.nrows(), free.len()), |(row, c)| {
      j[[row, free[c]]] / norms[free[c]]
    });
    let (u, sigma, vt) = svd_thin(unit.view())?;
    let along = u.t().dot(r);
    Some(Self {
      free,
      norms,
      sigma,
      along,
      vt,
    })
  }

  /// The damping of rung `k`, `σ₁²·4⁻ᵏ`.
  fn damping(&self, rung: i32) -> f64 {
    let top = f64::max_or_nan_fold(self.sigma.iter().copied());
    top * top * 4f64.powi(-rung)
  }

  fn weights(&self, damping: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
    let terms = self.sigma.iter().zip(&self.along);
    terms.map(move |(s, a)| (*s, s * a / (s * s + damping)))
  }

  fn predicted(&self, damping: f64) -> f64 {
    let terms = self.weights(damping);
    terms.map(|(s, w)| w * w * (s * s + 2.0 * damping)).sum()
  }

  /// `x` moved by the step at `damping`.
  fn from(&self, x: &Array1<f64>, damping: f64) -> Array1<f64> {
    let weights = self.weights(damping).map(|(_, w)| w);
    let step = self.vt.t().dot(&weights.collect::<Array1<f64>>());
    let mut moved = x.clone();
    for (c, column) in self.free.iter().enumerate() {
      moved[*column] -= step[c] / self.norms[*column];
    }
    moved
  }
}

impl<P: LeastSquaresProblem> Objective<P> {
  /// The first-order reading at `x`, whatever stopped the solve there: [`columns`](Self::columns),
  /// and where they pass the root of [`path`](Self::path); NaN where `x` has no rows.
  pub(super) fn stationarity(&self, x: &Array1<f64>) -> f64 {
    let rows = Residual::residual(&self, x).and_then(|r| Ok((r, Jacobian::jacobian(&self, x)?)));
    let Ok((r, j)) = rows else {
      return if self.flat.get() { 0.0 } else { f64::NAN };
    };
    let columns = self.columns(x, &r, &j);
    match columns <= STATIONARY {
      true => columns.max_or_nan(self.path(x, &r, &j).sqrt()),
      false => columns,
    }
  }

  /// The largest `|Jⱼᵀr| / (‖Jⱼ‖‖r‖)` at `x` over the columns with a share `t` of whose
  /// Gauss–Newton step, to either side, `‖r‖²` falls by half the `t(2 − t)·cos²·‖r‖²` it predicts.
  fn columns(&self, x: &Array1<f64>, r: &Array1<f64>, j: &Array2<f64>) -> f64 {
    let cost = r.dot(r);
    let lowers = |column: usize, step: f64, predicted: f64| {
      let mut beside = x.clone();
      beside[column] += step;
      Residual::residual(&self, &beside).is_ok_and(|q| q.dot(&q) < cost - 0.5 * predicted)
    };
    // A successful step fixes the maximum once all larger cosines have
    // failed. Probing smaller directions can require another full pricing grid.
    let mut candidates = column_cosines(r, j)
      .into_iter()
      .enumerate()
      .filter(|(_, c)| c.is_nan() || c.abs() > STATIONARY)
      .collect::<Vec<_>>();
    candidates.sort_unstable_by(|(_, a), (_, b)| b.abs().total_cmp(&a.abs()));
    for (column, cosine) in candidates {
      // Absolute NaNs sort ahead of positive infinity under total_cmp.
      if cosine.is_nan() {
        return f64::NAN;
      }
      let step = cosine * cost.sqrt() / j.column(column).dot(&j.column(column)).sqrt();
      // A bound or a kink can leave the improving step against the Jacobian's sign.
      if STEP_LADDER.iter().any(|share| {
        let predicted = share * (2.0 - share) * cosine * cosine * cost;
        lowers(column, -share * step, predicted) || lowers(column, share * step, predicted)
      }) {
        return cosine.abs();
      }
    }
    0.0
  }

  /// The largest share of `‖r‖²` a Levenberg–Marquardt step from `x` realises, for the valley no
  /// column runs along; in a box a coordinate a step would carry across its bound is held from it.
  fn path(&self, x: &Array1<f64>, r: &Array1<f64>, j: &Array2<f64>) -> f64 {
    let cost = r.dot(r);
    let norms = j
      .columns()
      .into_iter()
      .map(|column| column.dot(&column).sqrt());
    let norms = norms.collect::<Vec<_>>();
    let live = (0..norms.len())
      .filter(|c| norms[*c] > 0.0)
      .collect::<Vec<_>>();
    if cost == 0.0 || live.is_empty() {
      return 0.0;
    }
    let room = self.bounds.as_ref().map(|bounds| (bounds.rooms)(x.view()));
    let Some(mut steps) = Steps::over(j, r, &norms, live) else {
      return f64::NAN;
    };
    let bar = STATIONARY * STATIONARY * cost;
    // A point its longest step leaves in place is on the model's minimum to its last bit.
    if steps.from(x, steps.damping(*RUNGS.end())) == *x {
      return 0.0;
    }
    let mut fall = 0.0_f64;
    // From the shortest step whose predicted fall clears the bar, four times less damping while
    // the cost falls: the prediction is no reading, the fall a step realises is.
    for rung in RUNGS {
      let moved = loop {
        let damping = steps.damping(rung);
        if steps.predicted(damping) <= bar {
          break None;
        }
        let moved = steps.from(x, damping);
        let inside = |c: &usize| {
          let step = moved[*c] - x[*c];
          room
            .as_ref()
            .is_none_or(|room| -room.down[*c] <= step && step <= room.up[*c])
        };
        let kept = steps.free.iter().copied().filter(inside);
        let kept = kept.collect::<Vec<_>>();
        if kept.len() == steps.free.len() {
          break Some(moved);
        }
        if kept.is_empty() {
          return fall / cost;
        }
        // The reduced step of the projected method: the rest step with that coordinate where it is.
        match Steps::over(j, r, &norms, kept) {
          Some(held) => steps = held,
          None => return f64::NAN,
        }
      };
      let Some(moved) = moved.filter(|moved| moved != x) else {
        continue;
      };
      let gain = Residual::residual(&self, &moved).map_or(f64::NAN, |q| cost - q.dot(&q));
      if gain.is_nan() || gain <= 0.0 {
        break;
      }
      fall = fall.max(gain);
      if gain > bar {
        break;
      }
    }
    fall / cost
  }
}

impl LmReport {
  /// Why the fit stopped, in the crate's own words: `converged` at any stop whose point passes,
  /// else the solver's stop, `not stationary` where that was its own tolerances.
  pub fn message(&self) -> &'static str {
    match self.reason {
      _ if self.flat => "flat objective",
      _ if self.converged => "converged",
      SolverStop::Converged => "not stationary",
      stop => stop.words(),
    }
  }

  /// Whether the solver itself stopped on its tolerances, before the first-order check.
  #[cfg(test)]
  pub(crate) fn solver_converged(&self) -> bool {
    self.reason == SolverStop::Converged
  }

  /// At any stop that has a point, a fit whose `rmse` is within `accuracy` of `market`'s root mean
  /// square is converged: the pricers' accuracy is `1e-8`, an f32 surrogate's `8·f32::EPSILON`.
  pub fn settled(self, rmse: f64, market: &[f64], accuracy: f64) -> Self {
    let repriced = self.started && !self.flat && exact(rmse, market, accuracy);
    Self {
      converged: self.converged || repriced,
      ..self
    }
  }
}
