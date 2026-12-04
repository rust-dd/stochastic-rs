//! Johnson SU maximum likelihood, searched in the normal scores of two points, `ξ` and `ln λ`.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use super::Sample;
use super::negative_log_likelihood;
use super::sample;
use crate::StatsError;
use crate::evt::gpd::fit_in_data_units;
use crate::evt::gpd::information_inverse;
use crate::optim::best_start;
use crate::optim::certificate::bar;
use crate::optim::search::Coordinate;
use crate::optim::search::Found;
use crate::optim::search::NO_VALUE;
use crate::optim::search::by_differences;
use crate::optim::search::covered;
use crate::optim::search::minimise;
use crate::traits::FloatExt;
use crate::traits::RealExt;

/// Spreads about the mean that hold `ξ`, `ε^{−1/4}`: `γ` and `δ asinh` grow up to 45 times as fast
/// and their rounding enters each score. A law past them is normal to `n/9e7` in log-likelihood.
const REACH: f64 = 8192.0;

/// Spreads past an end of the sample at which a log-normal branch's starts put their threshold.
const BEYOND: [f64; 3] = [1.0, 3.0, 10.0];

/// `e`-folds under the spread of a branch start's `λ`: past `ln(1/√ε)` the law is its log-normal
/// limit to the rounding of a likelihood.
const BRANCH_FOLDS: f64 = 18.0;

/// Johnson SU maximum-likelihood fit.
#[derive(Debug, Clone)]
pub struct JohnsonSuFit {
  /// Skew shape $\hat\gamma$.
  pub gamma: f64,
  /// Tail shape $\hat\delta$.
  pub delta: f64,
  /// Location $\hat\xi$.
  pub xi: f64,
  /// Scale $\hat\lambda$.
  pub lambda: f64,
  /// Standard errors of `[gamma, delta, xi, lambda]`.
  pub std_errors: Array1<f64>,
  /// Inverse observed information for `[gamma, delta, xi, lambda]`, `±∞` past the double range.
  pub covariance: Array2<f64>,
  /// Maximised log-likelihood.
  pub log_likelihood: f64,
  /// $8 - 2\ell$.
  pub aic: f64,
  /// $4\log n - 2\ell$.
  pub bic: f64,
  /// Number of observations.
  pub nobs: usize,
  /// Iterations of the simplex and of every L-BFGS polish and refit at a limit.
  pub iterations: usize,
  /// No step along one parameter of the search gains `1e-7` in log-likelihood, and neither limit
  /// law fitted from the estimate, normal or log-normal, fits as well: stationary, not global.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `delta is not identified` (the normal law fits as
  /// well), `lambda is not identified` (the log-normal does), `stopped at the bound of xi`…
  pub message: String,
}

/// The negative log-likelihood, in logarithms throughout: toward the normal law `z` is thousands
/// of errors out on the way, where the density underflows and its logarithm does not.
fn log_density(x: &[f64], gamma: f64, delta: f64, xi: f64, lambda: f64) -> f64 {
  if !(delta > 0.0 && lambda > 0.0 && delta.is_finite() && lambda.is_finite()) {
    return NO_VALUE;
  }
  let level = delta.ln() - lambda.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
  negative_log_likelihood(x, |v| {
    let y = (v - xi) / lambda;
    let z = gamma + delta * y.asinh();
    level - y.hypot(1.0).ln() - 0.5 * z * z
  })
}

/// `asinh(p) − asinh(q)` for `p − q = d`, without the cancellation of two large arcs of one sign.
fn arc_difference(p: f64, q: f64, d: f64) -> f64 {
  if p * q <= 0.0 {
    return p.asinh() - q.asinh();
  }
  (d * (p + q) / (p * q.hypot(1.0) + q * p.hypot(1.0))).asinh()
}

/// The search's chart: the scores `z = γ + δ asinh((x − ξ)/λ)` of two points as their half sum and
/// the logarithm of their difference, `ξ` in spreads from the mean, and `ln λ`.
pub(super) struct Scores {
  pub(super) mean: f64,
  pub(super) sd: f64,
}

impl Scores {
  fn ends(&self) -> (f64, f64) {
    (self.mean - self.sd, self.mean + self.sd)
  }

  /// `ξ` at a point of the chart, a double in the data's unit: the one the cost reads is returned.
  fn xi(&self, p: &[f64]) -> f64 {
    self.mean + self.sd * p[2]
  }

  /// `asinh((low − ξ)/λ)` and what the arc of `high` adds to it.
  fn arcs(&self, xi: f64, lambda: f64) -> (f64, f64) {
    let (low, high) = self.ends();
    let (p, q) = ((high - xi) / lambda, (low - xi) / lambda);
    (q.asinh(), arc_difference(p, q, (high - low) / lambda))
  }

  /// `[γ, δ, ξ, λ]` at a point of the chart.
  fn natural(&self, p: &[f64]) -> [f64; 4] {
    let (xi, lambda) = (self.xi(p), p[3].exp());
    let (low, span) = self.arcs(xi, lambda);
    let delta = p[1].exp() / span;
    [p[0] - delta * (low + 0.5 * span), delta, xi, lambda]
  }

  /// The chart's point of the log-normal law of `|x − threshold|` by the moments of its logarithm,
  /// at `lambda`: a start on the branch whose limit that law is.
  fn log_normal(&self, x: &[f64], threshold: f64, lambda: f64) -> Vec<f64> {
    let (low, high) = self.ends();
    let side = (low - threshold).signum();
    let log = |v: f64| (v - threshold).abs().ln();
    let n = x.len() as f64;
    let mean = x.iter().map(|v| log(*v)).sum::<f64>() / n;
    let sd = (x.iter().map(|v| (log(*v) - mean).powi(2)).sum::<f64>() / n).sqrt();
    let (low, high) = (log(low), log(high));
    let half_sum = side * (0.5 * (low + high) - mean) / sd;
    vec![
      half_sum,
      (side * (high - low) / sd).ln(),
      (threshold - self.mean) / self.sd,
      lambda.ln(),
    ]
  }

  /// The chart's point of `[γ, δ, ξ, λ]`.
  pub(super) fn point(&self, [gamma, delta, xi, lambda]: [f64; 4]) -> Vec<f64> {
    let (low, span) = self.arcs(xi, lambda);
    let half_sum = gamma + delta * (low + 0.5 * span);
    let spreads = (xi - self.mean) / self.sd;
    vec![half_sum, (delta * span).ln(), spreads, lambda.ln()]
  }

  /// The negative log-likelihood at a point of the chart, each score from its arc's difference to
  /// `low`'s: exact where `ξ` is so far that the arcs agree to their last digits.
  pub(super) fn cost(&self, x: &[f64], p: &[f64]) -> f64 {
    let (xi, lambda) = (self.xi(p), p[3].exp());
    if !(lambda > 0.0 && lambda.is_finite()) {
      return NO_VALUE;
    }
    let (low, high) = self.ends();
    let q = (low - xi) / lambda;
    let span = arc_difference((high - xi) / lambda, q, (high - low) / lambda);
    let delta = p[1].exp() / span;
    let level = p[1] - span.ln() - p[3] - 0.5 * (2.0 * std::f64::consts::PI).ln();
    negative_log_likelihood(x, |v| {
      let y = (v - xi) / lambda;
      let z = p[0] + delta * (arc_difference(y, q, (v - low) / lambda) - 0.5 * span);
      level - y.hypot(1.0).ln() - 0.5 * z * z
    })
  }
}

/// Johnson SU maximum likelihood of `data` at unit scale; `Err` below 10 observations, on a
/// non-finite one, a constant sample or an estimate past the double range.
pub fn fit_johnson_su<T: FloatExt>(data: ArrayView1<T>) -> Result<JohnsonSuFit, StatsError> {
  let Sample { x, mean, sd, unit } = sample(data, 10)?;
  let scores = Scores { mean, sd };
  let objective = |p: &[f64]| scores.cost(&x, p);
  let mut starts = Vec::new();
  for gamma0 in [-1.0, 0.0, 1.0] {
    for delta0 in [0.5_f64, 1.0, 2.0] {
      starts.push(scores.point([gamma0, delta0, mean, sd]));
    }
  }
  // A group of starts on each log-normal branch, the threshold past that end of the sample.
  let branch = |end: f64, side: f64| {
    BEYOND
      .map(|spreads| scores.log_normal(&x, end + side * spreads * sd, sd * (-BRANCH_FOLDS).exp()))
  };
  let below = branch(f64::min_or_nan_fold(x.iter().copied()), -1.0);
  let above = branch(f64::max_or_nan_fold(x.iter().copied()), 1.0);
  let coordinates = [
    Coordinate::free(),
    Coordinate::log(starts[4][1]),
    // In spreads from the mean: the finisher's L-BFGS steps in raw coordinates, not their scales.
    Coordinate::location_within(0.0, 1.0, REACH),
    // `λ → ∞` at `δ/λ` is the normal law; `λ → 0` the log-normal, which tells `γ − δ ln λ` alone.
    Coordinate::log(sd.ln()).diverging(1).vanishing(3),
  ];
  let search = |groups: &[&[Vec<f64>]]| {
    minimise(
      objective,
      by_differences,
      groups,
      &[],
      &coordinates,
      &[],
      x.len(),
    )
  };
  let centre = search(&[&starts]);
  // A fit that has not converged reads the centre's other starts: several reach an interior
  // maximum where the lowest start runs to the normal law.
  let centre = if centre.stop.converged() {
    centre
  } else {
    let first = best_start(&starts, objective).expect("nine starts");
    let others = starts.iter().filter(|start| *start != first);
    let others = others.cloned().collect::<Vec<_>>();
    covered(
      objective,
      by_differences,
      centre,
      &others,
      &coordinates,
      x.len(),
    )
  };
  // The fit from the sample's centre stands unless a branch's ends lower by the check's bar.
  let branches = search(&[&below, &above]);
  let cost = objective(&centre.at);
  let lower = objective(&branches.at) < cost - bar(cost, x.len());
  let found = Found {
    iterations: centre.iterations + branches.iterations,
    ..if lower { branches } else { centre }
  };
  let natural = scores.natural(&found.at);
  let log_likelihood = -scores.cost(&x, &found.at);
  let nll = |p: &[f64]| log_density(&x, p[0], p[1], p[2], p[3]);
  let covariance = information_inverse(&nll, &natural, &[1.0, natural[1], sd, natural[3]]);
  let fit = fit_in_data_units(
    natural,
    &covariance,
    log_likelihood,
    x.len(),
    unit,
    [0, 0, 1, 1],
  )?;
  let [gamma, delta, xi, lambda] = fit.params;
  let n = x.len() as f64;
  Ok(JohnsonSuFit {
    gamma,
    delta,
    xi,
    lambda,
    std_errors: fit.std_errors,
    covariance: fit.covariance,
    log_likelihood: fit.log_likelihood,
    aic: 8.0 - 2.0 * fit.log_likelihood,
    bic: 4.0 * n.ln() - 2.0 * fit.log_likelihood,
    nobs: x.len(),
    iterations: found.iterations,
    converged: found.stop.converged(),
    message: found.stop.message(&["gamma", "delta", "xi", "lambda"]),
  })
}

#[cfg(test)]
mod tests {
  use super::arc_difference;

  /// Two arcs `1e-3` apart at `1e12` agree to their last digits; their difference is `d/√(1+q²)`
  /// to its second order, `5e-16` of it, where subtracting them gives a whole number of ulps of 28.
  #[test]
  fn the_difference_of_two_far_arcs_keeps_its_digits() {
    let (q, d) = (1e12_f64, 1e-3);
    let exact = d / q.hypot(1.0);
    let read = arc_difference(q + d, q, d);
    assert!((read / exact - 1.0).abs() < 1e-14, "{read} against {exact}");
    assert!((((q + d).asinh() - q.asinh()) / exact - 1.0).abs() > 1e-3);
    for (p, q) in [(0.5, -0.25), (3.0, 1.0), (-2.0, -7.0), (0.0, 4.0)] {
      let direct = f64::asinh(p) - f64::asinh(q);
      let read = arc_difference(p, q, p - q);
      assert!(
        (read - direct).abs() < 1e-15,
        "{p}, {q}: {read} against {direct}"
      );
    }
  }
}
