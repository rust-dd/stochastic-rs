//! Variance-gamma maximum likelihood through the Bessel-form density, searched in the law's
//! deviation, its order `1/ν − ½`, its drift's share of the variance and its mean.

use std::cell::RefCell;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_distributions::traits::DistributionExt;
use stochastic_rs_distributions::variance_gamma::SimdVarianceGamma;

use super::Sample;
use super::negative_log_likelihood;
use super::sample;
use crate::StatsError;
use crate::evt::gpd::fit_in_data_units;
use crate::evt::gpd::information_inverse;
use crate::optim::certificate::Stop;
use crate::optim::certificate::first_step;
use crate::optim::certificate::rests;
use crate::optim::search::AT_LIMIT;
use crate::optim::search::Coordinate;
use crate::optim::search::LOGIT;
use crate::optim::search::NO_VALUE;
use crate::traits::FloatExt;
use crate::traits::RealExt;

pub(super) mod refits;

mod search;

/// The order's logarithm within `ln(1/√ε)` of zero: below, `ν` is `2` to the rounding of the order
/// it gives; above, the law's skewness is within `2√ν = 2.5e-4` of the normal's, its kurtosis `6ν`.
const ORDER: (f64, f64) = (-18.0, 18.0);

/// Variance-gamma maximum-likelihood fit.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VarianceGammaFit {
  /// Volatility $\hat\sigma$.
  pub sigma: f64,
  /// Gamma-clock variance rate $\hat\nu$.
  pub nu: f64,
  /// Drift $\hat\theta$.
  pub theta: f64,
  /// Location $\hat\mu$.
  pub mu: f64,
  /// Standard errors of `[sigma, nu, theta, mu]`.
  pub std_errors: Array1<f64>,
  /// Inverse observed information for `[sigma, nu, theta, mu]`, `±∞` past the double range.
  pub covariance: Array2<f64>,
  /// Log-likelihood at the estimate: a maximum on the bound of `sigma` under `ν̂ = 1`, the chart's
  /// reach from it; the normal law's stand-in reads `1.9e-9 n |excess kurtosis|` under that law's.
  pub log_likelihood: f64,
  /// $8 - 2\ell$.
  pub aic: f64,
  /// $4\log n - 2\ell$.
  pub bic: f64,
  /// Number of observations.
  pub nobs: usize,
  /// Refits are counted. From `ν = ⅔` a scan reads 1,282 likelihoods besides, more where it moves
  /// on, a screen 513, and a round refits up to 41 seats, 72 where its climb moves on: 700 a fit.
  pub iterations: usize,
  /// No step of the deviation, the order, the drift's share or the location gains `1e-7`, no
  /// observation read or refitted at is a better `μ` where `ν ≥ ⅔`, and no limit fits as well.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `stopped at the bound of sigma` (a gamma law),
  /// `nu is not identified` (the normal law within `5e-3`), `stopped at the bound of nu` (`ν = 2`)…
  pub message: String,
}

/// Evaluate the Bessel density only once per distinct observation, but accumulate in input
/// order: grouping the sum by multiplicity changes the steps of the simplex.
fn likelihood<'a>(x: &'a [f64], cusps: &'a [f64]) -> impl Fn([f64; 4]) -> f64 + 'a {
  let repeated = (cusps.len() < x.len()).then(|| {
    let order = Array1::from_iter(x.iter().map(|v| {
      cusps
        .binary_search_by(|c| c.nan_last(v))
        .expect("an observed cusp")
    }));
    (order, RefCell::new(Array1::<f64>::zeros(cusps.len())))
  });
  move |[sigma, nu, theta, mu]| {
    let finite = sigma.is_finite() && (1.0 / nu).is_finite() && theta.is_finite() && mu.is_finite();
    if !(sigma > 0.0 && nu > 0.0 && finite) {
      return NO_VALUE;
    }
    let d = SimdVarianceGamma::<f64>::new(sigma, nu, theta, mu);
    let log_pdf = |v| {
      d.pdf(v)
        .expect("SimdVarianceGamma has a closed-form pdf")
        .ln()
    };
    let Some((order, logs)) = &repeated else {
      return negative_log_likelihood(x, log_pdf);
    };
    let mut logs = logs.borrow_mut();
    for (&v, log) in cusps.iter().zip(logs.iter_mut()) {
      *log = log_pdf(v);
      if !log.is_finite() {
        return NO_VALUE;
      }
    }
    order.iter().fold(0.0, |sum, &i| sum - logs[i])
  }
}

fn logistic(v: f64) -> f64 {
  1.0 / (1.0 + (-v).exp())
}

/// `ν` at the logarithm of the order `a = 1/ν − ½`: the density is bounded while `a > 0`.
fn rate(order: f64) -> f64 {
  1.0 / (order.exp() + 0.5)
}

/// `[σ, ν, θ]` at a point of the chart: `ln s` for the law's deviation `s² = σ² + θ²ν`, `ln a`,
/// and the logit of `(1 + r)/2` for `r = θ√ν/s`, whose ends are the gamma laws `σ = 0`.
fn law(p: &[f64]) -> [f64; 3] {
  let (s, nu) = (p[0].exp(), rate(p[1]));
  let (up, down) = (logistic(p[2]), logistic(-p[2]));
  [
    2.0 * s * (up * down).sqrt(),
    nu,
    (up - down) * s / nu.sqrt(),
  ]
}

/// The chart's point of `[σ, ν, θ]`, inside its box.
fn point([sigma, nu, theta]: [f64; 3]) -> Vec<f64> {
  let drift = theta.abs() * nu.sqrt();
  let s = sigma.hypot(drift);
  // `(1 + |r|)/(1 − |r|)` as `((s + |θ|√ν)/σ)²`, which keeps its digits where `|r| → 1`.
  let share = 2.0 * ((s + drift) / sigma).ln().copysign(theta);
  let order = (1.0 / nu - 0.5).ln().clamp(ORDER.0, ORDER.1);
  vec![s.ln(), order, share.clamp(-LOGIT, LOGIT)]
}

/// The chart's coordinates. At the order's far end the share moves the law's skewness, by `2.5e-4`
/// at most: the fit reads that end in closed form as the normal law and declares no limit there.
fn coordinates(sd: f64) -> [Coordinate; 3] {
  [
    Coordinate::log(sd.ln()),
    Coordinate::log_within(ORDER.0, ORDER.1),
    Coordinate::share(LOGIT, 0, 0),
  ]
}

/// The best observation for `μ` by `cost`: outward from the place `near` and from the best of
/// every `⌈n/reach⌉`th one, on from each better one until `reach` are read on both its sides.
pub(super) fn seat(
  cusps: &[f64],
  near: usize,
  reach: usize,
  cost: impl Fn(f64) -> f64,
) -> (f64, f64) {
  let last = cusps.len() - 1;
  let mut costs = vec![None; cusps.len()];
  let mut read = |place: usize| {
    let value = costs[place].get_or_insert_with(|| cost(cusps[place]));
    (*value, place)
  };
  // The lower cost, and the lower place among equals.
  let better = |a: (f64, usize), b: (f64, usize)| {
    if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
      b
    } else {
      a
    }
  };
  let stride = cusps.len().div_ceil(reach);
  let even = (0..=last).step_by(stride).map(&mut read).reduce(better);
  let mut climb = |from: usize| {
    let mut best = read(from);
    let (mut low, mut high) = (from, from);
    loop {
      let (down, up) = (best.1.saturating_sub(reach), (best.1 + reach).min(last));
      if low <= down && up <= high {
        return best;
      }
      let places = (down..low).rev().chain(high + 1..=up);
      best = places.map(&mut read).fold(best, better);
      (low, high) = (low.min(down), high.max(up));
    }
  };
  let from = climb(near.min(last));
  let best = even.map_or(from, |even| better(from, climb(even.1)));
  (best.0, cusps[best.1])
}

fn compare_with_normal(
  sample: &Sample,
  mut natural: [f64; 4],
  mut stop: Stop,
  cost: impl Fn([f64; 4]) -> f64,
) -> ([f64; 4], Stop) {
  let (x, mean) = (&sample.x, sample.mean);
  let floats = mean + first_step(sample.sd) != mean;
  // The order's far end is the normal law of the sample's mean and deviation: it is read as that
  // law, and where it is as good, or the fit rests there, it is the answer.
  let count = x.len() as f64;
  let rest = x.iter().map(|v| v - mean).sum::<f64>() / count;
  let square = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
  let spread = (square - rest * rest).sqrt();
  let normal = count * (spread.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln() + 0.5);
  let here = cost(natural);
  let far = rests(ORDER.1 - (1.0 / natural[1] - 0.5).ln(), 0.0, 1.0);
  let open = matches!(stop, Stop::Converged | Stop::NotStationary | Stop::Edge);
  if far || normal <= here {
    // No drift, but what the mean's double leaves of the mean where `μ` is held on a double.
    let drift = if floats { 0.0 } else { rest };
    (natural, stop) = ([spread, rate(ORDER.1), drift, mean], Stop::Unidentified(1));
  } else if open && normal <= here + AT_LIMIT {
    stop = Stop::Unidentified(1);
  }
  (natural, stop)
}

/// Variance-gamma maximum likelihood of `data` at unit scale; `Err` below 10 observations, on a
/// non-finite one, a constant sample or an estimate past the double range.
pub fn fit_variance_gamma<T: FloatExt>(
  data: ArrayView1<T>,
) -> Result<VarianceGammaFit, StatsError> {
  let sample = sample(data, 10)?;
  let (n, sd, unit) = (sample.x.len(), sample.sd, sample.unit);
  let mut cusps = sample.x.clone();
  cusps.sort_by(|a, b| a.nan_last(b));
  cusps.dedup();
  let cost = likelihood(&sample.x, &cusps);
  let (natural, stop, iterations, capped) = search::optimise(&sample, &cusps, &cost);
  let (natural, stop) = compare_with_normal(&sample, natural, stop, &cost);
  let stop = stop.after(capped);
  let log_likelihood = -cost(natural);
  let nll = |p: &[f64]| cost([p[0], p[1], p[2], p[3]]);
  let covariance = information_inverse(&nll, &natural, &[natural[0], natural[1], sd, sd]);
  let fit = fit_in_data_units(natural, &covariance, log_likelihood, n, unit, [1, 0, 1, 1])?;
  let [sigma, nu, theta, mu] = fit.params;
  Ok(VarianceGammaFit {
    sigma,
    nu,
    theta,
    mu,
    std_errors: fit.std_errors,
    covariance: fit.covariance,
    log_likelihood: fit.log_likelihood,
    aic: 8.0 - 2.0 * fit.log_likelihood,
    bic: 4.0 * (n as f64).ln() - 2.0 * fit.log_likelihood,
    nobs: n,
    iterations,
    converged: stop.converged(),
    message: stop.message(&["sigma", "nu", "theta", "mu"]),
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn repeated_observations_keep_the_input_order_across_invalid_trials() {
    let x = [0.9, -0.0, 1.5, -0.5, 0.9, 0.0, 0.9, -0.5, 1.5, 0.9];
    let cost = likelihood(&x, &[-0.5, 0.0, 0.9, 1.5]);
    for params in [
      [0.25, 0.3, -0.15, 0.9],
      [0.25, 2.0, -0.15, 0.0],
      [0.125, 0.45, 0.1, 0.0],
      [0.25, 0.3, -0.15, 0.9],
    ] {
      let [sigma, nu, theta, mu] = params;
      let d = SimdVarianceGamma::<f64>::new(sigma, nu, theta, mu);
      let expected = negative_log_likelihood(&x, |v| d.pdf(v).unwrap().ln());
      assert_eq!(cost(params).to_bits(), expected.to_bits());
    }
  }

  #[test]
  fn a_near_normal_fit_keeps_its_parameters_and_any_established_bound() {
    let sample = sample(ndarray::array![-1.0, 1.0].view(), 2).unwrap();
    let natural = [0.8, 0.3, -0.5, 0.5];
    let normal = 1.0 + (2.0 * std::f64::consts::PI).ln();
    let cost = |_| normal - AT_LIMIT / 2.0;
    let (params, stop) = compare_with_normal(&sample, natural, Stop::Converged, cost);
    assert_eq!(params, natural);
    assert!(matches!(stop, Stop::Unidentified(1)));
    let (params, stop) = compare_with_normal(&sample, natural, Stop::bound(0), cost);
    assert_eq!(params, natural);
    assert!(matches!(stop, Stop::Bound(indices) if indices == [0]));
  }
}
