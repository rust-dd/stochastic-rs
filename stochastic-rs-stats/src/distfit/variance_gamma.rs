//! Variance-gamma maximum likelihood through the Bessel-form density, searched in the law's
//! deviation, its order `1/ν − ½` and its drift's share of the variance, with `μ` held on a double.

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
use crate::optim::certificate::Axis;
use crate::optim::certificate::Stop;
use crate::optim::certificate::bar;
use crate::optim::certificate::beside;
use crate::optim::costed_start;
use crate::optim::search::Coordinate;
use crate::optim::search::LOGIT;
use crate::optim::search::NO_VALUE;
use crate::optim::search::by_differences;
use crate::optim::search::descend;
use crate::optim::search::minimise;
use crate::traits::FloatExt;
use crate::traits::RealExt;

/// Searches with `μ` held at most: each after the first holds it on a point that is lower.
const ROUNDS: usize = 4;

/// The order's logarithm within `ln(1/√ε)` of zero: below, `ν` is `2` to the rounding of the order
/// it gives; above, `|θ|` reaches `e⁹` deviations and the law is normal to that of a likelihood.
const ORDER: (f64, f64) = (-18.0, 18.0);

/// Variance-gamma maximum-likelihood fit.
#[derive(Debug, Clone)]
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
  /// Maximised log-likelihood.
  pub log_likelihood: f64,
  /// $8 - 2\ell$.
  pub aic: f64,
  /// $4\log n - 2\ell$.
  pub bic: f64,
  /// Number of observations.
  pub nobs: usize,
  /// Iterations of the simplexes and of every L-BFGS polish and refit at a limit.
  pub iterations: usize,
  /// No step of the deviation, the order, the drift's share or `μ` at the law's mean gains `1e-7`,
  /// no observation is a better `μ` where `ν ≥ 1`, and no limit of the family fits as well.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `stopped at the bound of sigma` (a gamma law),
  /// `nu is not identified` (the normal law fits as well), `stopped at the bound of nu` (`ν = 2`)…
  pub message: String,
}

fn log_density(x: &[f64], [sigma, nu, theta, mu]: [f64; 4]) -> f64 {
  let finite = sigma.is_finite() && (1.0 / nu).is_finite() && theta.is_finite() && mu.is_finite();
  if !(sigma > 0.0 && nu > 0.0 && finite) {
    return NO_VALUE;
  }
  let d = SimdVarianceGamma::<f64>::new(sigma, nu, theta, mu);
  negative_log_likelihood(x, |v| {
    d.pdf(v)
      .expect("SimdVarianceGamma has a closed-form pdf")
      .ln()
  })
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

/// The chart's coordinates: the order's far end is the normal law, which `ν` does not tell from
/// its neighbours; its near end and the deviation's are their own bounds.
fn coordinates(sd: f64) -> [Coordinate; 3] {
  [
    Coordinate::log(sd.ln()),
    Coordinate::log_within(ORDER.0, ORDER.1).diverging(1),
    Coordinate::share(LOGIT, 0, 0),
  ]
}

/// Variance-gamma maximum likelihood of `data` at unit scale; `Err` below 10 observations, on a
/// non-finite one, a constant sample or an estimate past the double range.
pub fn fit_variance_gamma<T: FloatExt>(
  data: ArrayView1<T>,
) -> Result<VarianceGammaFit, StatsError> {
  let Sample { x, mean, sd, unit } = sample(data, 10)?;
  let n = x.len();
  let cost = |natural: [f64; 4]| log_density(&x, natural);
  // The joint stage adds the law's mean `μ + θ`, in spreads from the sample's.
  let placed = |p: &[f64]| {
    let [sigma, nu, theta] = law(p);
    [sigma, nu, theta, mean + sd * p[3] - theta]
  };
  let joint = |p: &[f64]| cost(placed(p));
  let mut centre = Vec::new();
  for nu0 in [0.3_f64, 1.0] {
    for share0 in [-0.2_f64, 0.0, 0.2] {
      let order = (1.0 / nu0 - 0.5).ln();
      centre.push(vec![sd.ln(), order, 2.0 * share0.atanh(), 0.0]);
    }
  }
  // Starts beside the gamma law of the sample's skewness, `2√ν`.
  let skew = x.iter().map(|v| ((v - mean) / sd).powi(3)).sum::<f64>() / n as f64;
  let order = (4.0 / (skew * skew) - 0.5).max(1.0).ln().min(0.5 * ORDER.1);
  let face = [0.9_f64, 0.99, 0.999]
    .map(|share| vec![sd.ln(), order, 2.0 * share.atanh().copysign(skew), 0.0]);
  let [s, a, r] = coordinates(sd);
  let chart = [s, a, r, Coordinate::location(0.0, 1.0)];
  let (mut stage, mut iterations, mut capped) = descend(joint, by_differences, &centre, &chart);
  let (other, steps, cap) = descend(joint, by_differences, &face, &chart);
  iterations += steps;
  let low = joint(&stage);
  if joint(&other) < low - bar(low, n) {
    (stage, capped) = (other, cap);
  }
  let held = coordinates(sd);
  let mut cusps = x.clone();
  cusps.sort_by(|a, b| a.nan_last(b));
  cusps.dedup();
  let mut natural = placed(&stage);
  let mut stop = None;
  for round in 0..=ROUNDS {
    let here = cost(natural);
    let [sigma, nu, theta, mu] = natural;
    // `μ` moves at the law's mean: the drift takes up what the location gives.
    let moved = |to: f64| [sigma, nu, theta + (mu - to), to];
    // Where each observation is a peak in `μ`, the best of them.
    let peak = (nu >= 1.0)
      .then(|| costed_start(cusps.iter().map(|v| [*v]), |v| cost(moved(v[0]))))
      .flatten();
    let slack = if stop.is_none() {
      bar(here, n)
    } else {
      -bar(here, n)
    };
    let peak = peak
      .filter(|(low, _)| *low < here + slack)
      .map(|(_, at)| at[0]);
    let along = |u: &[f64]| Some(cost(moved(mu + sd * u[0]))).filter(|c| *c < NO_VALUE);
    let axis = [Axis {
      low: f64::NEG_INFINITY,
      high: f64::INFINITY,
      scale: 1.0,
    }];
    let stepped = || {
      let read = beside(along, &[0.0], &axis, n);
      (read.gain > read.bar()).then(|| mu + sd * read.best[0])
    };
    let to = match peak {
      Some(to) => to,
      None if stop.is_none() => mu,
      None => match stepped() {
        Some(to) => to,
        None => break,
      },
    };
    if round == ROUNDS {
      stop = Some(Stop::NotStationary);
      break;
    }
    let [_, _, drift, _] = moved(to);
    let start = [point([sigma, nu, drift])];
    let profile = |q: &[f64]| {
      let [sigma, nu, theta] = law(q);
      cost([sigma, nu, theta, to])
    };
    let found = minimise(profile, by_differences, &[&start], &[], &held, &[], n);
    let [sigma, nu, theta] = law(&found.at);
    natural = [sigma, nu, theta, to];
    iterations += found.iterations;
    stop = Some(found.stop);
  }
  let stop = stop
    .expect("a search follows the first stage")
    .after(capped);
  let log_likelihood = -cost(natural);
  let nll = |p: &[f64]| log_density(&x, [p[0], p[1], p[2], p[3]]);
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
