//! Variance-gamma maximum likelihood through the Bessel-form density, searched in the law's
//! deviation, its order `1/ν − ½`, its drift's share of the variance and its mean.

use std::iter::successors;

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
use crate::optim::certificate::first_step;
use crate::optim::certificate::rests;
use crate::optim::search::AT_LIMIT;
use crate::optim::search::Coordinate;
use crate::optim::search::LOGIT;
use crate::optim::search::NO_VALUE;
use crate::optim::search::approach;
use crate::optim::search::by_differences;
use crate::optim::search::descend;
use crate::optim::search::minimise;
use crate::traits::FloatExt;
use crate::traits::RealExt;

/// Searches after the first stage at most, then as many rounds of refits and a fifth read only to
/// word a fit with a move left: a bound its last search named, or else `not stationary`.
const ROUNDS: usize = 4;

/// The order's logarithm within `ln(1/√ε)` of zero: below, `ν` is `2` to the rounding of the order
/// it gives; above, the law's skewness is within `2√ν = 2.5e-4` of the normal's, its kurtosis `6ν`.
const ORDER: (f64, f64) = (-18.0, 18.0);

/// Observations a scan for `μ` reads on each side of the best one with the law held, and at most
/// as many evenly through the sample first: up to 1,282 likelihoods where neither climb moves.
const REACH: usize = 256;

/// Seats either side of the lowest whose law a round of refits reads, four times as many in all
/// at most; the seats four and sixteen times as far from the first are read besides.
const REFITS: usize = 16;

/// `ν` from which the density is not twice differentiable at `μ`, its power `2/ν − 1` there at
/// most two: the likelihood's curvature in `μ` has no bound at an observation.
const ROUGH: f64 = 2.0 / 3.0;

/// The logarithm of the location's distance past the sample's end, in deviations, within
/// `ln(1/ε)` of zero: below, `μ` is that end to the spacing of the doubles.
const DISTANCE: f64 = 36.0;

/// What a search holds the law's location by: the law's mean, a double, or the logarithm of its
/// distance past the sample's end, where a step of `μ` in deviations crosses the edge of the law.
#[derive(Clone, Copy, PartialEq)]
enum Location {
  Mean,
  Seated,
  Beyond,
}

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
  /// on, and a round refits the law at up to 37 seats, 68 where its climb moves on: 340 a fit.
  pub iterations: usize,
  /// No step of the deviation, the order, the drift's share or the location gains `1e-7`, no
  /// observation read or refitted at is a better `μ` where `ν ≥ ⅔`, and no limit fits as well.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `stopped at the bound of sigma` (a gamma law),
  /// `nu is not identified` (the normal law within `5e-3`), `stopped at the bound of nu` (`ν = 2`)…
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

/// The place of the lowest refit beside `centre`, each seat's read once by `refit` from its inner
/// neighbour's: on from each lower one until `reach` are read on both its sides, or `most` here.
pub(super) fn climb<L>(
  read: &mut [Option<(f64, L)>],
  centre: usize,
  (reach, most): (usize, usize),
  mut refit: impl FnMut(usize, Option<(usize, &L)>) -> (f64, L),
) -> usize {
  let last = read.len() - 1;
  let (mut best, mut left) = (centre, most);
  loop {
    let (down, up) = (best.saturating_sub(reach), (best + reach).min(last));
    let below = (down..best).rev().map(|place| (place, place + 1));
    let above = (best + 1..=up).map(|place| (place, place - 1));
    for (place, inner) in [(best, best)].into_iter().chain(below).chain(above) {
      if read[place].is_some() {
        continue;
      }
      if left == 0 {
        break;
      }
      let fitted = refit(place, read[inner].as_ref().map(|(_, law)| (inner, law)));
      read[place] = Some(fitted);
      left -= 1;
    }
    let cost = |place: usize| {
      read[place]
        .as_ref()
        .map_or(f64::INFINITY, |(cost, _)| *cost)
    };
    let next = (down..=up).fold(
      best,
      |low, place| if cost(place) < cost(low) { place } else { low },
    );
    if next == best || left == 0 {
      return next;
    }
    best = next;
  }
}

/// One round of refits: the place of the lowest among the seats a climb from `nearest` reads,
/// `reach` either side and `most` in all, and the two `4^k reach ≤ far` places off for `k ≥ 1`.
fn refit_round<L>(
  read: &mut [Option<(f64, L)>],
  nearest: usize,
  (reach, most, far): (usize, usize, usize),
  mut refit: impl FnMut(usize, Option<(usize, &L)>) -> (f64, L),
) -> usize {
  let strides = successors(Some(4 * reach), |step| Some(4 * step));
  let rungs = strides.take_while(|step| *step <= far).flat_map(|step| {
    let above = Some(nearest + step).filter(|place| *place < read.len());
    [nearest.checked_sub(step), above]
  });
  let rungs = rungs.flatten().collect::<Vec<_>>();
  for place in &rungs {
    if read[*place].is_none() {
      read[*place] = Some(refit(*place, None));
    }
  }
  let best = climb(read, nearest, (reach, most), &mut refit);
  let low = |place: usize| read[place].as_ref().map_or(NO_VALUE, |(low, _)| *low);
  let lower = |a: usize, b: usize| if low(b) < low(a) { b } else { a };
  rungs.into_iter().fold(best, lower)
}

/// Variance-gamma maximum likelihood of `data` at unit scale; `Err` below 10 observations, on a
/// non-finite one, a constant sample or an estimate past the double range.
pub fn fit_variance_gamma<T: FloatExt>(
  data: ArrayView1<T>,
) -> Result<VarianceGammaFit, StatsError> {
  let Sample { x, mean, sd, unit } = sample(data, 10)?;
  let n = x.len();
  let cost = |natural: [f64; 4]| log_density(&x, natural);
  // The chart's fourth coordinate is the law's mean `μ + θ`, in spreads from the sample's.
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
  let [s, a, r] = coordinates(sd);
  let past = [s, a, r, Coordinate::log_within(-DISTANCE, DISTANCE)];
  let mut cusps = x.clone();
  cusps.sort_by(|a, b| a.nan_last(b));
  cusps.dedup();
  let ends = (cusps[0], cusps[cusps.len() - 1]);
  // Where a first step of the mean is no other double, `μ` is held on one in every search.
  let floats = mean + first_step(sd) != mean;
  let mut natural = placed(&stage);
  // The first stage's starts in the held chart: where a seat's refit has no law to begin from.
  let cold = centre.iter().chain(&face).map(|start| start[..3].to_vec());
  let cold = cold.collect::<Vec<_>>();
  // Each seat's refit that a round has read, its cost and its law: a seat is refitted once a fit.
  let mut read = vec![None::<(f64, [f64; 3])>; cusps.len()];
  // The last search's stop, and what it held the location by.
  let (mut stop, mut last) = (None, None::<Location>);
  // The searches as they end with the law held for a scan, then on from there with the seats
  // compared by the law refitted at each: no round moves but to a lower point.
  for refits in [false, true] {
    let mut began = !refits;
    for round in 0..=ROUNDS {
      let here = cost(natural);
      let [sigma, nu, theta, mu] = natural;
      let seated = last == Some(Location::Seated);
      // A step of the order moves the law's mean by `θ/2` at a held `μ`, and `μ` by as much at a
      // held mean: the mean's chart is searched first, and from `ROUGH` the location's own after.
      let location = if floats && (nu < ROUGH || (nu < 1.0 && last.is_none())) {
        Location::Mean
      } else if floats && nu < 1.0 && (mu < ends.0 || mu > ends.1) {
        Location::Beyond
      } else {
        Location::Seated
      };
      let searched = last == Some(location);
      // From `ROUGH`, a point its search held on a double or left past the sample's end.
      let refitted = refits && searched && location != Location::Mean && nu >= ROUGH;
      // A point that stays where its search held the location has that search's verdict, and
      // the refits begin from no other point than one they read.
      if !refitted && ((searched && !seated) || !began) {
        break;
      }
      // `μ` moves at the law's mean: the drift takes up what the location gives.
      let moved = |to: f64| [sigma, nu, theta + (mu - to), to];
      // An observation is taken from a held `μ` where it is lower by the bar, and before that
      // where it is lower at all or, from `ν = 1`, the maximum in `μ` being on one, within the bar.
      let slack = match (seated, nu < 1.0) {
        (true, _) => -bar(here, n),
        (false, true) => 0.0,
        (false, false) => bar(here, n),
      };
      // Where the maximum in `μ` can be on an observation, the best of those the scan reads.
      let near = cusps.partition_point(|v| *v < mu);
      let peak = || {
        let (low, at) = seat(&cusps, near, REACH, |v| cost(moved(v)));
        (low < here + slack).then_some(at)
      };
      let below = near.saturating_sub(1);
      let nearer = near == cusps.len() || mu - cusps[below] <= cusps[near] - mu;
      let nearest = if nearer { below } else { near };
      // The size the likelihood varies on along `μ` beside a refitted point, in deviations: the
      // spacing of the observations there. Before the refits it is the deviation, as under `ROUGH`.
      let (lower, upper) = (nearest.saturating_sub(1), nearest + 1);
      let spacing = 0.5 * (cusps[upper.min(cusps.len() - 1)] - cusps[lower]) / sd;
      let along = |u: &[f64]| Some(cost(moved(mu + sd * u[0]))).filter(|c| *c < NO_VALUE);
      let axis = [Axis {
        low: f64::NEG_INFINITY,
        high: f64::INFINITY,
        scale: if refitted { spacing } else { 1.0 },
      }];
      let stepped = || {
        let read = beside(along, &[0.0], &axis, n);
        (read.gain > read.bar()).then(|| mu + sd * read.best[0])
      };
      // The lowest refit of a round, a climbed seat's from its inner neighbour's refit and
      // another's from the law in hand.
      let lowest = refitted.then(|| {
        let mut steps = 0;
        let mut fit = |place: usize, from: Option<(usize, &[f64; 3])>| {
          let [sigma, nu, theta, mu] = from.map_or(natural, |(inner, law)| {
            [law[0], law[1], law[2], cusps[inner]]
          });
          let to = cusps[place];
          let profile = |q: &[f64]| {
            let [sigma, nu, theta] = law(q);
            cost([sigma, nu, theta, to])
          };
          // Where the law has no value at the seat, the first stage's best start.
          let warm = point([sigma, nu, theta + (mu - to)]);
          let starts = if profile(&warm) < NO_VALUE {
            vec![warm]
          } else {
            cold.clone()
          };
          let (at, taken, _) = approach(profile, by_differences, &starts, &held);
          steps += taken;
          let [sigma, nu, theta] = law(&at);
          (cost([sigma, nu, theta, to]), [sigma, nu, theta])
        };
        if cusps[nearest] == mu {
          read[nearest] = Some((here, [sigma, nu, theta]));
        }
        let place = refit_round(&mut read, nearest, (REFITS, 4 * REFITS, REACH), &mut fit);
        let (low, fitted) = read[place].expect("a seat read");
        (low, cusps[place], fitted, steps)
      });
      // The location a search holds next, the law it starts from, and whether it frees the
      // location: under `ν = 1` the likelihood is differentiable in it beside a refitted point.
      let to = match (location, lowest) {
        (_, Some((low, at, fitted, steps))) => {
          iterations += steps;
          if low < here - bar(here, n) {
            Some((at, fitted, false))
          } else if let Some(to) = (location == Location::Seated).then(stepped).flatten() {
            let [sigma, nu, drift, _] = moved(to);
            Some((to, [sigma, nu, drift], floats && nu < 1.0))
          } else {
            break;
          }
        }
        (Location::Seated, None) => {
          let to = match (nu >= ROUGH).then(peak).flatten() {
            Some(to) => to,
            None if !seated => mu,
            None => match stepped() {
              Some(to) => to,
              None => break,
            },
          };
          let [sigma, nu, drift, _] = moved(to);
          Some((to, [sigma, nu, drift], false))
        }
        _ => None,
      };
      // Out of searches with a move left: a bound the last search named keeps its word.
      if round == ROUNDS {
        if !matches!(stop, Some(Stop::Bound(_))) {
          stop = Some(Stop::NotStationary);
        }
        break;
      }
      let found = if let Some((to, from, true)) = to {
        let mut start = point(from);
        start.push((to + from[2] - mean) / sd);
        let [s, a, r] = coordinates(sd);
        let freed = [s, a, r, Coordinate::location(start[3], spacing)];
        let start = [start];
        let found = minimise(joint, by_differences, &[&start], &[], &freed, &[], n);
        natural = placed(&found.at);
        found
      } else if let Some((to, from, _)) = to {
        let start = [point(from)];
        let profile = |q: &[f64]| {
          let [sigma, nu, theta] = law(q);
          cost([sigma, nu, theta, to])
        };
        let found = minimise(profile, by_differences, &[&start], &[], &held, &[], n);
        let [sigma, nu, theta] = law(&found.at);
        natural = [sigma, nu, theta, to];
        found
      } else if location == Location::Beyond {
        let (end, side) = if mu < ends.0 {
          (ends.0, -1.0)
        } else {
          (ends.1, 1.0)
        };
        let outside = |q: &[f64]| {
          let [sigma, nu, theta] = law(q);
          cost([sigma, nu, theta, end + side * sd * q[3].exp()])
        };
        let mut start = point([sigma, nu, theta]);
        start.push(((mu - end).abs() / sd).ln().clamp(-DISTANCE, DISTANCE));
        let start = [start];
        let found = minimise(outside, by_differences, &[&start], &[], &past, &[], n);
        let [sigma, nu, theta] = law(&found.at);
        // Within a first step of the distance's low end the location is the end itself.
        let to = if rests(found.at[3] + DISTANCE, 0.0, 1.0) {
          end
        } else {
          end + side * sd * found.at[3].exp()
        };
        natural = [sigma, nu, theta, to];
        found
      } else {
        let mut start = point([sigma, nu, theta]);
        start.push((mu + theta - mean) / sd);
        let start = [start];
        let found = minimise(joint, by_differences, &[&start], &[], &chart, &[], n);
        natural = placed(&found.at);
        found
      };
      iterations += found.iterations;
      began = true;
      let by = if to.is_some() {
        Location::Seated
      } else {
        location
      };
      (stop, last) = (Some(found.stop), Some(by));
    }
  }
  let mut stop = stop.expect("a search follows the first stage");
  // The order's far end is the normal law of the sample's mean and deviation: it is read as that
  // law, and where it is as good, or the fit rests there, it is the answer.
  let count = n as f64;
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
  let stop = stop.after(capped);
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
