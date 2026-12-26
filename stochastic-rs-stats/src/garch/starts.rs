//! Where a fit's descents begin: the variance-targeted groups, and the starts beside them that
//! cover the region.

use stochastic_rs_distributions::qmc::SobolSeq;

use super::GarchKind;
use super::GarchSpec;
use super::MeanSpec;
use super::transform::chart_of;
use super::transform::dimension;
use super::transform::to_unconstrained;

/// Sobol's first three points put every coordinate of a cube at ½, ¾ and ¼.
const COVER: usize = 3;

/// Starts beside the groups that cover the region: Sobol's first points of the unit cube of the
/// totals and their splits.
pub(super) fn cover(spec: &GarchSpec, mean: f64, backcast: f64) -> Vec<Vec<f64>> {
  if spec.q == 0 {
    return Vec::new();
  }
  let cube = SobolSeq::new(dimension(spec)).sample::<f64>(COVER);
  let starts = cube.rows().into_iter().filter_map(|place| {
    let weights = covered(spec, &place.to_vec());
    targeted(spec, mean, backcast, &weights)
  });
  starts.collect()
}

/// A total and its parts from `u.len()` cube coordinates: the first is the total, and the rest
/// split it uniformly over the simplex of its shares.
fn split_total(u: &[f64]) -> Vec<f64> {
  let Some((total, splits)) = u.split_first() else {
    return Vec::new();
  };
  let m = splits.len() + 1;
  let (mut shares, mut rest) = (Vec::with_capacity(m), 1.0);
  for (k, split) in splits.iter().enumerate() {
    let share = rest * (1.0 - (1.0 - split).powf(1.0 / (m - 1 - k) as f64));
    shares.push(share);
    rest -= share;
  }
  shares.push(rest);
  shares.iter().map(|share| total * share).collect()
}

/// The weights at a point of the unit cube: the persistence and its split; for EGARCH a news
/// total up to one and its split, then `Σβ` and its split over the lags the ordered steps add to.
fn covered(spec: &GarchSpec, u: &[f64]) -> Vec<f64> {
  let p = spec.p;
  if spec.kind == GarchKind::Egarch {
    let steps = split_total(&u[2 * p..]).into_iter().enumerate();
    let steps = steps.map(|(k, share)| share / (k + 1) as f64);
    split_total(&u[..2 * p]).into_iter().chain(steps).collect()
  } else {
    let halves = if spec.has_gamma() { 2 * p } else { 0 };
    let shares = split_total(u).into_iter().enumerate();
    let weight = |(k, share): (usize, f64)| if k < halves { 2.0 * share } else { share };
    shares.map(weight).collect()
  }
}

/// The chart's point of `weights` at the sample mean and the variance-targeted level.
fn targeted(spec: &GarchSpec, mean: f64, backcast: f64, weights: &[f64]) -> Option<Vec<f64>> {
  let p = spec.p;
  let mut level = Vec::with_capacity(2);
  if spec.mean == MeanSpec::Constant {
    level.push(mean);
  }
  if spec.kind == GarchKind::Egarch {
    let steps = weights[2 * p..].iter().enumerate();
    let persistence = steps.map(|(k, v)| v * (k + 1) as f64).sum::<f64>();
    level.push((1.0 - persistence) * backcast.ln());
  } else {
    let halves = if spec.has_gamma() { 2 * p } else { 0 };
    let shares = weights.iter().enumerate();
    let shares = shares.map(|(k, w)| if k < halves { 0.5 * w } else { *w });
    level.push((backcast * (1.0 - shares.sum::<f64>())).ln());
  }
  chart_of(spec, &level, weights)
}

/// The share of a kind's total that one lag carries in the groups that vary the lags.
const CARRIED: f64 = 0.9;

/// How a group spreads `α`'s total and `β`'s over their lags: evenly (EGARCH's `β` by halves),
/// then, for a kind with more than one lag, each of its weights carrying `CARRIED` in turn.
fn spreads(spec: &GarchSpec) -> Vec<[Vec<f64>; 2]> {
  let egarch = spec.kind == GarchKind::Egarch;
  let halving = if egarch { 0.5_f64 } else { 1.0 };
  let even = [
    vec![1.0; spec.p],
    (0..spec.q).map(|k| halving.powi(k as i32)).collect(),
  ];
  let carried = |lags: usize, by: usize| {
    let rest = (1.0 - CARRIED) / (lags - 1) as f64;
    let share = |k: usize| if k == by { CARRIED } else { rest };
    (0..lags).map(share).collect::<Vec<_>>()
  };
  // EGARCH's weights are `β_k − β_{k+1}` and `β_q`: weight `k` adds its share to `k` lags alike.
  let ordered = |shares: Vec<f64>| {
    let lag = |j: usize| (j..shares.len()).map(|k| shares[k] / (k + 1) as f64);
    (0..shares.len()).map(|j| lag(j).sum()).collect()
  };
  let mut spreads = vec![even.clone()];
  if spec.p > 1 {
    spreads.extend((0..spec.p).map(|by| [carried(spec.p, by), even[1].clone()]));
  }
  if spec.q > 1 {
    let carried = (0..spec.q).map(|by| carried(spec.q, by));
    let carried = carried.map(|shares| if egarch { ordered(shares) } else { shares });
    spreads.extend(carried.map(|beta| [even[0].clone(), beta]));
  }
  spreads
}

/// Variance-targeted starts in unconstrained coordinates, one group to a spread over the lags
/// and a persistence level.
pub(super) fn starts(spec: &GarchSpec, mean: f64, backcast: f64) -> Vec<Vec<Vec<f64>>> {
  const PERSISTENCE: [f64; 4] = [0.80, 0.90, 0.95, 0.98];
  const LEVEL_SHOCK: [f64; 4] = [0.03, 0.08, 0.15, 0.25];
  const LOG_SHOCK: [f64; 3] = [0.05, 0.15, 0.30];
  const ARCH_ONLY: [f64; 4] = [0.10, 0.30, 0.50, 0.80];
  let level = |shocks: &[f64], start: &dyn Fn(f64) -> Vec<f64>| {
    let thetas = shocks.iter().map(|&a| to_unconstrained(spec, &start(a)));
    thetas.collect::<Vec<_>>()
  };
  let log_backcast = backcast.ln();
  let levels = |shocks: &[f64], start: &dyn Fn(f64, f64) -> Vec<f64>| {
    let groups = PERSISTENCE.iter().map(|&s| level(shocks, &|a| start(a, s)));
    groups.collect::<Vec<_>>()
  };
  let groups = |lags: [Vec<f64>; 2]| {
    let natural =
      |omega: f64, alpha: f64, beta: f64| natural_start(spec, [mean, omega, alpha, beta], &lags);
    match (spec.kind, spec.q) {
      (GarchKind::Egarch, 0) => vec![level(&LOG_SHOCK, &|a| natural(log_backcast, a, 0.0))],
      (GarchKind::Egarch, _) => levels(&LOG_SHOCK, &|a, s| natural((1.0 - s) * log_backcast, a, s)),
      (_, 0) => vec![level(&ARCH_ONLY, &|a| {
        natural(backcast * (1.0 - a), a, 0.0)
      })],
      _ => levels(&LEVEL_SHOCK, &|a, s| {
        natural(backcast * (1.0 - s), a, s - a)
      }),
    }
  };
  spreads(spec).into_iter().flat_map(groups).collect()
}

/// The natural start at `[μ, ω, Σα, Σβ]`, each total spread over its lags by the shares of
/// `lags`, and every $\gamma_i$ zero.
fn natural_start(
  spec: &GarchSpec,
  [mean, omega, alpha, beta]: [f64; 4],
  lags: &[Vec<f64>; 2],
) -> Vec<f64> {
  let over = |total: f64, shares: &[f64]| {
    let sum = shares.iter().sum::<f64>();
    let parts = shares.iter().map(|share| total * share / sum);
    parts.collect::<Vec<_>>()
  };
  let mut v = Vec::with_capacity(spec.n_params());
  if spec.mean == MeanSpec::Constant {
    v.push(mean);
  }
  v.push(omega);
  v.extend(over(alpha, &lags[0]));
  if spec.has_gamma() {
    v.extend(std::iter::repeat_n(0.0, spec.p));
  }
  v.extend(over(beta, &lags[1]));
  v
}
