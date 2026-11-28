//! Bijection from unconstrained coordinates onto each kind's region, which no step can leave.
//!
//! $$
//! \begin{aligned}
//! \text{GARCH}:&\quad \omega = e^{\theta_\omega},\quad s = \sigma(\theta_s) \in (0, 1),\quad
//! \alpha_i = s w_i,\quad \beta_j = s w_{p+j},\\
//! \text{GJR}:&\quad \alpha_i = 2 s w_i,\quad \alpha_i + \gamma_i = 2 s w_{p+i},\quad
//! \beta_j = s w_{2p+j},\quad \sum\alpha_i + \tfrac12\sum\gamma_i + \sum\beta_j = s,\\
//! \text{EGARCH}:&\quad \alpha_i \pm \gamma_i = e^{\theta_a} v_{2i - 1},\ e^{\theta_a} v_{2i},\quad
//! \sum\beta_j = \sigma(\theta_s),\quad \beta_{j+1} = \beta_j\,\sigma(\theta_j),
//! \end{aligned}
//! $$
//!
//! `w` and `v` are sticks: each logit is the share a weight takes of what the earlier ones leave,
//! the first weight keeping the rest. `μ` and EGARCH's `ω` are free.
//! EGARCH(1,1)'s region is Straumann & Mikosch's (2006, Example 3.8); above it the crate's own.

use stochastic_rs_distributions::qmc::SobolSeq;

use super::GarchKind;
use super::GarchSpec;
use super::MeanSpec;
use crate::optim::certificate::Axis;
use crate::optim::search::Coordinate;
use crate::optim::search::LOGIT;
use crate::optim::search::Parameter;
use crate::traits::RealExt;

fn sigmoid(x: f64) -> f64 {
  1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
  (p / (1.0 - p)).ln()
}

/// Softmax over `logits.len() + 1` slots, the first logit pinned at zero: a stick's one break.
fn softmax(logits: &[f64]) -> Vec<f64> {
  let max = f64::max_or_nan_fold(std::iter::once(0.0).chain(logits.iter().copied()));
  let mut w: Vec<f64> = std::iter::once(0.0)
    .chain(logits.iter().copied())
    .map(|l| (l - max).exp())
    .collect();
  let sum: f64 = w.iter().sum();
  for x in &mut w {
    *x /= sum;
  }
  w
}

/// A stick broken by `logits`: weight `k` takes the share `σ(l_k)` of what the earlier ones leave,
/// and the first keeps the rest. One weight vanishes alone at an end of one logit.
fn stick(logits: &[f64]) -> Vec<f64> {
  let mut weights = vec![1.0];
  for logit in logits {
    let split = softmax(&[*logit]);
    weights.push(weights[0] * split[1]);
    weights[0] *= split[0];
  }
  weights
}

/// The logits that break a stick into positive `weights`.
fn breaks(weights: &[f64]) -> Vec<f64> {
  let rest = |k: usize| weights[k + 1..].iter().fold(weights[0], |sum, w| sum + w);
  (1..weights.len())
    .map(|k| (weights[k] / rest(k)).ln())
    .collect()
}

/// Unconstrained coordinates → natural parameters.
pub(super) fn to_natural(spec: &GarchSpec, theta: &[f64]) -> Vec<f64> {
  let mut out = Vec::with_capacity(theta.len());
  let mut i = 0;
  if spec.mean == MeanSpec::Constant {
    out.push(theta[0]);
    i = 1;
  }
  let (p, q) = (spec.p, spec.q);
  match spec.kind {
    GarchKind::Garch => {
      out.push(theta[i].exp());
      let s = sigmoid(theta[i + 1]);
      let w = stick(&theta[i + 2..i + 1 + p + q]);
      out.extend(w.iter().map(|x| s * x));
    }
    GarchKind::GjrGarch => {
      out.push(theta[i].exp());
      let s = sigmoid(theta[i + 1]);
      let w = stick(&theta[i + 2..i + 1 + 2 * p + q]);
      out.extend((0..p).map(|k| 2.0 * s * w[k]));
      out.extend((0..p).map(|k| 2.0 * s * w[p + k] - 2.0 * s * w[k]));
      out.extend((0..q).map(|k| s * w[2 * p + k]));
    }
    GarchKind::Egarch => {
      out.push(theta[i]);
      let total = theta[i + 1].exp();
      let w = stick(&theta[i + 2..i + 1 + 2 * p]);
      out.extend((0..p).map(|k| 0.5 * total * (w[2 * k] + w[2 * k + 1])));
      out.extend((0..p).map(|k| 0.5 * total * (w[2 * k] - w[2 * k + 1])));
      if q > 0 {
        // `β₁ ≥ β₂ ≥ … ≥ 0`: at a frozen news slope the companion polynomial's margin at `−1`,
        // `1 + β₁ − β₂ + β₃ − …`, is then at least one, as one lag's `1 + β` is.
        let ratios = theta[i + 2 + 2 * p..i + 1 + 2 * p + q].iter();
        let mut shares = vec![1.0];
        for ratio in ratios {
          shares.push(shares[shares.len() - 1] * sigmoid(*ratio));
        }
        let s = sigmoid(theta[i + 1 + 2 * p]) / shares.iter().sum::<f64>();
        out.extend(shares.iter().map(|x| s * x));
      }
    }
  }
  out
}

/// Natural parameters (strictly inside the region) → unconstrained
/// coordinates.
pub(super) fn to_unconstrained(spec: &GarchSpec, natural: &[f64]) -> Vec<f64> {
  let split = spec.split(natural);
  let mut theta = Vec::with_capacity(natural.len());
  if spec.mean == MeanSpec::Constant {
    theta.push(split.mu);
  }
  match spec.kind {
    GarchKind::Garch => {
      theta.push(split.omega.ln());
      let s = split.alpha.iter().sum::<f64>() + split.beta.iter().sum::<f64>();
      theta.push(logit(s));
      let weights: Vec<f64> = split
        .alpha
        .iter()
        .chain(split.beta)
        .map(|c| c / s)
        .collect();
      theta.extend(breaks(&weights));
    }
    GarchKind::GjrGarch => {
      theta.push(split.omega.ln());
      let s = split.alpha.iter().sum::<f64>()
        + 0.5 * split.gamma.iter().sum::<f64>()
        + split.beta.iter().sum::<f64>();
      theta.push(logit(s));
      let weights: Vec<f64> = split
        .alpha
        .iter()
        .map(|a| a / (2.0 * s))
        .chain(
          split
            .alpha
            .iter()
            .zip(split.gamma)
            .map(|(a, g)| (a + g) / (2.0 * s)),
        )
        .chain(split.beta.iter().map(|b| b / s))
        .collect();
      theta.extend(breaks(&weights));
    }
    GarchKind::Egarch => {
      theta.push(split.omega);
      let lags = split.alpha.iter().zip(split.gamma);
      let slopes: Vec<f64> = lags.flat_map(|(a, g)| [a + g, a - g]).collect();
      let total = slopes.iter().sum::<f64>();
      theta.push(total.ln());
      theta.extend(breaks(
        &slopes.iter().map(|x| x / total).collect::<Vec<_>>(),
      ));
      if spec.q > 0 {
        let s = split.beta.iter().sum::<f64>();
        theta.push(logit(s));
        theta.extend(split.beta.windows(2).map(|pair| logit(pair[1] / pair[0])));
      }
    }
  }
  theta
}

/// The search's coordinates and their stops' names: the parameters', `persistence`, and the
/// sums and differences a share's ends bound, and the weights that vanish together at an end.
pub(super) fn coordinates(
  spec: &GarchSpec,
  mean: f64,
  backcast: f64,
) -> (Vec<Coordinate>, Vec<String>) {
  let mut names = spec.param_names();
  let mut coordinates = Vec::with_capacity(names.len());
  if spec.mean == MeanSpec::Constant {
    coordinates.push(Coordinate::location(mean, backcast.sqrt()));
  }
  let first = coordinates.len() + 1;
  let persistence = names.len();
  names.push("persistence".to_string());
  let (p, q) = (spec.p, spec.q);
  let weights = match spec.kind {
    GarchKind::Garch => {
      coordinates.push(Coordinate::log(backcast.ln()));
      coordinates.push(Coordinate::share(LOGIT, persistence, persistence));
      (first..first + p + q).collect::<Vec<_>>()
    }
    GarchKind::GjrGarch => {
      coordinates.push(Coordinate::log(backcast.ln()));
      coordinates.push(Coordinate::share(LOGIT, persistence, persistence));
      let sums = names.len()..names.len() + p;
      names.extend((1..=p).map(|i| format!("alpha[{i}] + gamma[{i}]")));
      (first..first + p)
        .chain(sums)
        .chain(first + 2 * p..first + 2 * p + q)
        .collect()
    }
    GarchKind::Egarch => {
      coordinates.push(Coordinate::free());
      let betas = first + 2 * p;
      let slopes = (names.len()..names.len() + 2 * p).collect::<Vec<_>>();
      names.extend(
        (1..=p).flat_map(|i| ['+', '-'].map(|sign| format!("alpha[{i}] {sign} gamma[{i}]"))),
      );
      // With no news curve left the variance is constant, whatever `β` is.
      let size = Coordinate::log(0.0);
      coordinates.push(if q > 0 { size.vanishing(betas) } else { size });
      coordinates.extend(shares(&slopes, &mut names));
      if q > 0 {
        coordinates.push(Coordinate::share(LOGIT, betas, persistence));
      }
      // Each ratio `β_{k+1}/β_k` ends where the later lag vanishes or the two are equal.
      for k in 1..q {
        names.push(format!("beta[{k}] - beta[{}]", k + 1));
        coordinates.push(Coordinate::split(LOGIT, betas + k, names.len() - 1));
      }
      Vec::new()
    }
  };
  coordinates.extend(shares(&weights, &mut names));
  (coordinates, names)
}

/// A stick's logits as coordinates: the low end of logit `k` bounds weight `k`; at its high end
/// the first weight and every later one vanish, and the end is named after each of them.
fn shares(weights: &[usize], names: &mut Vec<String>) -> Vec<Coordinate> {
  let share = |k: usize| {
    let gone = [&weights[..1], &weights[k + 1..]].concat();
    let high = match gone[..] {
      [alone] => alone,
      _ => {
        let each = gone.iter().map(|name| names[*name].as_str());
        names.push(each.collect::<Vec<_>>().join(" and "));
        names.len() - 1
      }
    };
    Coordinate::split(LOGIT, weights[k], high)
  };
  (1..weights.len()).map(share).collect()
}

/// The weights each bound of the region is a zero of, at `theta`: GARCH's `α` and `β`, GJR's
/// `α`, `α + γ` and `β`, EGARCH's `α ± γ`, `β_k − β_{k+1}` and `β_q`.
fn weights_of(spec: &GarchSpec, theta: &[f64]) -> Vec<f64> {
  let i = usize::from(spec.mean == MeanSpec::Constant);
  let (p, q) = (spec.p, spec.q);
  match spec.kind {
    GarchKind::Garch => {
      let s = sigmoid(theta[i + 1]);
      let w = stick(&theta[i + 2..i + 1 + p + q]);
      w.iter().map(|x| s * x).collect()
    }
    GarchKind::GjrGarch => {
      let s = sigmoid(theta[i + 1]);
      let w = stick(&theta[i + 2..i + 1 + 2 * p + q]);
      let news = (0..2 * p).map(|k| 2.0 * s * w[k]);
      news.chain((0..q).map(|k| s * w[2 * p + k])).collect()
    }
    GarchKind::Egarch => {
      let total = theta[i + 1].exp();
      let w = stick(&theta[i + 2..i + 1 + 2 * p]);
      let mut out = w.iter().map(|x| total * x).collect::<Vec<_>>();
      if q > 0 {
        let ratios = &theta[i + 2 + 2 * p..i + 1 + 2 * p + q];
        let mut shares = vec![1.0];
        for ratio in ratios {
          shares.push(shares[shares.len() - 1] * sigmoid(*ratio));
        }
        let s = sigmoid(theta[i + 1 + 2 * p]) / shares.iter().sum::<f64>();
        out.extend((0..q - 1).map(|k| s * shares[k] * sigmoid(-ratios[k])));
        out.push(s * shares[q - 1]);
      }
      out
    }
  }
}

/// The chart's point of `weights` with `theta`'s location and level, `None` outside the region.
/// A logit past the chart's reach is held at it, and one no weight identifies is zero.
fn chart_of(spec: &GarchSpec, theta: &[f64], weights: &[f64]) -> Option<Vec<f64>> {
  if !weights.iter().all(|w| *w >= 0.0) {
    return None;
  }
  let (p, q) = (spec.p, spec.q);
  let first = usize::from(spec.mean == MeanSpec::Constant) + 1;
  let mut chart = theta[..first].to_vec();
  let of = |total: f64, parts: &[f64]| breaks(&parts.iter().map(|x| x / total).collect::<Vec<_>>());
  if spec.kind == GarchKind::Egarch {
    let (slopes, steps) = weights.split_at(2 * p);
    let total = slopes.iter().sum::<f64>();
    chart.push(total.ln());
    chart.extend(of(total, slopes));
    if q > 0 {
      let mut beta = steps.to_vec();
      for k in (0..q - 1).rev() {
        beta[k] += beta[k + 1];
      }
      let s = beta.iter().sum::<f64>();
      if s >= 1.0 {
        return None;
      }
      chart.push(logit(s));
      chart.extend(beta.windows(2).map(|pair| logit(pair[1] / pair[0])));
    }
  } else {
    let halves = if spec.has_gamma() { 2 * p } else { 0 };
    let shares = weights.iter().enumerate();
    let shares = shares.map(|(k, w)| if k < halves { 0.5 * w } else { *w });
    let shares = shares.collect::<Vec<_>>();
    let s = shares.iter().sum::<f64>();
    if s >= 1.0 {
      return None;
    }
    chart.push(logit(s));
    chart.extend(of(s, &shares));
  }
  let held = |v: f64| {
    if v.is_nan() {
      0.0
    } else {
      v.clamp(-LOGIT, LOGIT)
    }
  };
  chart[first..].iter_mut().for_each(|v| *v = held(*v));
  Some(chart)
}

/// The count of the family's weights, the dimension of its region.
fn dimension(spec: &GarchSpec) -> usize {
  spec.p * if spec.has_gamma() { 2 } else { 1 } + spec.q
}

/// The family's weights as the parameters of its bounds: a step along one holds the others.
pub(super) fn weights(spec: GarchSpec) -> Vec<Parameter<'static>> {
  let weight = |k: usize| Parameter {
    of: Box::new(move |theta: &[f64]| weights_of(&spec, theta)[k]),
    moved: Box::new(move |theta: &[f64], to: f64| {
      let mut weights = weights_of(&spec, theta);
      weights[k] = to;
      chart_of(&spec, theta, &weights)
    }),
    axis: Axis {
      low: 0.0,
      high: f64::INFINITY,
      scale: 1.0,
    },
  };
  (0..dimension(&spec)).map(weight).collect()
}

/// Sobol's first three points put every coordinate of a cube at ½, ¾ and ¼.
const COVER: usize = 3;

/// Starts beside the groups that cover the region: Sobol's first points of the unit cube of the
/// totals and their splits. ARCH-only orders, which the design was not measured on, have none.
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

/// Typical magnitude of each natural parameter, the scale of its finite-difference step:
/// $\sqrt{\bar\sigma^2}$ for $\mu$, $\bar\sigma^2$ for a level-recursion $\omega$, one otherwise.
pub(super) fn natural_scales(spec: &GarchSpec, backcast: f64) -> Vec<f64> {
  let mut scales = Vec::with_capacity(spec.n_params());
  if spec.mean == MeanSpec::Constant {
    scales.push(backcast.sqrt());
  }
  scales.push(if spec.kind == GarchKind::Egarch {
    1.0
  } else {
    backcast
  });
  scales.resize(spec.n_params(), 1.0);
  scales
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
