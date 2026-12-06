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

use super::GarchKind;
use super::GarchSpec;
use super::MeanSpec;
use crate::optim::certificate::Axis;
use crate::optim::search::Coordinate;
use crate::optim::search::Far;
use crate::optim::search::LOGIT;
use crate::optim::search::Parameter;
use crate::optim::search::Weight;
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

/// The total a stick splits and the stick at `theta`: the persistence, or EGARCH's news total.
fn sticks(spec: &GarchSpec, theta: &[f64]) -> (f64, Vec<f64>) {
  let i = usize::from(spec.mean == MeanSpec::Constant);
  if spec.kind == GarchKind::Egarch {
    let total = theta[i + 1].exp();
    (total, stick(&theta[i + 2..i + 1 + 2 * spec.p]))
  } else {
    let total = sigmoid(theta[i + 1]);
    (total, stick(&theta[i + 2..i + 1 + dimension(spec)]))
  }
}

/// EGARCH's `β₁` at `theta`, each lag over it, and the logits of the ratios `β_{k+1}/β_k`.
fn ordered<'a>(spec: &GarchSpec, theta: &'a [f64]) -> (f64, Vec<f64>, &'a [f64]) {
  let total = usize::from(spec.mean == MeanSpec::Constant) + 1 + 2 * spec.p;
  let ratios = &theta[total + 1..total + spec.q];
  // `β₁ ≥ β₂ ≥ … ≥ 0`: at a frozen news slope the companion polynomial's margin at `−1`,
  // `1 + β₁ − β₂ + β₃ − …`, is then at least one, as one lag's `1 + β` is.
  let mut lags = vec![1.0];
  for ratio in ratios {
    lags.push(lags[lags.len() - 1] * sigmoid(*ratio));
  }
  let first = sigmoid(theta[total]) / lags.iter().sum::<f64>();
  (first, lags, ratios)
}

/// Unconstrained coordinates → natural parameters.
pub(super) fn to_natural(spec: &GarchSpec, theta: &[f64]) -> Vec<f64> {
  let i = usize::from(spec.mean == MeanSpec::Constant);
  let (p, q) = (spec.p, spec.q);
  let mut out = Vec::with_capacity(theta.len());
  out.extend(&theta[..i]);
  match spec.kind {
    GarchKind::Garch => {
      out.push(theta[i].exp());
      out.extend(weights_of(spec, theta));
    }
    GarchKind::GjrGarch => {
      let weights = weights_of(spec, theta);
      out.push(theta[i].exp());
      out.extend(&weights[..p]);
      out.extend((0..p).map(|k| weights[p + k] - weights[k]));
      out.extend(&weights[2 * p..]);
    }
    GarchKind::Egarch => {
      let (total, w) = sticks(spec, theta);
      out.push(theta[i]);
      out.extend((0..p).map(|k| 0.5 * total * (w[2 * k] + w[2 * k + 1])));
      out.extend((0..p).map(|k| 0.5 * total * (w[2 * k] - w[2 * k + 1])));
      if q > 0 {
        let (first, lags, _) = ordered(spec, theta);
        out.extend(lags.iter().map(|x| first * x));
      }
    }
  }
  out
}

/// Natural parameters (strictly inside the region) → unconstrained coordinates.
pub(super) fn to_unconstrained(spec: &GarchSpec, natural: &[f64]) -> Vec<f64> {
  let split = spec.split(natural);
  let mut head = Vec::with_capacity(2);
  if spec.mean == MeanSpec::Constant {
    head.push(split.mu);
  }
  let lags = split.alpha.iter().zip(split.gamma);
  let news = match spec.kind {
    GarchKind::Garch => split.alpha.to_vec(),
    GarchKind::GjrGarch => {
      let sums = lags.map(|(a, g)| a + g);
      split.alpha.iter().copied().chain(sums).collect()
    }
    GarchKind::Egarch => lags.flat_map(|(a, g)| [a + g, a - g]).collect(),
  };
  head.push(if spec.kind == GarchKind::Egarch {
    split.omega
  } else {
    split.omega.ln()
  });
  chart(spec, &head, &news, split.beta).expect("natural parameters inside the region")
}

/// The logits of the stick that splits `total` into `parts`.
fn split(total: f64, parts: &[f64]) -> Vec<f64> {
  breaks(&parts.iter().map(|x| x / total).collect::<Vec<_>>())
}

/// A level recursion's shares of its persistence: half of each news weight, and each lag.
fn shares(spec: &GarchSpec, news: &[f64], beta: &[f64]) -> Vec<f64> {
  let half = if spec.has_gamma() { 0.5 } else { 1.0 };
  let shares = news.iter().map(|w| half * w).chain(beta.iter().copied());
  shares.collect()
}

/// The chart's point after `head` of the news weights and the variance lags; `None` where the
/// persistence is one or more. A logit is infinite or no number where a weight it splits is zero.
fn chart(spec: &GarchSpec, head: &[f64], news: &[f64], beta: &[f64]) -> Option<Vec<f64>> {
  let mut chart = head.to_vec();
  if spec.kind == GarchKind::Egarch {
    let total = news.iter().sum::<f64>();
    chart.push(total.ln());
    chart.extend(split(total, news));
    if spec.q > 0 {
      let s = beta.iter().sum::<f64>();
      if s >= 1.0 {
        return None;
      }
      chart.push(logit(s));
      chart.extend(beta.windows(2).map(|pair| logit(pair[1] / pair[0])));
    }
  } else {
    let shares = shares(spec, news, beta);
    // Summed kind by kind, as the persistence `Σα + ½Σγ + Σβ` is.
    let kinds = shares[..news.len()]
      .chunks(spec.p)
      .chain([&shares[news.len()..]]);
    let s = kinds.map(|kind| kind.iter().sum::<f64>()).sum::<f64>();
    if s >= 1.0 {
      return None;
    }
    chart.push(logit(s));
    chart.extend(split(s, &shares));
  }
  Some(chart)
}

/// The fit's words and the place among them of each declared weight's name: the parameters',
/// `persistence`, and the sums and differences that are weights of the region.
pub(super) fn words(spec: &GarchSpec) -> (Vec<String>, Vec<usize>) {
  let mut names = spec.param_names();
  let first = usize::from(spec.mean == MeanSpec::Constant) + 1;
  let (p, q) = (spec.p, spec.q);
  names.push("persistence".to_string());
  let mut added = |name: String| {
    names.push(name);
    names.len() - 1
  };
  let weights = match spec.kind {
    GarchKind::Garch => (first..first + p + q).collect(),
    GarchKind::GjrGarch => {
      let sums = (1..=p).map(|i| added(format!("alpha[{i}] + gamma[{i}]")));
      let sums = sums.collect::<Vec<_>>();
      let betas = first + 2 * p..first + 2 * p + q;
      (first..first + p).chain(sums).chain(betas).collect()
    }
    GarchKind::Egarch => {
      let slopes =
        (1..=p).flat_map(|i| ['+', '-'].map(|sign| format!("alpha[{i}] {sign} gamma[{i}]")));
      let mut weights = slopes.map(&mut added).collect::<Vec<_>>();
      weights.extend((1..q).map(|k| added(format!("beta[{k}] - beta[{}]", k + 1))));
      weights.extend((q > 0).then_some(first + 2 * p + q - 1));
      weights
    }
  };
  (names, weights)
}

/// The search's coordinates: a location, the level, and each total with the logits that split it
/// between the weights [`words`] names, by their places among them.
pub(super) fn coordinates(spec: &GarchSpec, mean: f64, backcast: f64) -> Vec<Coordinate> {
  let mut coordinates = Vec::new();
  if spec.mean == MeanSpec::Constant {
    coordinates.push(Coordinate::location(mean, backcast.sqrt()));
  }
  let (p, q) = (spec.p, spec.q);
  let persistence = spec.n_params();
  if spec.kind == GarchKind::Egarch {
    let betas = persistence - q;
    coordinates.push(Coordinate::free());
    // With no news curve left the variance is constant, whatever `β` is.
    let size = Coordinate::log(0.0);
    coordinates.push(if q > 0 { size.vanishing(betas) } else { size });
    coordinates.extend(splits(2 * p));
    if q > 0 {
      let lags = (2 * p..2 * p + q).collect();
      coordinates.push(Coordinate::total(LOGIT, lags, persistence));
    }
    // Each ratio `β_{k+1}/β_k` ends where the later lags vanish or the two are equal.
    let ratio = |k: usize| {
      let later = (2 * p + k..2 * p + q).collect();
      Coordinate::split(LOGIT, later, vec![2 * p + k - 1])
    };
    coordinates.extend((1..q).map(ratio));
  } else {
    coordinates.push(Coordinate::log(backcast.ln()));
    let all = (0..dimension(spec)).collect();
    coordinates.push(Coordinate::total(LOGIT, all, persistence));
    coordinates.extend(splits(dimension(spec)));
  }
  coordinates
}

/// A stick's logits over the first `count` weights: the low end of logit `k` is the zero of
/// weight `k`, its high end that of the first weight and of every later one.
fn splits(count: usize) -> impl Iterator<Item = Coordinate> {
  let gone = move |k: usize| std::iter::once(0).chain(k + 1..count).collect();
  (1..count).map(move |k| Coordinate::split(LOGIT, vec![k], gone(k)))
}

/// The weights each bound of the region is a zero of, at `theta`: GARCH's `α` and `β`, GJR's
/// `α`, `α + γ` and `β`, EGARCH's `α ± γ`, `β_k − β_{k+1}` and `β_q`.
fn weights_of(spec: &GarchSpec, theta: &[f64]) -> Vec<f64> {
  let (p, q) = (spec.p, spec.q);
  let (total, w) = sticks(spec, theta);
  match spec.kind {
    GarchKind::Garch => w.iter().map(|x| total * x).collect(),
    GarchKind::GjrGarch => {
      let news = (0..2 * p).map(|k| 2.0 * total * w[k]);
      news.chain((0..q).map(|k| total * w[2 * p + k])).collect()
    }
    GarchKind::Egarch => {
      let mut out = w.iter().map(|x| total * x).collect::<Vec<_>>();
      if q > 0 {
        let (first, lags, ratios) = ordered(spec, theta);
        out.extend((0..q - 1).map(|k| first * lags[k] * sigmoid(-ratios[k])));
        out.push(first * lags[q - 1]);
      }
      out
    }
  }
}

/// The chart's point of `weights` with `theta`'s location and level, `None` outside the region.
pub(super) fn chart_of(spec: &GarchSpec, theta: &[f64], weights: &[f64]) -> Option<Vec<f64>> {
  if !weights.iter().all(|w| *w >= 0.0) {
    return None;
  }
  let first = usize::from(spec.mean == MeanSpec::Constant) + 1;
  let (news, steps) = weights.split_at(weights.len() - spec.q);
  let mut beta = steps.to_vec();
  if spec.kind == GarchKind::Egarch {
    for k in (0..spec.q.saturating_sub(1)).rev() {
      beta[k] += beta[k + 1];
    }
  }
  chart(spec, &theta[..first], news, &beta)
}

/// The count of the family's weights, the dimension of its region.
pub(super) fn dimension(spec: &GarchSpec) -> usize {
  spec.p * if spec.has_gamma() { 2 } else { 1 } + spec.q
}

/// The family's weights as the parameters of its bounds, each with its name's place among the
/// fit's words: a step along one holds the others.
pub(super) fn weights(spec: GarchSpec, names: &[usize]) -> Vec<Weight<'static>> {
  let parameter = |k: usize| Parameter {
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
    far: (kind(&spec, k).len() > 1)
      .then(|| -> Far<'static> { Box::new(move |theta: &[f64]| handed(&spec, theta, k)) }),
  };
  let weight = |(k, names): (usize, &usize)| Weight {
    parameter: parameter(k),
    names: *names,
  };
  names.iter().enumerate().map(weight).collect()
}

/// The lags of weight `k`'s own kind, which share its total: the `α_i`, the `α_i + γ_i`, the
/// `α_i − γ_i`, or a level recursion's `β_j`. EGARCH's ordered lags share none.
fn kind(spec: &GarchSpec, k: usize) -> Vec<usize> {
  let (p, news) = (spec.p, dimension(spec) - spec.q);
  match spec.kind {
    GarchKind::Egarch if k < news => (k % 2..news).step_by(2).collect(),
    GarchKind::Egarch => vec![k],
    _ if k < news => (k / p * p..k / p * p + p).collect(),
    _ => (news..dimension(spec)).collect(),
  }
}

/// The chart's point where weight `k` carries the whole total of its kind, the rest as at
/// `theta`: the stick is broken anew, and the total's own coordinate stays as it is.
fn handed(spec: &GarchSpec, theta: &[f64], k: usize) -> Vec<f64> {
  let mut weights = weights_of(spec, theta);
  let kind = kind(spec, k);
  let total = kind.iter().map(|lag| weights[*lag]).sum::<f64>();
  kind.iter().for_each(|lag| weights[*lag] = 0.0);
  weights[k] = total;
  let news = weights.len() - spec.q;
  let parts = if spec.kind == GarchKind::Egarch {
    weights[..news].to_vec()
  } else {
    shares(spec, &weights[..news], &weights[news..])
  };
  let first = usize::from(spec.mean == MeanSpec::Constant) + 2;
  let mut far = theta.to_vec();
  let all = parts.iter().sum::<f64>();
  far.splice(first..first + parts.len() - 1, split(all, &parts));
  far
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
