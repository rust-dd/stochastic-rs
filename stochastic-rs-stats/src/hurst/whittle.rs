//! Adapted Whittle fit of volatility roughness from daily log realized variance.
//!
//! $$
//! (\hat H,\hat\nu) = \arg\min_{(H,\nu)} U_n(H,\nu), \quad
//! U_n \approx \frac{1}{2\pi}\int_\psi^\pi\\!\left\[\log g_{H,\nu}(\lambda)
//!       + \frac{I_n(\lambda)}{g_{H,\nu}(\lambda)}\right\]\mathrm d\lambda
//!       + A^1_{H,\nu}(\psi) + A^2_{H,\nu}(\psi)
//! $$
//!
//! The signal averages log variance over each day. The search uses L-BFGS-B from a grid.
//!
//! Reference: Fukasawa et al. (2019), §§2.2, 3.2, Appendices D, I, arXiv:1905.04852

mod config;

use std::convert::Infallible;
use std::f64::consts::PI;
use std::f64::consts::TAU;
use std::sync::Arc;

use basin::BoxBounds;
use basin::ConstraintDescription;
use basin::ConstraintSet;
use basin::Constraints;
use basin::CostFunction;
use basin::Executor;
use basin::FirstOrderState;
use basin::Gradient;
use ndarray::Array1;
use ndarray::ArrayView1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft;
use num_complex::Complex64;
use stochastic_rs_distributions::special::gamma;

use crate::StatsError;
use crate::input::as_slice_or_copy;
use crate::input::reject_constant;
use crate::input::validate;
use crate::optim::SolverStop;
use crate::optim::certificate::Axis;
use crate::optim::certificate::Stop;
use crate::optim::certificate::beside;
use crate::optim::lbfgsb;
use crate::optim::more_thuente;

/// Searches from the point of a gain the check finds beside an estimate, `fit_mle`'s count.
const RESEATS: usize = 3;

/// Estimation result from the adapted Whittle estimator.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FukasawaFit {
  /// Exponent governing the scaling of increments with time.
  pub hurst: f64,
  /// Estimated scale of the volatility fluctuations.
  pub eta: f64,
  /// Whittle contrast `U_n` per log RV increment (eq. 8).
  pub neg_log_lik: f64,
  /// Number of observations contributing to the estimate.
  pub nobs: usize,
  /// L-BFGS-B stopped on a tolerance inside the box. No step in `H` or `ν = η δ^H` gains
  /// more than `1e-7` in `n U_n`, where `n = nobs − 1`.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `stopped at the bound of hurst` (or `nu`),
  /// `iteration cap reached`, `no numerical progress`…
  pub message: String,
}

/// For daily log RV from `m` returns the search spans `0.001 ≤ H ≤ 0.99` and, for `δ ≤ 1`,
/// `0.1 δ^0.99 ≤ ν ≤ 10 δ^0.001`. For `δ > 1` the two powers exchange places.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Whittle {
  /// Number of intraday observations per day.
  pub m: usize,
  /// Time interval per day in years.
  pub delta: f64,
  /// Upper cutoff for the series at zero. Quadrature starts sooner if the expansion needs it.
  pub psi: f64,
  /// Paxson truncation count `K` for the periodic spectral sum, with at least one pair.
  pub k_trunc: usize,
  /// Taylor order `J` for the `A²` correction, capped at 20 because `nψ ≤ 1`.
  pub j_max: usize,
}

impl Default for Whittle {
  fn default() -> Self {
    Self {
      m: 1,
      delta: 1.0 / 250.0,
      psi: 1e-5,
      k_trunc: 500,
      j_max: 20,
    }
  }
}

impl Whittle {
  /// `m` intraday observations a day of `delta` years; panics unless `m >= 1` and `delta` is finite
  /// and positive.
  #[must_use]
  pub fn new(m: usize, delta: f64) -> Self {
    let whittle = Self {
      m,
      delta,
      ..Self::default()
    };
    whittle.assert_config();
    whittle
  }

  /// Fits log RV. Returns `Err` for constant data, fewer than 30 points, a non-finite datum or
  /// fit, or unless `m >= 1`, `0 < delta < ∞` and `0 < psi < π`.
  pub fn fit(&self, log_rv: ArrayView1<f64>) -> Result<FukasawaFit, StatsError> {
    self.check_config()?;
    let log_rv = as_slice_or_copy(log_rv);
    validate(&log_rv, 30)?;
    reject_constant(&log_rv, "constant series")?;
    run_estimate(&log_rv, *self)
  }

  /// Direct field edits are checked again by `fit`, which returns a typed error.
  fn check_config(&self) -> Result<(), StatsError> {
    let Self { m, delta, psi, .. } = *self;
    let invalid = |name, value, constraint| {
      Err(StatsError::InvalidParameter {
        name,
        value,
        constraint,
      })
    };
    if m < 1 {
      return invalid("m", m as f64, "m >= 1");
    }
    if !(delta.is_finite() && delta > 0.0) {
      return invalid("delta", delta, "0.0 < delta < inf");
    }
    if !(psi > 0.0 && psi < PI) {
      return invalid("psi", psi, "0.0 < psi < pi");
    }
    Ok(())
  }

  /// [`Whittle::check_config`] as the panic of `new` and of the Python constructor.
  #[track_caller]
  pub(crate) fn assert_config(&self) {
    let Self { m, delta, psi, .. } = *self;
    config::assert_m(m);
    config::assert_delta(delta);
    config::assert_psi(psi);
  }
}

const H_MIN: f64 = 0.001;

const H_MAX: f64 = 0.99;

fn c_h(h: f64) -> f64 {
  gamma(2.0 * h + 1.0) * (PI * h).sin() / TAU
}

/// Even binomial expansion of the nonzero aliases in u = λ/(2π). For |u| ≤ 1/2 and
/// a = 3 + 2H ≤ 5, the first omitted pair is bounded by 2·binom(76,4) / 2^72.
struct Spectrum {
  aliases: [f64; 36],
  h: f64,
  ch: f64,
}

impl Spectrum {
  fn new(h: f64, k_trunc: usize) -> Self {
    let a = 3.0 + 2.0 * h;
    let mut aliases = [0.0; 36];
    let mut end = 1.0;
    for k in 1..=k_trunc.max(1) {
      end = k as f64;
      let mut term = end.powf(-a);
      let inv = end.recip().powi(2);
      let negligible = aliases[0] + term == aliases[0];
      for c in &mut aliases {
        *c += term;
        term *= inv;
      }
      if negligible {
        break;
      }
    }
    // Integrate each power of k in the alias sum from K and K+1, averaging as in §3.2.
    for k in [end, end + 1.0] {
      let mut term = 0.5 * k.powf(1.0 - a);
      let inv = k.recip().powi(2);
      for (j, c) in aliases.iter_mut().enumerate() {
        *c += term / (a - 1.0 + 2.0 * j as f64);
        term *= inv;
      }
    }
    let mut factor = 2.0 * TAU.powf(-a);
    for (j, c) in aliases.iter_mut().enumerate() {
      let i = 2.0 * j as f64;
      *c *= factor;
      factor *= (a + i) * (a + i + 1.0) / ((i + 1.0) * (i + 2.0));
    }
    Self {
      aliases,
      h,
      ch: c_h(h),
    }
  }

  fn signal(&self, freq: &Frequency) -> f64 {
    let sum = self.aliases.iter().rev().fold(0.0, |s, c| s * freq.u2 + c);
    // Evaluate the zero alias separately so the pole never meets the fourth-order zero.
    self.ch * (freq.sinc4 * freq.lambda.powf(1.0 - 2.0 * self.h) + freq.difference4 * sum)
  }
}

/// Coefficients of x^(2j) in I_n(ψx) from the product of Fourier series at ±ψx. This is
/// Appendix I's sum over autocovariances with the lag sum done first, in O(nJ + J²).
fn periodogram_series(y: &Array1<f64>, psi: f64, j_max: usize) -> Array1<f64> {
  // nψ ≤ 1, so even the first omitted cosine term at order 20 is at most 1/42!.
  let order = j_max.min(20);
  let mut moments = Array1::<f64>::zeros(2 * order + 1);
  for (t, &value) in y.iter().enumerate() {
    let mut term = value;
    let phase = t as f64 * psi;
    for (i, moment) in moments.iter_mut().enumerate() {
      *moment += term;
      term *= phase / (i + 1) as f64;
    }
  }
  Array1::from_shape_fn(order + 1, |j| {
    let sum = (0..=2 * j).map(|i| {
      let product = moments[i] * moments[2 * j - i];
      if (i + j).is_multiple_of(2) {
        product
      } else {
        -product
      }
    });
    sum.sum::<f64>() / (TAU * y.len() as f64)
  })
}

/// §3.2's A¹ and A², with the ratio of differenced noise to signal at ψ factored out.
fn corrections(
  series: &Array1<f64>,
  psi: f64,
  h: f64,
  m: usize,
) -> impl Fn(f64) -> (f64, f64) + '_ {
  let power = psi.powf(2.0 * h);
  let shift = (1.0 - 2.0 * h) * (psi.ln() - 1.0);
  move |v2ch| {
    let ratio = psi * power / (m as f64 * PI * v2ch);
    let log = v2ch.ln() + shift;
    let a1 = psi * (log + ratio / (2.0 + 2.0 * h)) / TAU;
    let terms = series.iter().enumerate().map(|(j, coefficient)| {
      let p = 2.0 * (j as f64 + h);
      coefficient * (p.recip() - ratio / (p + 1.0 + 2.0 * h))
    });
    (a1, power * terms.sum::<f64>() / (TAU * v2ch))
  }
}

/// Positive half of the 10-point Gauss–Legendre rule on [-1, 1].
const GAUSS: [(f64, f64); 5] = [
  (0.14887433898163122, 0.29552422471475287),
  (0.4333953941292472, 0.26926671930999635),
  (0.6794095682990244, 0.21908636251598204),
  (0.8650633666889845, 0.1494513491505806),
  (0.9739065285171717, 0.06667134430868814),
];

struct Frequency {
  lambda: f64,
  u2: f64,
  sinc4: f64,
  difference4: f64,
}

impl Frequency {
  fn new(lambda: f64, difference: f64) -> Self {
    Self {
      lambda,
      u2: (lambda / TAU).powi(2),
      sinc4: (difference / lambda).powi(4),
      difference4: difference.powi(4),
    }
  }
}

struct Node {
  frequency: Frequency,
  noise: f64,
  periodogram: f64,
  weight: f64,
}

/// One panel per Fourier interval, bisecting the first towards ψ to resolve the pole of 1/g.
fn quadrature(y: &Array1<f64>, m: usize, psi: f64) -> Vec<Node> {
  let size = y.len().next_multiple_of(2);
  let width = TAU / size as f64;
  let mut nodes = Vec::with_capacity(5 * size + 10 * (width.log2() - psi.log2()).ceil() as usize);
  let mut add = |lambda: f64, weight: f64, transform: Complex64| {
    let difference = 2.0 * (0.5 * lambda).sin();
    nodes.push(Node {
      frequency: Frequency::new(lambda, difference),
      noise: difference.powi(2) / (m as f64 * PI),
      periodogram: transform.norm_sqr() / (TAU * y.len() as f64),
      weight: weight / TAU,
    });
  };
  let mut right = width;
  while right > psi {
    let left = (0.5 * right).max(psi);
    let half = 0.5 * (right - left);
    for (x, w) in GAUSS {
      for lambda in [left + half * (1.0 - x), left + half * (1.0 + x)] {
        let terms = y
          .iter()
          .enumerate()
          .map(|(t, &v)| Complex64::from_polar(v, lambda * t as f64));
        add(lambda, w * half, terms.sum());
      }
    }
    right = left;
  }
  // One phase shift supplies both Gauss nodes in every panel by I_n(-λ) = I_n(λ).
  let fft = FftHandler::new(size);
  let mut input = Array1::<Complex64>::zeros(size);
  let mut output = input.clone();
  for (x, w) in GAUSS {
    let shift = 0.5 * width * (1.0 - x);
    for (t, &v) in y.iter().enumerate() {
      input[t] = Complex64::from_polar(v, -shift * t as f64);
    }
    ndfft(&input, &mut output, &fft, 0);
    for j in 1..size / 2 {
      let weight = w * 0.5 * width;
      add(j as f64 * width + shift, weight, output[j]);
      add((j + 1) as f64 * width - shift, weight, output[size - j - 1]);
    }
  }
  nodes
}

#[derive(Clone)]
struct WhittleProblem {
  nodes: Arc<[Node]>,
  series: Array1<f64>,
  m: usize,
  n: usize,
  psi: f64,
  k_trunc: usize,
  lower: Vec<f64>,
  upper: Vec<f64>,
}

impl WhittleProblem {
  fn new(y: &Array1<f64>, config: Whittle) -> Self {
    let Whittle {
      m,
      delta,
      psi,
      k_trunc,
      j_max,
    } = config;
    let (a, b) = (delta.powf(H_MIN), delta.powf(H_MAX));
    let lower = vec![H_MIN, 0.1 * a.min(b)];
    let upper = vec![H_MAX, 10.0 * a.max(b)];
    // The reciprocal expansion requires noise/signal ≪ 1 even at the smallest ν and H.
    // Move the split left as needed and integrate the entire remaining interval numerically.
    let safe = f64::EPSILON.sqrt() * m as f64 * PI * c_h(H_MIN) * lower[1].powi(2);
    let psi = psi
      .min(1e-5)
      .min(1.0 / y.len() as f64)
      .min(safe)
      .max(f64::MIN_POSITIVE);
    Self {
      nodes: quadrature(y, m, psi).into(),
      series: periodogram_series(y, psi, j_max),
      m,
      n: y.len(),
      psi,
      k_trunc,
      lower,
      upper,
    }
  }

  fn clamp(&self, params: &[f64]) -> [f64; 2] {
    std::array::from_fn(|i| params[i].clamp(self.lower[i], self.upper[i]))
  }

  fn eval(&self, params: &[f64]) -> f64 {
    let [h, v] = self.clamp(params);
    self.at_h(h)(v)
  }

  /// The grid reuses one shape across ν, including the same corrections as the refinement.
  fn at_h(&self, h: f64) -> impl Fn(f64) -> f64 + '_ {
    let spectrum = Spectrum::new(h, self.k_trunc);
    let shape = Array1::from_iter(self.nodes.iter().map(|p| spectrum.signal(&p.frequency)));
    let correction = corrections(&self.series, self.psi, h, self.m);
    move |v| {
      let v2 = v * v;
      let (a1, a2) = correction(v2 * spectrum.ch);
      let integral = self.nodes.iter().zip(&shape).map(|(p, signal)| {
        let g = v2 * signal + p.noise;
        p.weight * g.ln() + p.periodogram * (p.weight / g)
      });
      let value = integral.sum::<f64>() + a1 + a2;
      if value.is_finite() {
        value
      } else {
        f64::INFINITY
      }
    }
  }

  fn grid_start(&self) -> Option<[f64; 2]> {
    let (low, high) = (self.lower[1].ln(), self.upper[1].ln());
    let scales = std::array::from_fn::<_, 61, _>(|j| {
      (low + (high - low) * (j as f64 / 60.0))
        .exp()
        .clamp(self.lower[1], self.upper[1])
    });
    let mut best = None;
    let mut cost = f64::INFINITY;
    for i in 0..=50 {
      let h = H_MIN + (H_MAX - H_MIN) * (i as f64 / 50.0);
      let objective = self.at_h(h);
      for &v in &scales {
        let value = objective(v);
        if value < cost {
          best = Some([h, v]);
          cost = value;
        }
      }
    }
    best
  }
}

impl CostFunction for WhittleProblem {
  type Param = Vec<f64>;
  type Output = f64;
  type Error = Infallible;

  fn cost(&self, params: &Self::Param) -> Result<Self::Output, Self::Error> {
    Ok(self.eval(params))
  }
}

impl Gradient for WhittleProblem {
  type Gradient = Vec<f64>;

  fn gradient(&self, params: &Self::Param) -> Result<Self::Gradient, Self::Error> {
    let params = self.clamp(params);
    let slope = |i: usize, objective: &dyn Fn(f64) -> f64| {
      let step = 1e-7 * (1.0 + params[i].abs());
      let plus = (params[i] + step).min(self.upper[i]);
      let minus = (params[i] - step).max(self.lower[i]);
      if plus > minus {
        (objective(plus) - objective(minus)) / (plus - minus)
      } else {
        0.0
      }
    };
    let dh = slope(0, &|h| self.at_h(h)(params[1]));
    let dv = slope(1, &self.at_h(params[0]));
    Ok(vec![dh, dv])
  }
}

impl Constraints for WhittleProblem {
  type Set = ConstraintSet<BoxBounds<Vec<f64>>>;

  fn constraints(&self) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
    ConstraintSet::new().with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
  }
}

/// One L-BFGS-B search of at most 200 iterations from `start`: its best point, the objective
/// there and why it stopped.
fn run_lbfgs(problem: &WhittleProblem, start: &[f64]) -> (Vec<f64>, f64, SolverStop) {
  let state = FirstOrderState::new(start.to_vec());
  let result = Executor::new(problem.clone(), lbfgsb(more_thuente()), state)
    .max_iter(200)
    .run()
    .expect("the Whittle box is ordered and its objective infallible");
  let stop = SolverStop::from(&result.report.termination);
  // A search that met no finite objective leaves the start, which the caller reports.
  let start = start.to_vec();
  let best = problem.clamp(result.state.best().map_or(&start, |(best, _)| best));
  let cost = problem.eval(&best);
  (best.to_vec(), cost, stop)
}

/// The stop of a search that ended at `at`, an end of the box ahead of any other, and the point of
/// a gain past the bar that the walks of a converged search read in Whittle log-likelihood.
fn verdict(problem: &WhittleProblem, at: &[f64], search: SolverStop) -> (Stop, Option<Vec<f64>>) {
  let held = |i: &usize| at[*i] <= problem.lower[*i] || at[*i] >= problem.upper[*i];
  if search != SolverStop::Converged {
    let stop = (0..2).find(held).map_or(Stop::Search(search), Stop::bound);
    return (stop, None);
  }
  let count = problem.n;
  let axes = (0..2).map(|i| Axis {
    low: problem.lower[i],
    high: problem.upper[i],
    scale: 1.0 + at[i].abs(),
  });
  let axes = axes.collect::<Vec<_>>();
  let cost = |p: &[f64]| Some(count as f64 * problem.eval(p)).filter(|cost| cost.is_finite());
  let read = beside(cost, at, &axes, count);
  // A bound that a walk gains off is named ahead of one the estimate only rests on.
  let stop = match read.stop(held(&read.along)) {
    Stop::Bound(i) => Stop::Bound(i),
    stop => (0..2).find(held).map_or(stop, Stop::bound),
  };
  (stop, (read.gain > read.bar()).then_some(read.best))
}

fn run_estimate(log_rv: &[f64], config: Whittle) -> Result<FukasawaFit, StatsError> {
  let y = Array1::from_iter(log_rv.windows(2).map(|p| p[1] - p[0]));
  let problem = WhittleProblem::new(&y, config);
  let start = problem.grid_start().ok_or(StatsError::Numerical {
    stage: "whittle objective",
  })?;
  let (mut at, mut cost, search) = run_lbfgs(&problem, &start);
  if !cost.is_finite() {
    return Err(StatsError::Numerical {
      stage: "whittle objective",
    });
  }
  let (mut stop, mut gain) = verdict(&problem, &at, search);
  // A step beside the estimate gains: the search runs again from that step's point, and the
  // lower objective stays.
  for _ in 0..RESEATS {
    let Some(from) = gain else { break };
    let (next, lower, search) = run_lbfgs(&problem, &from);
    if lower >= cost {
      break;
    }
    (at, cost) = (next, lower);
    (stop, gain) = verdict(&problem, &at, search);
  }
  let (hurst, v) = (at[0], at[1]);
  let eta = v / config.delta.powf(hurst);
  if !eta.is_finite() {
    return Err(StatsError::Numerical {
      stage: "whittle scale",
    });
  }
  Ok(FukasawaFit {
    hurst,
    eta,
    neg_log_lik: cost,
    nobs: log_rv.len(),
    converged: stop.converged(),
    message: stop.message(&["hurst", "nu"]),
  })
}

#[cfg(test)]
mod tests;
