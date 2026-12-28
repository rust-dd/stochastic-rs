//! Conditional-variance recursions and the Gaussian quasi-log-likelihood of the fit.

use ndarray::Array1;

use super::GarchKind;
use super::GarchSpec;
use super::MeanSpec;

/// $\mathbb E|z| = \sqrt{2/\pi}$ for a standard normal $z$: the EGARCH
/// centring constant.
const EXPECTED_ABS_NORMAL: f64 = std::f64::consts::FRAC_2_SQRT_PI / std::f64::consts::SQRT_2;

/// $\log 2\pi$.
const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// Natural parameters split by role, borrowed from the flat
/// `[mu, omega, alpha, gamma, beta]` layout.
pub(super) struct Params<'a> {
  pub mu: f64,
  pub omega: f64,
  pub alpha: &'a [f64],
  pub gamma: &'a [f64],
  pub beta: &'a [f64],
}

impl GarchSpec {
  pub(super) fn split<'a>(&self, natural: &'a [f64]) -> Params<'a> {
    let mut i = 0;
    let mu = match self.mean {
      MeanSpec::Constant => {
        i += 1;
        natural[0]
      }
      MeanSpec::Zero => 0.0,
    };
    let omega = natural[i];
    i += 1;
    let alpha = &natural[i..i + self.p];
    i += self.p;
    let gamma = if self.has_gamma() {
      let g = &natural[i..i + self.p];
      i += self.p;
      g
    } else {
      &natural[0..0]
    };
    let beta = &natural[i..i + self.q];
    Params {
      mu,
      omega,
      alpha,
      gamma,
      beta,
    }
  }
}

/// The fit owns the paths. Each recursion reads only lags it has already overwritten.
pub(super) struct Likelihood<'a> {
  spec: GarchSpec,
  returns: &'a [f64],
  backcast: f64,
  pub residuals: Array1<f64>,
  pub sigma2: Array1<f64>,
  log_sigma2: Array1<f64>,
}

impl<'a> Likelihood<'a> {
  pub fn new(spec: GarchSpec, returns: &'a [f64], backcast: f64) -> Self {
    let n = returns.len();
    let logs = spec.kind == GarchKind::Egarch && (spec.p, spec.q) != (2, 1);
    Self {
      spec,
      returns,
      backcast,
      residuals: Array1::zeros(n),
      sigma2: Array1::zeros(n),
      log_sigma2: Array1::zeros(if logs { n } else { 0 }),
    }
  }

  pub fn total(&mut self, natural: &[f64]) -> f64 {
    self.sum_terms(natural, |_, _| {})
  }

  /// A non-positive or non-finite variance ends the sum at `-inf`.
  pub fn sum_terms(&mut self, natural: &[f64], mut each: impl FnMut(usize, f64)) -> f64 {
    let p = self.spec.split(natural);
    let resid = self.residuals.as_slice_mut().unwrap();
    let sigma2 = self.sigma2.as_slice_mut().unwrap();
    for (e, r) in resid.iter_mut().zip(self.returns) {
      *e = r - p.mu;
    }
    match self.spec.kind {
      GarchKind::Garch | GarchKind::GjrGarch => level_recursion(&p, resid, self.backcast, sigma2),
      GarchKind::Egarch => log_recursion(
        &p,
        resid,
        self.backcast,
        sigma2,
        self.log_sigma2.as_slice_mut().unwrap(),
      ),
    }
    let mut total = 0.0;
    for (t, (&e, &v)) in resid.iter().zip(sigma2.iter()).enumerate() {
      if !(v > 0.0 && v.is_finite()) {
        return f64::NEG_INFINITY;
      }
      let term = -0.5 * (LN_2PI + v.ln() + e * e / v);
      each(t, term);
      total += term;
    }
    total
  }
}

fn level_recursion(p: &Params, resid: &[f64], backcast: f64, sigma2: &mut [f64]) {
  // With one shock and one or two variance lags, seed the history once.
  if let ([a], [b, rest @ ..]) = (p.alpha, p.beta)
    && rest.len() <= 1
  {
    let (mut last, mut before) = (backcast, backcast);
    let (mut square, mut downside) = (backcast, 0.5 * backcast);
    for (&e, variance) in resid.iter().zip(sigma2) {
      let mut v = p.omega + a * square;
      if let [gamma] = p.gamma {
        v += gamma * downside;
      }
      v += b * last;
      if let [second] = rest {
        v += second * before;
      }
      *variance = v;
      (before, last) = (last, v);
      square = e * e;
      downside = if e < 0.0 { square } else { 0.0 };
    }
    return;
  }
  for t in 0..resid.len() {
    let mut v = p.omega;
    for (i, a) in p.alpha.iter().enumerate() {
      let lag = i + 1;
      v += a
        * if t >= lag {
          resid[t - lag] * resid[t - lag]
        } else {
          backcast
        };
    }
    for (i, g) in p.gamma.iter().enumerate() {
      let lag = i + 1;
      v += g
        * if t < lag {
          0.5 * backcast
        } else if resid[t - lag] < 0.0 {
          resid[t - lag] * resid[t - lag]
        } else {
          0.0
        };
    }
    for (j, b) in p.beta.iter().enumerate() {
      let lag = j + 1;
      v += b * if t >= lag { sigma2[t - lag] } else { backcast };
    }
    sigma2[t] = v;
  }
}

fn log_recursion(
  p: &Params,
  resid: &[f64],
  backcast: f64,
  sigma2: &mut [f64],
  log_sigma2: &mut [f64],
) {
  let n = resid.len();
  let log_backcast = backcast.ln();
  // For two news lags the second contribution uses the same standardized
  // innovation one step later. Keep it alongside the last log variance.
  if let ([a, a2], [g, g2], [b]) = (p.alpha, p.gamma, p.beta)
    && let Some((head, tail)) = sigma2.split_first_mut()
  {
    let mut log = p.omega + b * log_backcast;
    *head = log.exp();
    let mut last = *head;
    let mut older = 0.0;
    for (&e, variance) in resid.iter().zip(tail) {
      let z = e / last.sqrt();
      let centred = z.abs() - EXPECTED_ABS_NORMAL;
      log = p.omega + (a * centred + g * z) + older + b * log;
      older = a2 * centred + g2 * z;
      last = log.exp();
      *variance = last;
    }
    return;
  }
  for t in 0..n {
    let mut v = p.omega;
    for i in 0..p.alpha.len() {
      let lag = i + 1;
      if t >= lag {
        let z = resid[t - lag] / sigma2[t - lag].sqrt();
        v += p.alpha[i] * (z.abs() - EXPECTED_ABS_NORMAL) + p.gamma[i] * z;
      }
    }
    for (j, b) in p.beta.iter().enumerate() {
      let lag = j + 1;
      v += b
        * if t >= lag {
          log_sigma2[t - lag]
        } else {
          log_backcast
        };
    }
    log_sigma2[t] = v;
    sigma2[t] = v.exp();
  }
}
