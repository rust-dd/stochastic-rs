//! Gaussian quasi-likelihood of `dX = θ(μ − X) dt + σ X^γ dW`, OU's `γ = 0` and CIR's `γ = ½`.
//!
//! $$
//! \ell(\psi) = -\tfrac{1}{2}\sum_{t}\Bigl\[\ln\bigl(2\pi\\,v(X_t;\psi)\bigr) +
//! \frac{\bigl(X_{t+\Delta} - m(X_t;\psi)\bigr)^2}{v(X_t;\psi)}\Bigr\]
//! $$
//!
//! Each transition is a normal with the model's exact conditional mean and variance: OU's law.
//!
//! Reference: Kessler (1997), Scand. J. Stat. 24(2), 211-229, DOI: 10.1111/1467-9469.00059
//! Reference: Bibby & Sørensen (1995), Bernoulli 1(1/2), 17-39, DOI: 10.2307/3318679
//! Reference: White (1982), Econometrica 50(1), 1-25, DOI: 10.2307/1912526

use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_stochastic::diffusion::cir::Cir;
use stochastic_rs_stochastic::diffusion::ou::Ou;
use stochastic_rs_stochastic::params::VarianceBoundary;

use crate::StatsError;
use crate::input::reject_constant;
use crate::input::validate;
use crate::input::validate_domain;
use crate::optim::search::Coordinate;
use crate::optim::search::NO_VALUE;
use crate::optim::search::by_differences;
use crate::optim::search::minimise;
use crate::stationarity::common::centred;
use crate::stationarity::common::in_the_doubles;
use crate::stationarity::common::reject_exact_fit;
use crate::stationarity::common::unit_scaled;
use crate::traits::FloatExt;

#[cfg(test)]
mod scale_tests;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;

/// A mean-reverting diffusion `dX = θ(μ − X) dt + σ X^γ dW`, named by its `γ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DiffusionKind {
  /// Ornstein–Uhlenbeck / Vasicek, `γ = 0`: the transition is Gaussian.
  OrnsteinUhlenbeck,
  /// Cox–Ingersoll–Ross, `γ = ½`.
  Cir,
}

/// A fit of `dX = θ(μ − X) dt + …` in the names of [`Ou`] and [`Cir`]: `theta` the speed, `mu` the
/// level.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct QmleFit {
  /// Estimated rate of reversion toward the long-run level.
  pub theta: f64,
  /// Long-run level of the fitted process.
  pub mu: f64,
  /// Volatility in units per square root of time.
  pub sigma: f64,
  /// Diffusion law assumed for the observed series.
  pub kind: DiffusionKind,
  /// The Gaussian quasi-log-likelihood at the fit, for OU the exact one.
  pub log_likelihood: f64,
  /// Iterations of the simplex, the polishes and the refits; 0 for [`fit_ou_mle`]'s closed form.
  pub iterations: usize,
  /// No step along one parameter gains `1e-7` in quasi-log-likelihood, and for CIR the limit
  /// `θ → 0` does not fit as well where the quadratic model puts it within 36 standard errors.
  pub converged: bool,
  /// `converged`, or why not: `not stationary`, `stopped at the bound of <name>`,
  /// `<name> is not identified`, `iteration cap reached`, …
  pub message: String,
}

impl QmleFit {
  /// The fitted [`Ou`]; panics unless `kind` is `OrnsteinUhlenbeck`, and as [`Ou::new`].
  #[track_caller]
  pub fn to_ou<S: SeedExt>(
    &self,
    n: usize,
    x0: Option<f64>,
    t: Option<f64>,
    seed: S,
  ) -> Ou<f64, S> {
    ou_of(self.kind, [self.theta, self.mu, self.sigma], n, x0, t, seed)
  }

  /// The fitted [`Cir`]; panics unless `kind` is `Cir`, and as [`Cir::new`].
  #[track_caller]
  pub fn to_cir<S: SeedExt>(
    &self,
    n: usize,
    x0: Option<f64>,
    t: Option<f64>,
    boundary: VarianceBoundary,
    seed: S,
  ) -> Cir<f64, S> {
    cir_of(
      self.kind,
      [self.theta, self.mu, self.sigma],
      n,
      x0,
      t,
      boundary,
      seed,
    )
  }
}

/// [`Ou`] at `[theta, mu, sigma]`; panics unless `kind` is `OrnsteinUhlenbeck`, and as [`Ou::new`].
#[track_caller]
pub(crate) fn ou_of<S: SeedExt>(
  kind: DiffusionKind,
  [theta, mu, sigma]: [f64; 3],
  n: usize,
  x0: Option<f64>,
  t: Option<f64>,
  seed: S,
) -> Ou<f64, S> {
  assert!(
    kind == DiffusionKind::OrnsteinUhlenbeck,
    "kind must satisfy `kind == DiffusionKind::OrnsteinUhlenbeck`, got kind = {kind:?}"
  );
  Ou::new(theta, mu, sigma, n, x0, t, seed)
}

/// [`Cir`] at `[theta, mu, sigma]`; panics unless `kind` is `Cir`, and as [`Cir::new`].
#[track_caller]
pub(crate) fn cir_of<S: SeedExt>(
  kind: DiffusionKind,
  [theta, mu, sigma]: [f64; 3],
  n: usize,
  x0: Option<f64>,
  t: Option<f64>,
  boundary: VarianceBoundary,
  seed: S,
) -> Cir<f64, S> {
  assert!(
    kind == DiffusionKind::Cir,
    "kind must satisfy `kind == DiffusionKind::Cir`, got kind = {kind:?}"
  );
  Cir::new(theta, mu, sigma, n, x0, t, boundary, seed)
}

/// `X_{t+Δ} | X_t = x`: the exact mean `μ + (x − μ) a`, `a = e^{−θΔ}`, and variance
/// `σ²(1 − a²)/(2θ)` (OU) or `x σ²/θ (a − a²) + μ σ²/(2θ) (1 − a)²` (CIR), linear in `x`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Transition {
  mu: f64,
  a: f64,
  var0: f64,
  var_x: f64,
}

impl Transition {
  /// At `(θ, μ, σ)` every `dt`; `1 − a` and `1 − a²` come from `expm1`, as a subtraction leaves
  /// them few digits where `θΔ` is small.
  pub(crate) fn new(kind: DiffusionKind, theta: f64, mu: f64, sigma: f64, dt: f64) -> Self {
    let a = (-theta * dt).exp();
    let s2 = sigma * sigma;
    let (var0, var_x) = match kind {
      DiffusionKind::OrnsteinUhlenbeck => (s2 * -(-2.0 * theta * dt).exp_m1() / (2.0 * theta), 0.0),
      DiffusionKind::Cir => {
        let b = -(-theta * dt).exp_m1();
        (mu * (s2 / (2.0 * theta)) * b * b, (s2 / theta) * (a * b))
      }
    };
    Self { mu, a, var0, var_x }
  }

  pub(crate) fn moments(self, x: f64) -> (f64, f64) {
    (self.mu + (x - self.mu) * self.a, self.var0 + self.var_x * x)
  }
}

/// Gaussian quasi-log-likelihood of `x` every `dt` at $(\theta, \mu, \sigma)$; NaN where a
/// conditional variance is not positive, a point the simplex and the Metropolis sampler reject.
pub(crate) fn quasi_log_likelihood(
  x: &[f64],
  dt: f64,
  kind: DiffusionKind,
  theta: f64,
  mu: f64,
  sigma: f64,
) -> f64 {
  let transition = Transition::new(kind, theta, mu, sigma, dt);
  let mut ll = 0.0;
  for t in 0..x.len() - 1 {
    let (m, var) = transition.moments(x[t]);
    let resid = x[t + 1] - m;
    ll += -0.5 * ((2.0 * std::f64::consts::PI * var).ln() + resid * resid / var);
  }
  ll
}

/// QMLE every `dt`; `Err` below 4 points, on one non-finite or (CIR) negative, a constant path, an
/// exact fit, OU slope ∉ `(0, 1)` or start, optimum or fit not finite; panics unless `0 < dt < ∞`.
pub fn fit_diffusion_qmle<T: FloatExt>(
  series: ArrayView1<T>,
  dt: f64,
  kind: DiffusionKind,
) -> Result<QmleFit, StatsError> {
  assert_dt(dt);
  // Three points are two transitions, which the drift's two coefficients fit exactly. At unit
  // scale no square or conditional variance leaves the double range, whatever the path's unit.
  let (x, unit) = unit_scaled(diffusion_path(series, kind, 4)?);
  // On an exact fit either quasi-likelihood grows without bound as `σ` falls, and OU's, the exact
  // one, has its supremum on a ridge or at the iid limit unless the slope lies in `(0, 1)`.
  Ar1::of(&x, kind)?;
  let carrier = Carrier::new(&x, kind)?;
  let neg_ll = |p: &[f64]| -> f64 {
    let [theta, mu, sigma] = carrier.params([p[0], p[1], p[2]]);
    let cost = -quasi_log_likelihood(&x, dt, kind, theta, mu, sigma);
    if cost.is_finite() { cost } else { NO_VALUE }
  };
  let start = ar1_start(&x, dt, kind, carrier)?;
  let coordinates = [
    carrier.speed(start[0]),
    carrier.level(start[1]),
    Coordinate::log(start[2]),
  ];
  let found = minimise(
    neg_ll,
    by_differences,
    &[&[start.to_vec()]],
    &[],
    &coordinates,
    &[],
    x.len() - 1,
  );
  let p = [found.at[0], found.at[1], found.at[2]];
  let log_likelihood = -neg_ll(&p) + log_density_shift(x.len() - 1, unit);
  if !log_likelihood.is_finite() {
    return Err(StatsError::Numerical {
      stage: "quasi-log-likelihood",
    });
  }
  let [theta, mu, sigma] = in_data_units(kind, carrier.params(p), unit)?;

  Ok(QmleFit {
    theta,
    mu,
    sigma,
    kind,
    log_likelihood,
    iterations: found.iterations,
    converged: found.stop.converged(),
    message: found.stop.message(&["theta", "mu", "sigma"]),
  })
}

/// The path as `f64`: `min_n` or more finite points, not all equal and, for CIR, whose conditional
/// variance turns negative below zero, none negative.
pub(crate) fn diffusion_path<T: FloatExt>(
  series: ArrayView1<T>,
  kind: DiffusionKind,
  min_n: usize,
) -> Result<Vec<f64>, StatsError> {
  let x = series
    .iter()
    .map(|v| v.to_f64().unwrap())
    .collect::<Vec<f64>>();
  match kind {
    DiffusionKind::OrnsteinUhlenbeck => validate(&x, min_n)?,
    DiffusionKind::Cir => validate_domain(&x, min_n, "finite and >= 0", |v| v >= 0.0)?,
  }
  reject_constant(&x, "constant series")?;
  Ok(x)
}

/// `[θ, μ, σ]` of the path times `unit` in the path's own units, `x → cx` taking `μ` to `cμ` and
/// `σ` to `cσ` (OU) or `√c σ` (CIR); `Err` when `μ` or `σ` leaves the normal doubles there.
pub(crate) fn in_data_units(
  kind: DiffusionKind,
  [theta, mu, sigma]: [f64; 3],
  unit: f64,
) -> Result<[f64; 3], StatsError> {
  let sigma_unit = match kind {
    DiffusionKind::OrnsteinUhlenbeck => unit,
    DiffusionKind::Cir => unit.sqrt(),
  };
  let in_units = [
    in_the_doubles(mu / unit, mu)?,
    in_the_doubles(sigma / sigma_unit, sigma)?,
  ];
  if in_units[1] == 0.0 {
    return Err(StatsError::Numerical {
      stage: "data scale",
    });
  }
  Ok([theta, in_units[0], in_units[1]])
}

/// What `transitions` log-densities of the path times `unit` lack of the path's own: a density of
/// `cx` is `1/c` of that of `x`.
fn log_density_shift(transitions: usize, unit: f64) -> f64 {
  transitions as f64 * unit.ln()
}

/// The path's mean, which centres the start and the prior; `Err` when it overflows.
fn path_mean(x: &[f64]) -> Result<f64, StatsError> {
  let mean = x.iter().sum::<f64>() / x.len() as f64;
  if mean.is_finite() {
    Ok(mean)
  } else {
    Err(StatsError::Numerical {
      stage: "starting point",
    })
  }
}

/// The path's standard deviation about `mean`; `Err` unless it is finite and positive. It is zero
/// only when the deviations' squares underflow: a constant path is refused before.
pub(crate) fn path_spread(x: &[f64], mean: f64) -> Result<f64, StatsError> {
  let spread = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
  if !spread.is_finite() || spread == 0.0 {
    return Err(StatsError::Numerical {
      stage: "starting point",
    });
  }
  Ok(spread)
}

/// How the simplex and the chain carry `(θ, μ, σ)`: in logs, but OU's level as `x̄ + s p`, `s` the
/// path's standard deviation, so that it takes either sign and moves with the data's scale.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Carrier {
  Standardised { mean: f64, spread: f64 },
  Log { mean: f64 },
}

impl Carrier {
  /// `kind`'s carrier on `x`; `Err` unless the mean is finite and, for CIR, positive, and OU's
  /// standard deviation finite and positive.
  pub(crate) fn new(x: &[f64], kind: DiffusionKind) -> Result<Self, StatsError> {
    let mean = path_mean(x)?;
    match kind {
      DiffusionKind::OrnsteinUhlenbeck => {
        let spread = path_spread(x, mean)?;
        Ok(Self::Standardised { mean, spread })
      }
      // A non-negative path that is not constant has a positive mean, unless its sum underflows.
      DiffusionKind::Cir if mean > 0.0 => Ok(Self::Log { mean }),
      DiffusionKind::Cir => Err(StatsError::Numerical {
        stage: "starting point",
      }),
    }
  }

  /// `[θ, μ, σ]` at the coordinates `p`.
  pub(crate) fn params(self, p: [f64; 3]) -> [f64; 3] {
    let mu = match self {
      Self::Standardised { mean, spread } => mean + spread * p[1],
      Self::Log { .. } => p[1].exp(),
    };
    [p[0].exp(), mu, p[2].exp()]
  }

  /// The level at the path's mean and its coordinate.
  pub(crate) fn centre(self) -> (f64, f64) {
    match self {
      Self::Standardised { mean, .. } => (mean, 0.0),
      Self::Log { mean } => (mean, mean.ln()),
    }
  }

  /// The speed's coordinate: where the level is a logarithm, `θ → 0` leaves it unidentified.
  fn speed(self, start: f64) -> Coordinate {
    match self {
      Self::Standardised { .. } => Coordinate::log(start),
      Self::Log { .. } => Coordinate::log(start).fading(1),
    }
  }

  /// The level's coordinate in a search from `start`: the standardised level, or its logarithm.
  fn level(self, start: f64) -> Coordinate {
    match self {
      Self::Standardised { .. } => Coordinate::location(0.0, 1.0),
      Self::Log { .. } => Coordinate::log(start),
    }
  }

  pub(crate) fn mean(self) -> f64 {
    match self {
      Self::Standardised { mean, .. } | Self::Log { mean } => mean,
    }
  }
}

/// The simplex's start `[ln θ₀, p₀, ln σ₀]`: the carrier's centre, the speed from the lag-1
/// autocorrelation and `σ` from the residuals, in the path's units; `Err` unless each is finite.
pub(crate) fn ar1_start(
  x: &[f64],
  dt: f64,
  kind: DiffusionKind,
  carrier: Carrier,
) -> Result<[f64; 3], StatsError> {
  let nobs = x.len();
  let mean = carrier.mean();
  let (mu0, p0) = carrier.centre();
  let (mut num, mut den) = (0.0, 0.0);
  for t in 0..nobs - 1 {
    num += (x[t] - mean) * (x[t + 1] - mean);
    den += (x[t] - mean).powi(2);
  }
  // `den` is zero only when the deviations' squares underflow: a constant path is refused before.
  let ac1 = num / den;
  let theta_raw = -ac1.clamp(1e-4, 0.999).ln() / dt;
  let theta0 = theta_raw.clamp(1e-3, 50.0);
  let unit = Transition::new(kind, theta0, mu0, 1.0, dt);
  let mut resid_var = 0.0;
  for t in 0..nobs - 1 {
    resid_var += (x[t + 1] - unit.moments(x[t]).0).powi(2);
  }
  resid_var /= (nobs - 1) as f64;
  // The conditional variance at `σ = 1` from the path's mean.
  let sigma_raw = (resid_var / unit.moments(mean).1).sqrt();
  if !(ac1.is_finite() && theta_raw.is_finite() && sigma_raw.is_finite()) {
    return Err(StatsError::Numerical {
      stage: "starting point",
    });
  }
  // Zero only where the residuals' mean square underflows: then the `σ` whose stationary variance
  // `v₁ σ²` is the path's, so that the data and not a constant set the start's scale.
  let sigma0 = if sigma_raw > 0.0 {
    sigma_raw
  } else {
    let v1 = match kind {
      DiffusionKind::OrnsteinUhlenbeck => 1.0 / (2.0 * theta0),
      DiffusionKind::Cir => mu0 / (2.0 * theta0),
    };
    den.sqrt() / ((nobs - 1) as f64 * v1).sqrt()
  };
  Ok([theta0.ln(), p0, sigma0.ln()])
}

/// Closed-form OU MLE; `Err` under 4 points, a non-finite one, a constant `x[..n-1]` or `x[1..]`, a
/// slope ∉ `(0, 1)`, an exact fit or a `μ` or `σ` outside the doubles; panics unless `0 < dt < ∞`.
/// $$
/// X_{t+\Delta} = \mu(1-\beta) + \beta X_t + \varepsilon_t,\qquad \beta = e^{-\theta\Delta}
/// $$
pub fn fit_ou_mle<T: FloatExt>(series: ArrayView1<T>, dt: f64) -> Result<QmleFit, StatsError> {
  assert_dt(dt);
  let x = series
    .iter()
    .map(|v| v.to_f64().unwrap())
    .collect::<Vec<f64>>();
  // Two coefficients fit two transitions exactly, leaving the residual variance nothing to read.
  validate(&x, 4)?;
  // As the QMLE, so that the two refuse and fit alike at every scale of the path.
  let (x, unit) = unit_scaled(x);
  let Ar1 {
    lagged_mean,
    mean_step,
    beta,
    residuals,
  } = Ar1::of(&x, DiffusionKind::OrnsteinUhlenbeck)?;
  // `(next − β lagged)/(1 − β)` cancels at the level; the two means differ by the mean step.
  let mu = lagged_mean + mean_step / (1.0 - beta);
  let theta = -beta.ln() / dt;

  let mf = residuals.len() as f64;
  let resid_var = residuals.iter().map(|r| r * r).sum::<f64>() / mf;
  let sigma2 = resid_var * 2.0 * theta / (1.0 - beta * beta);
  if !sigma2.is_finite() || sigma2 <= 0.0 {
    return Err(StatsError::Numerical { stage: "sigma" });
  }
  let sigma = sigma2.sqrt();

  let var_eps = sigma * sigma * (1.0 - beta * beta) / (2.0 * theta);
  let mut ll = 0.0;
  for r in &residuals {
    ll += -0.5 * ((2.0 * std::f64::consts::PI * var_eps).ln() + r * r / var_eps);
  }
  let kind = DiffusionKind::OrnsteinUhlenbeck;
  let [theta, mu, sigma] = in_data_units(kind, [theta, mu, sigma], unit)?;

  Ok(QmleFit {
    theta,
    mu,
    sigma,
    kind,
    log_likelihood: ll + log_density_shift(residuals.len(), unit),
    iterations: 0,
    converged: true,
    message: "converged".into(),
  })
}

/// `x[1..]` regressed on `x[..n-1]` about their means, the closed form's slope and residuals.
pub(crate) struct Ar1 {
  lagged_mean: f64,
  /// `(x[n-1] − x[0]) / (n − 1)`, the regressand's mean less the regressor's.
  mean_step: f64,
  beta: f64,
  residuals: Vec<f64>,
}

impl Ar1 {
  /// The regression of `x`; `Err` on a constant `x[..n-1]` or `x[1..]`, a slope not finite or, for
  /// OU, not in `(0, 1)`, as no mean reversion fits it, or an exact fit.
  pub(crate) fn of(x: &[f64], kind: DiffusionKind) -> Result<Self, StatsError> {
    let m = x.len() - 1;
    let (lagged, next) = (&x[..m], &x[1..]);
    // The regressor's spread is the slope's denominator, and a regressand that is a constant, or
    // its rounding, leaves the slope nothing but rounding.
    reject_constant(lagged, "constant series")?;
    reject_constant(next, "constant series")?;
    let mf = m as f64;

    // About the means, as raw sums cancel where the level dwarfs the spread.
    let first_mean = lagged.iter().sum::<f64>() / mf;
    // The first mean's rounding is the mean of the deviations from it; one rounding at the level.
    let lagged_mean = first_mean + lagged.iter().map(|u| u - first_mean).sum::<f64>() / mf;
    let mean_step = (x[m] - x[0]) / mf;
    let (lagged, next) = (centred(lagged), centred(next));
    let sxy = lagged.iter().zip(&next).map(|(u, v)| u * v).sum::<f64>();
    let sxx = lagged.iter().map(|u| u * u).sum::<f64>();
    let beta = sxy / sxx;
    if !beta.is_finite() {
      return Err(StatsError::Numerical {
        stage: "ar(1) slope",
      });
    }
    if kind == DiffusionKind::OrnsteinUhlenbeck && beta >= 1.0 {
      return Err(StatsError::DegenerateData("series without mean reversion"));
    }
    if kind == DiffusionKind::OrnsteinUhlenbeck && beta <= 0.0 {
      return Err(StatsError::DegenerateData(
        "series without positive autocorrelation",
      ));
    }
    let residuals = lagged
      .iter()
      .zip(&next)
      .map(|(u, v)| v - beta * u)
      .collect::<Vec<f64>>();
    reject_exact_fit(&next, &residuals, 1.0)?;
    Ok(Self {
      lagged_mean,
      mean_step,
      beta,
      residuals,
    })
  }
}

/// The sampling-interval precondition the diffusion fitters share.
#[track_caller]
pub(crate) fn assert_dt(dt: f64) {
  assert!(
    dt.is_finite() && dt > 0.0,
    "dt must satisfy `dt.is_finite() && dt > 0.0`, got dt = {dt:?}"
  );
}
