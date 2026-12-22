//! Calibration of the CGMYSV stochastic-volatility model's eight parameters to option prices by
//! Lewis's Fourier price and Levenberg–Marquardt.
//!
//! $$
//! \hat\theta=\arg\min_\theta\sum_i\bigl(C_i^{\mathrm{model}}(\theta)-C_i^{\mathrm{mkt}}\bigr)^2
//! $$
//!
//! Reference: Kim (2021), arXiv:2101.11001

mod coordinates;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use crate::OptionQuote;
use crate::OptionType;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::Regularization;
use crate::calibration::clip_negative;
use crate::calibration::least_squares::LeastSquaresProblem;
use crate::calibration::least_squares::Trail;
use crate::calibration::least_squares::unscaled_cosines;
use crate::calibration::levy::DOMAIN_MARGIN;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::check_finite_start;
use crate::calibration::quote::validate_quotes;
use crate::calibration::reseat::reseat;
use crate::calibration::reseat::solve_reseated;
use crate::calibration::scale_columns;
use crate::calibration::stencil::derivative;
use crate::calibration::stencil::step;
use crate::pricing::cf_quadrature::Rule;
use crate::pricing::cf_quadrature::Walk;
use crate::pricing::cgmysv::CgmysvModel;
use crate::pricing::cgmysv::CgmysvParams;
use crate::pricing::fourier::LewisPricer;
use crate::traits::ToModel;

impl ToModel for Calibrated<CgmysvParams> {
  type Model = CgmysvModel;

  fn to_model(&self) -> CgmysvModel {
    CgmysvModel {
      params: self.params.clone(),
    }
  }
}

/// CGMYSV fit with λ₊ ≥ 1.01. The feasible ranges of κ and ζ depend on the longest expiry.
#[derive(Clone, Debug)]
pub struct CgmysvCalibrator {
  s: f64,
  r: f64,
  q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// `None` starts from (0.5, 20, 5, 1, 0.05, 0.3, −1, 0.01); a start is clamped to the bounds.
  pub start: Option<CgmysvParams>,
  /// Levenberg–Marquardt knobs; `regularization` pulls `(α, λ₊, λ₋, κ, η, ζ, ρ, v0)`.
  pub options: CalibrationOptions,
}

impl CgmysvCalibrator {
  /// Panics unless `s` is finite and positive and `r`, `q` finite; `calibrate` checks the quotes.
  pub fn new(s: f64, r: f64, q: f64, quotes: Vec<OptionQuote>) -> Self {
    assert_spot_and_rates(s, r, q);
    Self {
      s,
      r,
      q,
      quotes,
      start: None,
      options: CalibrationOptions::default(),
    }
  }

  /// Spot price used to form forwards at each expiry.
  pub fn s(&self) -> f64 {
    self.s
  }

  /// Risk-free rate used for discounting.
  pub fn r(&self) -> f64 {
    self.r
  }

  /// Continuous dividend yield entering the forward price.
  pub fn q(&self) -> f64 {
    self.q
  }

  /// Panics unless the start is finite, λ₊ > 1 and the first moment exists at all valid expiries.
  pub fn with_start(mut self, start: CgmysvParams) -> Self {
    check_start(&start, last_expiry(&self.quotes)).unwrap_or_else(|e| panic!("{e}"));
    self.start = Some(start);
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

const N_PARAMS: usize = 8;

/// `[alpha, lambda_plus, lambda_minus, kappa, eta, zeta, rho, v0]`, the optimiser's order.
fn to_cgmysv_params(p: &[f64]) -> CgmysvParams {
  CgmysvParams {
    alpha: p[0],
    lambda_plus: p[1],
    lambda_minus: p[2],
    kappa: p[3],
    eta: p[4],
    zeta: p[5],
    rho: p[6],
    v0: p[7],
  }
}

fn to_vec(p: &CgmysvParams) -> Vec<f64> {
  vec![
    p.alpha,
    p.lambda_plus,
    p.lambda_minus,
    p.kappa,
    p.eta,
    p.zeta,
    p.rho,
    p.v0,
  ]
}

const NAMES: [&str; N_PARAMS] = [
  "alpha",
  "lambda_plus",
  "lambda_minus",
  "kappa",
  "eta",
  "zeta",
  "rho",
  "v0",
];

fn last_expiry(quotes: &[OptionQuote]) -> f64 {
  quotes
    .iter()
    .map(|q| q.tau)
    .filter(|t| t.is_finite())
    .fold(0.0, f64::max)
}

fn check_start(p: &CgmysvParams, tau: f64) -> Result<(), QuantError> {
  let fields = NAMES.into_iter().zip(to_vec(p)).collect::<Vec<_>>();
  check_finite_start(&fields)?;
  if p.lambda_plus <= 1.0 {
    let got = p.lambda_plus;
    return Err(QuantError::invalid(
      "start",
      format!("lambda_plus must satisfy `lambda_plus > 1.0`, got lambda_plus = {got:?}"),
    ));
  }
  let limit = p.explosion_time(coordinates::moment_rate(p));
  if limit.is_nan() || tau >= limit {
    return Err(QuantError::invalid(
      "start",
      format!(
        "last expiry must precede the first moment explosion at {limit:?}, got tau = {tau:?}"
      ),
    ));
  }
  Ok(())
}

fn default_params() -> Vec<f64> {
  vec![0.5, 20.0, 5.0, 1.0, 0.05, 0.3, -1.0, 0.01]
}

fn param_bounds() -> [(f64, f64); N_PARAMS] {
  [
    (0.01, 1.999),                // alpha
    (1.0 + DOMAIN_MARGIN, 100.0), // lambda_plus
    (0.1, 100.0),                 // lambda_minus
    (0.01, 10.0),                 // kappa
    (0.001, 1.0),                 // eta
    (0.01, 5.0),                  // zeta
    (-5.0, 5.0),                  // rho
    (0.0001, 0.5),                // v0
  ]
}

fn project(p: &mut [f64]) {
  let bounds = param_bounds();
  for (v, (lo, hi)) in p.iter_mut().zip(bounds.iter()) {
    *v = v.clamp(*lo, *hi);
  }
}

/// Price a European call using the CGMYSV characteristic function via Lewis (2001).
fn fourier_call_price(
  params: &CgmysvParams,
  s: f64,
  k: f64,
  r: f64,
  q: f64,
  t: f64,
  walk: &mut Walk<'_, Rule>,
) -> f64 {
  let model = CgmysvModel {
    params: params.clone(),
  };
  LewisPricer::price_call_walk(&model, s, k, r, q, t, walk)
}

// The model, the query and the quadrature walk the fit reuses.
#[allow(clippy::too_many_arguments)]
fn fourier_option_price(
  params: &CgmysvParams,
  s: f64,
  k: f64,
  r: f64,
  q: f64,
  t: f64,
  option_type: OptionType,
  walk: &mut Walk<'_, Rule>,
) -> f64 {
  let call = fourier_call_price(params, s, k, r, q, t, walk);
  match option_type {
    OptionType::Call => call,
    OptionType::Put => clip_negative(call - s * (-q * t).exp() + k * (-r * t).exp()),
  }
}

impl crate::traits::Calibrator for CgmysvCalibrator {
  type Params = CgmysvParams;
  type Output = Calibrated<CgmysvParams>;
  type Error = QuantError;

  /// A start overrides `self.start`. Returns `InvalidInput` for a nonfinite start, λ₊ ≤ 1 or a first
  /// moment explosion by the last quote, `Optimizer` for an unevaluable fit, or an options error.
  fn calibrate(
    &self,
    initial: Option<CgmysvParams>,
  ) -> Result<Calibrated<CgmysvParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let start = initial.or_else(|| self.start.clone());
    if let Some(start) = &start {
      check_start(start, last_expiry(&self.quotes))?;
    }
    let mut params = start.map_or_else(default_params, |start| to_vec(&start));
    project(&mut params);
    let lm = self.options.lm(true, N_PARAMS)?;
    let (mut solution, iterations, stop) = solve_reseated(
      CgmysvProblem::new(self, params),
      &lm,
      |fitted| fitted.reseated(lm.regularization.as_ref()),
      |fitted, start| CgmysvProblem {
        params: start,
        ..fitted
      },
    );
    let fitted = solution.problem();
    let model = fitted.compute_model_prices();
    let (fitted, report) = solution.repriced(&model, |p| &p.market);
    let fit = report.calibrated(
      fitted.values(),
      &fitted.market,
      &model,
      self.options.loss_metrics,
      fitted.trail.into_entries(),
    )?;
    let fit = fit.with_iterations(iterations);
    Ok(match stop {
      Some(j) => fit.at_bound(NAMES[j], &fitted.market),
      None => fit,
    })
  }
}

struct CgmysvProblem<'a> {
  calibrator: &'a CgmysvCalibrator,
  /// Box coordinates before the maturity-dependent rescaling of κ and ζ.
  params: Vec<f64>,
  tau: f64,
  market: Vec<f64>,
  trail: Trail<CgmysvParams>,
}

impl<'a> CgmysvProblem<'a> {
  fn new(calibrator: &'a CgmysvCalibrator, params: Vec<f64>) -> Self {
    let tau = last_expiry(&calibrator.quotes);
    Self {
      calibrator,
      params: coordinates::coordinates(&params, tau),
      tau,
      market: calibrator.quotes.iter().map(|quote| quote.price).collect(),
      trail: Trail::negated(),
    }
  }

  fn values(&self) -> CgmysvParams {
    coordinates::values(&self.params, self.tau)
  }

  fn price(&self, params: &CgmysvParams, quote: &OptionQuote, walk: &mut Walk<'_, Rule>) -> f64 {
    let CgmysvCalibrator { s, r, q, .. } = *self.calibrator;
    let (k, tau) = (quote.strike, quote.tau);
    fourier_option_price(params, s, k, r, q, tau, quote.option_type, walk)
  }

  fn compute_model_prices(&self) -> Vec<f64> {
    let p = self.values();
    let quotes = self.calibrator.quotes.iter();
    quotes
      .map(|quote| self.price(&p, quote, &mut Walk::Adaptive))
      .collect()
  }

  /// Before logistic scaling. Replaying the same quadrature rules on the feasible clock
  /// coordinates keeps the stencil away from both a change of rule and an infinite moment.
  fn difference_jacobian(&self, scale: f64) -> Array2<f64> {
    let quotes = &self.calibrator.quotes;
    let at = self.values();
    let rules = quotes.iter().map(|quote| {
      let mut rules = Vec::new();
      self.price(&at, quote, &mut Walk::Record(&mut rules));
      rules
    });
    let rules = rules.collect::<Vec<_>>();
    let mut jacobian = Array2::zeros((quotes.len(), N_PARAMS));
    let columns = jacobian.columns_mut().into_iter().zip(param_bounds());
    for (j, (mut column, bounds)) in columns.enumerate() {
      let x = self.params[j];
      column.assign(&derivative(x, scale * step(x), bounds, |value| {
        let mut moved = self.params.clone();
        moved[j] = value;
        let moved = coordinates::values(&moved, self.tau);
        let replay = quotes.iter().zip(&rules);
        Array1::from_iter(
          replay.map(|(quote, rules)| self.price(&moved, quote, &mut Walk::Replay(rules.iter()))),
        )
      }));
    }
    jacobian
  }

  /// Each saturated coordinate the cost pulls inward restarts inside the feasible box.
  fn reseated(&mut self, pull: Option<&Regularization>) -> Option<(Vec<f64>, usize)> {
    let jacobian = self.difference_jacobian(1.0);
    let cosines = unscaled_cosines(
      self,
      jacobian,
      |p| coordinates::jacobian(&p.params, p.tau),
      pull,
    )?;
    let bounds = param_bounds();
    let place = self.params.iter().zip(bounds);
    let mut units = place
      .map(|(&v, (lo, hi))| (v - lo) / (hi - lo))
      .collect::<Vec<_>>();
    let first = reseat(&mut units, &cosines)?;
    let values = units
      .iter()
      .zip(bounds)
      .map(|(&unit, (lo, hi))| lo + (hi - lo) * unit);
    Some((values.collect(), first))
  }

  /// Slopes of the logistic map onto the rectangular box before coupling κ and ζ.
  fn logistic_factors(&self) -> impl Iterator<Item = f64> + '_ {
    let bounds = self.params.iter().zip(param_bounds());
    bounds.map(|(&value, (lower, upper))| (value - lower) * (upper - value) / (upper - lower))
  }
}

impl LeastSquaresProblem for CgmysvProblem<'_> {
  fn set_params(&mut self, params: ArrayView1<f64>) {
    self.params = params
      .iter()
      .zip(param_bounds())
      .map(|(&coordinate, (lower, upper))| lower + (upper - lower) / (1.0 + (-coordinate).exp()))
      .collect();
  }

  fn params(&self) -> Array1<f64> {
    // Smooth bounds avoid flat projected steps along weakly identified directions.
    // The interior margin also permits a finite start at either physical bound.
    Array1::from_iter(
      self
        .params
        .iter()
        .zip(param_bounds())
        .map(|(&value, (lower, upper))| {
          let margin = (upper - lower) * coordinates::INTERIOR;
          let value = value.clamp(lower + margin, upper - margin);
          ((value - lower) / (upper - value)).ln()
        }),
    )
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let model_prices = self.compute_model_prices();
    let rows = self.market.iter().zip(&model_prices);
    let residuals = Array1::from_iter(rows.map(|(market, model)| model - market));
    let options = &self.calibrator.options;
    let params = self.values();
    self.trail.stage(
      options,
      &self.market,
      &model_prices,
      &params,
      residuals.view(),
    );
    Some(residuals)
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let mut jacobian = self.difference_jacobian(1.0);
    for (j, slope) in self.logistic_factors().enumerate() {
      jacobian.column_mut(j).mapv_inplace(|v| v * slope);
    }
    Some(jacobian)
  }

  fn accept(&mut self) {
    self.trail.accept();
  }

  fn natural_params(&self) -> Vec<f64> {
    to_vec(&self.values())
  }

  fn natural_jacobian(&self) -> Array2<f64> {
    let slopes = Array1::from_iter(self.logistic_factors());
    scale_columns(coordinates::jacobian(&self.params, self.tau), slopes.view())
  }
}

#[cfg(test)]
mod tests;
