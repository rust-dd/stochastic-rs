//! Black–Karasinski reprices each quote on a [`BlackKarasinskiTree`] snapped to its levels, G2++ by
//! Brigo & Mercurio's exact European; both fit Black-76 at-the-money-forward prices by Nelder–Mead.
//!
//! Reference: Brigo & Mercurio (2006), 2nd ed., §3.5 and §4.2, DOI 10.1007/978-3-540-34604-3
//! Reference: Hull & White (1994), J. Deriv. 2(1), 7–16, DOI 10.3905/jod.1994.407902

use std::convert::Infallible;

use basin::CostFunction;
use stochastic_rs_distributions::RealExt;

use super::hw_swaption::CurveSnapshot;
use super::hw_swaption::MarketSwaption;
use super::hw_swaption::SwaptionQuote;
use super::hw_swaption::market_swaption;
use super::hw_swaption::serialize_curve;
use super::hw_swaption::validate_swaption_quotes;
use super::hw_swaption::weighted_sse;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::Regularization;
use crate::calibration::nelder_mead_fit;
use crate::calibration::periodic_map;
use crate::calibration::quote::check_finite_start;
use crate::calibration::start_vertex;
use crate::curves::DiscountCurve;
use crate::instruments::option::bermudan::BermudanSwaption;
use crate::instruments::option::types::ExerciseSchedule;
use crate::instruments::option::types::TreeCouponSchedule;
use crate::lattice::short_rate::BlackKarasinskiTree;
use crate::lattice::short_rate::BlackKarasinskiTreeModel;
use crate::lattice::short_rate::G2ppTreeModel;
use crate::traits::ToShortRateModel;

mod g2pp_european;

use g2pp_european::g2pp_european_swaption;

/// Tree horizon, step count and the one-exercise swaption snapped to it.
fn tree_swaption(
  quote: &SwaptionQuote,
  market: &MarketSwaption,
  notional: f64,
  steps_per_year: usize,
) -> (f64, usize, BermudanSwaption<f64>) {
  let horizon = quote.tau + quote.tenor;
  let steps = ((horizon * steps_per_year as f64).round() as usize).max(1);
  let dt = horizon / steps as f64;
  let level = |t: f64| ((t / dt).round() as usize).min(steps);
  let exercise = ExerciseSchedule::new(vec![level(quote.tau)]);
  let coupons = TreeCouponSchedule::new(
    market.coupon_times.iter().map(|&t| level(t)).collect(),
    vec![market.accrual; market.coupon_times.len()],
  );
  (
    horizon,
    steps,
    BermudanSwaption::new(
      quote.direction,
      market.fair_rate,
      notional,
      exercise,
      coupons,
    ),
  )
}

fn assert_notional(notional: f64) {
  assert!(
    notional.is_finite() && notional > 0.0,
    "notional must satisfy `notional.is_finite() && notional > 0.0`, got notional = {notional:?}"
  );
}

fn assert_tree_inputs(notional: f64, steps_per_year: usize) {
  assert_notional(notional);
  assert!(
    steps_per_year > 0,
    "steps_per_year must satisfy `steps_per_year > 0`, got steps_per_year = {steps_per_year:?}"
  );
}

/// Black–Karasinski parameters; the two rates shape the tree the fit prices on and stay fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BlackKarasinskiParams {
  /// Mean reversion of the log-rate.
  pub mean_reversion: f64,
  /// Volatility of the log-rate.
  pub sigma: f64,
  /// Time-0 short rate of the tree model; fixed during the fit.
  pub initial_rate: f64,
  /// Long-run level the log-rate reverts to, in rate units; fixed during the fit.
  pub long_run_rate: f64,
}

impl BlackKarasinskiParams {
  /// Both fixed rates are in rate units, before the tree takes their logarithms.
  pub const fn new(mean_reversion: f64, sigma: f64, initial_rate: f64, long_run_rate: f64) -> Self {
    Self {
      mean_reversion,
      sigma,
      initial_rate,
      long_run_rate,
    }
  }

  /// `InvalidInput { what: "start" }` unless every field is finite and both rates positive.
  fn check(&self) -> Result<(), QuantError> {
    let rates = [
      ("initial_rate", self.initial_rate),
      ("long_run_rate", self.long_run_rate),
    ];
    check_finite_start(&[
      ("mean_reversion", self.mean_reversion),
      ("sigma", self.sigma),
    ])?;
    check_finite_start(&rates)?;
    match rates.into_iter().find(|&(_, rate)| rate <= 0.0) {
      Some((name, rate)) => Err(QuantError::invalid(
        "start",
        format!("{name} must satisfy `{name} > 0.0`, got {name} = {rate:?}"),
      )),
      None => Ok(()),
    }
  }
}

impl ToShortRateModel for Calibrated<BlackKarasinskiParams> {
  type Model = BlackKarasinskiTreeModel<f64>;

  fn to_short_rate_model(&self) -> Self::Model {
    BlackKarasinskiTreeModel::new(self.params)
  }
}

/// Black–Karasinski `(a, σ)` of `d ln r = a (ln θ − ln r) dt + σ dW` against a swaption grid.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BlackKarasinskiSwaptionCalibrator<'a> {
  /// Market observations entering the calibration objective.
  pub quotes: &'a [SwaptionQuote],
  /// Term structure used to discount the calibration instruments.
  pub curve: &'a DiscountCurve<f64>,
  pub(crate) notional: f64,
  pub(crate) steps_per_year: usize,
  pub(crate) start: BlackKarasinskiParams,
  /// Nelder–Mead: `max_iterations` (default 400), `tolerance` its spread; pull `(a, σ)`, and
  /// `patience` is `Unsupported`.
  pub options: CalibrationOptions,
}

impl<'a> BlackKarasinskiSwaptionCalibrator<'a> {
  /// Panics unless `notional > 0`, `steps_per_year > 0`, and the start is finite, its rates > 0.
  pub fn new(
    quotes: &'a [SwaptionQuote],
    curve: &'a DiscountCurve<f64>,
    notional: f64,
    steps_per_year: usize,
    start: BlackKarasinskiParams,
  ) -> Self {
    assert_tree_inputs(notional, steps_per_year);
    start.check().unwrap_or_else(|e| panic!("{e}"));
    Self {
      quotes,
      curve,
      notional,
      steps_per_year,
      start,
      options: CalibrationOptions::default(),
    }
  }

  checked_inputs! {
    |p| Self {
      options: p.options,
      ..Self::new(p.quotes, p.curve, p.notional, p.steps_per_year, p.start)
    };
    /// Principal used to scale the cash flows.
    notional: f64 => with_notional,
    /// Tree levels per year.
    steps_per_year: usize => with_steps_per_year,
    /// Model parameters used to start the tree calibration.
    start: BlackKarasinskiParams => with_start,
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }

  fn cost(
    &self,
    start: &BlackKarasinskiParams,
    regularization: Option<Regularization>,
  ) -> BlackKarasinskiCost {
    BlackKarasinskiCost {
      quotes: self.quotes.to_vec(),
      curve_points: serialize_curve(self.curve),
      notional: self.notional,
      initial_rate: start.initial_rate,
      long_run_rate: start.long_run_rate,
      steps_per_year: self.steps_per_year,
      regularization,
    }
  }
}

impl crate::traits::Calibrator for BlackKarasinskiSwaptionCalibrator<'_> {
  type Params = BlackKarasinskiParams;
  type Output = Calibrated<BlackKarasinskiParams>;
  type Error = QuantError;

  /// A start replaces `self.start` whole, the two rates included; `InvalidInput` unless it is
  /// finite with positive rates, and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<BlackKarasinskiParams>) -> Result<Self::Output, QuantError> {
    let start = initial.unwrap_or(self.start);
    start.check()?;
    validate_swaption_quotes(self.quotes, self.curve)?;
    let problem = self.cost(&start, self.options.regularization_for(2)?);
    let (a0, s0) = (start.mean_reversion, start.sigma);
    let step = |x: f64| start_vertex(x, 1.5);
    let simplex = vec![vec![a0, s0], vec![step(a0), s0], vec![a0, step(s0)]];
    nelder_mead_fit(problem.clone(), simplex, &self.options, 400, |x| {
      let (mean_reversion, sigma) = (x[0].abs().max_or_nan(1e-6), x[1].abs().max_or_nan(1e-6));
      let (market, model) = problem.price_series(mean_reversion, sigma);
      let params = BlackKarasinskiParams {
        mean_reversion,
        sigma,
        ..start
      };
      (params, market, model)
    })
  }
}

#[derive(Clone)]
struct BlackKarasinskiCost {
  quotes: Vec<SwaptionQuote>,
  curve_points: CurveSnapshot,
  notional: f64,
  initial_rate: f64,
  long_run_rate: f64,
  steps_per_year: usize,
  regularization: Option<Regularization>,
}

impl BlackKarasinskiCost {
  /// The market's prices and the model's, NaN where `a` or `σ` is not finite: the tree refuses it,
  /// and the simplex reads the NaN cost as no model.
  fn price_series(&self, a: f64, sigma: f64) -> (Vec<f64>, Vec<f64>) {
    let curve = self.curve_points.rebuild();
    let model = (a.is_finite() && sigma.is_finite()).then(|| {
      BlackKarasinskiTreeModel::new(BlackKarasinskiParams {
        mean_reversion: a,
        sigma,
        initial_rate: self.initial_rate,
        long_run_rate: self.long_run_rate,
      })
    });
    let mut model_prices = Vec::with_capacity(self.quotes.len());
    let mut market_prices = Vec::with_capacity(self.quotes.len());
    for quote in &self.quotes {
      let market = market_swaption(quote, &curve, self.notional);
      let price = model.as_ref().map_or(f64::NAN, |model| {
        let (horizon, steps, swaption) =
          tree_swaption(quote, &market, self.notional, self.steps_per_year);
        swaption.npv(&BlackKarasinskiTree::new(model.clone(), horizon, steps))
      });
      model_prices.push(price);
      market_prices.push(market.market_price);
    }
    (market_prices, model_prices)
  }
}

impl CostFunction for BlackKarasinskiCost {
  type Param = Vec<f64>;
  type Output = f64;
  type Error = Infallible;

  fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
    let (a, sigma) = (x[0].abs().max_or_nan(1e-6), x[1].abs().max_or_nan(1e-6));
    let (market, model) = self.price_series(a, sigma);
    let penalty = self
      .regularization
      .as_ref()
      .map_or(0.0, |reg| reg.penalty(&[a, sigma]));
    Ok(weighted_sse(&self.quotes, &market, &model) + penalty)
  }
}

/// G2++ `(a, b, σ, η, ρ)` and the shift `phi` the fit prices on and keeps fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct G2ppParams {
  /// Reversion speed of the first Gaussian factor.
  pub mean_reversion_x: f64,
  /// Reversion speed of the second Gaussian factor.
  pub mean_reversion_y: f64,
  /// Volatility of the first Gaussian factor.
  pub sigma_x: f64,
  /// Volatility of the second Gaussian factor.
  pub sigma_y: f64,
  /// Correlation between the driving innovations.
  pub rho: f64,
  /// Constant shift φ with both factors started at zero; fixed during the fit.
  pub phi: f64,
}

impl G2ppParams {
  /// The fit varies both reversions, both volatilities and their correlation at fixed `phi`.
  pub const fn new(
    mean_reversion_x: f64,
    mean_reversion_y: f64,
    sigma_x: f64,
    sigma_y: f64,
    rho: f64,
    phi: f64,
  ) -> Self {
    Self {
      mean_reversion_x,
      mean_reversion_y,
      sigma_x,
      sigma_y,
      rho,
      phi,
    }
  }

  fn fields(&self) -> [(&'static str, f64); 6] {
    [
      ("mean_reversion_x", self.mean_reversion_x),
      ("mean_reversion_y", self.mean_reversion_y),
      ("sigma_x", self.sigma_x),
      ("sigma_y", self.sigma_y),
      ("rho", self.rho),
      ("phi", self.phi),
    ]
  }
}

impl ToShortRateModel for Calibrated<G2ppParams> {
  type Model = G2ppTreeModel<f64>;

  fn to_short_rate_model(&self) -> Self::Model {
    G2ppTreeModel::new(0.0, 0.0, self.params)
  }
}

/// G2++ `(a, b, σ, η, ρ)` against a swaption grid priced by Brigo & Mercurio's exact European.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct G2ppSwaptionCalibrator<'a> {
  /// Market observations entering the calibration objective.
  pub quotes: &'a [SwaptionQuote],
  /// Term structure used to discount the calibration instruments.
  pub curve: &'a DiscountCurve<f64>,
  pub(crate) notional: f64,
  pub(crate) start: G2ppParams,
  /// Nelder–Mead: `max_iterations` (default 1000), `tolerance` its relative spread; pull
  /// `(a, b, σ, η, ρ)`, and `patience` is `Unsupported`.
  pub options: CalibrationOptions,
}

impl<'a> G2ppSwaptionCalibrator<'a> {
  /// Panics unless `notional > 0` and the start is finite.
  pub fn new(
    quotes: &'a [SwaptionQuote],
    curve: &'a DiscountCurve<f64>,
    notional: f64,
    start: G2ppParams,
  ) -> Self {
    assert_notional(notional);
    check_finite_start(&start.fields()).unwrap_or_else(|e| panic!("{e}"));
    Self {
      quotes,
      curve,
      notional,
      start,
      options: CalibrationOptions::default(),
    }
  }

  checked_inputs! {
    |p| Self {
      options: p.options,
      ..Self::new(p.quotes, p.curve, p.notional, p.start)
    };
    /// Principal used to scale the cash flows.
    notional: f64 => with_notional,
    /// Model parameters used to start the tree calibration.
    start: G2ppParams => with_start,
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }

  fn cost(&self, phi: f64, regularization: Option<Regularization>) -> G2ppCost {
    G2ppCost {
      quotes: self.quotes.to_vec(),
      curve_points: serialize_curve(self.curve),
      notional: self.notional,
      phi,
      regularization,
    }
  }
}

impl crate::traits::Calibrator for G2ppSwaptionCalibrator<'_> {
  type Params = G2ppParams;
  type Output = Calibrated<G2ppParams>;
  type Error = QuantError;

  /// A start replaces `self.start` whole, `phi` included; `InvalidInput` unless it is finite,
  /// and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<G2ppParams>) -> Result<Self::Output, QuantError> {
    let start = initial.unwrap_or(self.start);
    check_finite_start(&start.fields())?;
    validate_swaption_quotes(self.quotes, self.curve)?;
    let problem = self.cost(start.phi, self.options.regularization_for(5)?);
    let x0 = [
      start.mean_reversion_x,
      start.mean_reversion_y,
      start.sigma_x,
      start.sigma_y,
      start.rho,
    ];
    let mut simplex = vec![x0.to_vec()];
    for i in 0..5 {
      let mut v = x0.to_vec();
      v[i] = if i == 4 {
        x0[4] - 0.25_f64.copysign(x0[4])
      } else {
        start_vertex(x0[i], 1.5)
      };
      simplex.push(v);
    }
    nelder_mead_fit(problem.clone(), simplex, &self.options, 1000, |x| {
      let params = problem.params(x);
      let (market, model) = problem.price_series(&params);
      (params, market, model)
    })
  }
}

#[derive(Clone)]
struct G2ppCost {
  quotes: Vec<SwaptionQuote>,
  curve_points: CurveSnapshot,
  notional: f64,
  phi: f64,
  regularization: Option<Regularization>,
}

impl G2ppCost {
  /// Positive reversions and volatilities; a correlation past ±0.999 is reflected back, since a
  /// clamp would leave the simplex a flat face to collapse on.
  fn params(&self, x: &[f64]) -> G2ppParams {
    G2ppParams {
      mean_reversion_x: x[0].abs().max_or_nan(1e-6),
      mean_reversion_y: x[1].abs().max_or_nan(1e-6),
      sigma_x: x[2].abs().max_or_nan(1e-6),
      sigma_y: x[3].abs().max_or_nan(1e-6),
      rho: periodic_map(x[4], -0.999, 0.999),
      phi: self.phi,
    }
  }

  fn price_series(&self, p: &G2ppParams) -> (Vec<f64>, Vec<f64>) {
    let curve = self.curve_points.rebuild();
    let mut model_prices = Vec::with_capacity(self.quotes.len());
    let mut market_prices = Vec::with_capacity(self.quotes.len());
    for quote in &self.quotes {
      let market = market_swaption(quote, &curve, self.notional);
      let model = g2pp_european_swaption(
        p,
        quote.direction,
        market.fair_rate,
        quote.tau,
        &market.coupon_times,
        market.accrual,
      );
      model_prices.push(self.notional * model);
      market_prices.push(market.market_price);
    }
    (market_prices, model_prices)
  }
}

impl CostFunction for G2ppCost {
  type Param = Vec<f64>;
  type Output = f64;
  type Error = Infallible;

  fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
    let p = self.params(x);
    let (market, model) = self.price_series(&p);
    let penalty = self.regularization.as_ref().map_or(0.0, |reg| {
      reg.penalty(&[
        p.mean_reversion_x,
        p.mean_reversion_y,
        p.sigma_x,
        p.sigma_y,
        p.rho,
      ])
    });
    Ok(weighted_sse(&self.quotes, &market, &model) + penalty)
  }
}

#[cfg(test)]
mod tests;
