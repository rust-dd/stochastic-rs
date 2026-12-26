//! Hull-White calibration to a European swaption vol grid, least squares between Jamshidian
//! Hull-White prices and Black-76 ATM prices:
//!
//! $$
//! (\hat a,\hat\sigma)=\arg\min_{a,\sigma}
//!   \sum_{i} w_i\bigl(V^{HW}_i(a,\sigma)-V^{B76}_i(\sigma^{mkt}_i)\bigr)^2
//! $$
//!
//! Reference: Brigo & Mercurio (2006), 2nd ed., §3.3.2, §3.11, DOI 10.1007/978-3-540-34604-3

use std::convert::Infallible;

use basin::CostFunction;
use stochastic_rs_distributions::RealExt;

use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::Regularization;
use crate::calibration::nelder_mead_fit;
use crate::calibration::quote::check_finite_start;
use crate::calibration::start_vertex;
use crate::curves::DiscountCurve;
use crate::instruments::option::caplet::black_forward_caplet;
use crate::instruments::option::jamshidian::price_jamshidian_hull_white;
use crate::instruments::option::types::SwaptionDirection;
use crate::lattice::short_rate::HullWhiteTreeModel;
use crate::traits::ToShortRateModel;

/// Single European swaption quote entered as a market Black-76 volatility.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SwaptionQuote {
  /// Time from valuation to exercise in years.
  pub tau: f64,
  /// Swap tenor in years (from exercise to final maturity).
  pub tenor: f64,
  /// Black-76 at-the-money-forward volatility.
  pub black_vol: f64,
  /// Fixed-leg accrual convention in years (e.g., 0.5 for semi-annual).
  pub fixed_accrual: f64,
  /// Payer / receiver direction.
  pub direction: SwaptionDirection,
  /// Optional quote weight; defaults to 1.0 if `None`.
  pub weight: Option<f64>,
}

impl SwaptionQuote {
  /// Time and tenor are in years. A missing weight gives this quote unit weight.
  pub const fn new(
    tau: f64,
    tenor: f64,
    black_vol: f64,
    fixed_accrual: f64,
    direction: SwaptionDirection,
    weight: Option<f64>,
  ) -> Self {
    Self {
      tau,
      tenor,
      black_vol,
      fixed_accrual,
      direction,
      weight,
    }
  }
}

/// `InvalidQuote` for a `tau`, tenor or accrual not finite and `> 0`, a vol or weight not finite
/// and `≥ 0`, over 100,000 payments or a negative or NaN swap rate; no quote is `InsufficientData`.
pub(crate) fn validate_swaption_quotes(
  quotes: &[SwaptionQuote],
  curve: &DiscountCurve<f64>,
) -> Result<(), QuantError> {
  if quotes.is_empty() {
    return Err(QuantError::InsufficientData {
      what: "swaption quotes",
      needed: 1,
      got: 0,
    });
  }
  for (index, quote) in quotes.iter().enumerate() {
    let fields = [
      ("tau", quote.tau, true),
      ("tenor", quote.tenor, true),
      ("fixed_accrual", quote.fixed_accrual, true),
      ("black_vol", quote.black_vol, false),
      ("weight", quote.weight.unwrap_or(1.0), false),
    ];
    for (name, value, positive) in fields {
      let ok = value.is_finite() && if positive { value > 0.0 } else { value >= 0.0 };
      if !ok {
        let bound = if positive { "> 0.0" } else { ">= 0.0" };
        let reason = format!(
          "{name} must satisfy `{name}.is_finite() && {name} {bound}`, got {name} = {value:?}"
        );
        return Err(QuantError::InvalidQuote { index, reason });
      }
    }
    let n_payments = payment_count(quote);
    if n_payments > MAX_PAYMENTS {
      let reason = format!(
        "fixed_accrual implies {n_payments} fixed payments, above the cap of {MAX_PAYMENTS}"
      );
      return Err(QuantError::InvalidQuote { index, reason });
    }
    let fair_rate = market_swaption(quote, curve, 1.0).fair_rate;
    if fair_rate.is_nan() || fair_rate < 0.0 {
      let reason = format!(
        "fair_rate must satisfy `fair_rate >= 0.0`, as Black-76 prices no negative forward, got fair_rate = {fair_rate:?}"
      );
      return Err(QuantError::InvalidQuote { index, reason });
    }
  }
  Ok(())
}

/// Cap on a quote's fixed payments, so an absurd `fixed_accrual` is refused, not walked.
const MAX_PAYMENTS: usize = 100_000;

/// Fixed payments of a quote's swap: tenor over the accrual, rounded, at least one.
pub(crate) fn payment_count(quote: &SwaptionQuote) -> usize {
  let payments_per_year = (1.0 / quote.fixed_accrual).round();
  ((quote.tenor * payments_per_year).round() as usize).max(1)
}

/// Market side of one quote: the forward swap and its Black-76 price.
#[derive(Debug, Clone)]
pub(crate) struct MarketSwaption {
  pub(crate) fair_rate: f64,
  pub(crate) coupon_times: Vec<f64>,
  pub(crate) accrual: f64,
  pub(crate) market_price: f64,
}

/// The one swap schedule every swaption calibrator and the quote validation price on.
pub(crate) fn market_swaption(
  quote: &SwaptionQuote,
  curve: &DiscountCurve<f64>,
  notional: f64,
) -> MarketSwaption {
  let n_payments = payment_count(quote);
  let accrual = quote.tenor / n_payments as f64;
  let coupon_times: Vec<f64> = (1..=n_payments)
    .map(|k| quote.tau + accrual * k as f64)
    .collect();
  let annuity: f64 = coupon_times
    .iter()
    .map(|&t| curve.discount_factor(t) * accrual)
    .sum::<f64>()
    * notional;
  let p_exp = curve.discount_factor(quote.tau);
  let p_end = curve.discount_factor(*coupon_times.last().expect("non-empty"));
  let fair_rate = (p_exp - p_end) / (annuity / notional).max(1e-14);
  let market_price =
    annuity * black_forward_caplet(fair_rate, fair_rate, quote.tau, quote.black_vol);
  MarketSwaption {
    fair_rate,
    coupon_times,
    accrual,
    market_price,
  }
}

/// `Σ (wᵢ·modelᵢ − wᵢ·marketᵢ)²`: the swaption objective, while `rmse()` stays on the raw prices.
pub(crate) fn weighted_sse(quotes: &[SwaptionQuote], market: &[f64], model: &[f64]) -> f64 {
  quotes
    .iter()
    .zip(market.iter().zip(model))
    .map(|(quote, (q, m))| {
      let w = quote.weight.unwrap_or(1.0);
      (w * m - w * q).powi(2)
    })
    .sum()
}

/// Hull–White parameters; the tree inputs only shape the model `to_short_rate_model` returns.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HullWhiteParams {
  /// Mean reversion speed $a$.
  pub mean_reversion: f64,
  /// Short-rate volatility $\sigma$.
  pub sigma: f64,
  /// Time-0 short rate of the tree model; fixed during the fit.
  pub initial_rate: f64,
  /// Constant drift offset of the tree model; fixed during the fit.
  pub theta: f64,
}

impl HullWhiteParams {
  /// The fit varies mean reversion and volatility, keeping the tree rates fixed.
  pub const fn new(mean_reversion: f64, sigma: f64, initial_rate: f64, theta: f64) -> Self {
    Self {
      mean_reversion,
      sigma,
      initial_rate,
      theta,
    }
  }

  fn fields(&self) -> [(&'static str, f64); 4] {
    [
      ("mean_reversion", self.mean_reversion),
      ("sigma", self.sigma),
      ("initial_rate", self.initial_rate),
      ("theta", self.theta),
    ]
  }
}

impl ToShortRateModel for Calibrated<HullWhiteParams> {
  type Model = HullWhiteTreeModel<f64>;

  fn to_short_rate_model(&self) -> Self::Model {
    HullWhiteTreeModel::new(self.params)
  }
}

/// Hull–White `(a, σ)` against a swaption grid priced by Jamshidian's decomposition on `curve`.
/// The objective, history and fit all use `max(|x|, 1e-6)` for each fitted parameter.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HullWhiteSwaptionCalibrator<'a> {
  /// Market observations entering the calibration objective.
  pub quotes: &'a [SwaptionQuote],
  /// Term structure used to discount the calibration instruments.
  pub curve: &'a DiscountCurve<f64>,
  pub(crate) notional: f64,
  pub(crate) start: HullWhiteParams,
  /// Nelder–Mead: `max_iterations` (default 400), `tolerance` its spread; pull `(a, σ)`, and
  /// `patience` is `Unsupported`.
  pub options: CalibrationOptions,
}

impl<'a> HullWhiteSwaptionCalibrator<'a> {
  /// `start` carries the tree inputs (`initial_rate`, `theta`) and the first `(a, σ)`; panics
  /// unless `notional > 0` and the start is finite.
  pub fn new(
    quotes: &'a [SwaptionQuote],
    curve: &'a DiscountCurve<f64>,
    notional: f64,
    start: HullWhiteParams,
  ) -> Self {
    assert!(
      notional.is_finite() && notional > 0.0,
      "notional must satisfy `notional.is_finite() && notional > 0.0`, got notional = {notional:?}"
    );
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
    /// Notional used consistently for all quotes.
    notional: f64 => with_notional,
    /// Hull–White parameters used to start the optimizer.
    start: HullWhiteParams => with_start,
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

impl crate::traits::Calibrator for HullWhiteSwaptionCalibrator<'_> {
  type Params = HullWhiteParams;
  type Output = Calibrated<HullWhiteParams>;
  type Error = QuantError;

  /// A start replaces `self.start` whole, tree inputs included; `InvalidInput` unless it is finite,
  /// and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<HullWhiteParams>) -> Result<Self::Output, QuantError> {
    let start = initial.unwrap_or(self.start);
    check_finite_start(&start.fields())?;
    validate_swaption_quotes(self.quotes, self.curve)?;
    let problem = HullWhiteCost {
      quotes: self.quotes.to_vec(),
      curve_points: serialize_curve(self.curve),
      notional: self.notional,
      regularization: self.options.regularization_for(2)?,
    };
    let (a0, s0) = (start.mean_reversion, start.sigma);
    let step = |x: f64| start_vertex(x, 1.5);
    let simplex = vec![vec![a0, s0], vec![step(a0), s0], vec![a0, step(s0)]];
    nelder_mead_fit(problem.clone(), simplex, &self.options, 400, |x| {
      let [mean_reversion, sigma] = HullWhiteCost::params(x);
      let (market, model) = problem.price_series(mean_reversion, sigma);
      let params = HullWhiteParams {
        mean_reversion,
        sigma,
        ..start
      };
      (params, market, model)
    })
  }
}

#[derive(Clone)]
struct HullWhiteCost {
  quotes: Vec<SwaptionQuote>,
  curve_points: CurveSnapshot,
  notional: f64,
  regularization: Option<Regularization>,
}

impl HullWhiteCost {
  fn params(x: &[f64]) -> [f64; 2] {
    [x[0], x[1]].map(|v| v.abs().max_or_nan(1e-6))
  }

  fn curve(&self) -> DiscountCurve<f64> {
    self.curve_points.rebuild()
  }

  fn price_series(&self, a: f64, sigma: f64) -> (Vec<f64>, Vec<f64>) {
    let curve = self.curve();
    let mut model_prices = Vec::with_capacity(self.quotes.len());
    let mut market_prices = Vec::with_capacity(self.quotes.len());
    for quote in &self.quotes {
      let market = market_swaption(quote, &curve, self.notional);
      let accrual_factors = vec![market.accrual; market.coupon_times.len()];

      let model_price = price_jamshidian_hull_white(
        quote.direction,
        market.fair_rate,
        self.notional,
        quote.tau,
        &market.coupon_times,
        &accrual_factors,
        a,
        sigma,
        &curve,
      );

      model_prices.push(model_price);
      market_prices.push(market.market_price);
    }
    (market_prices, model_prices)
  }
}

impl CostFunction for HullWhiteCost {
  type Param = Vec<f64>;
  type Output = f64;
  type Error = Infallible;

  fn cost(&self, x: &Self::Param) -> Result<f64, Self::Error> {
    let [a, sigma] = Self::params(x);
    let (market_prices, model_prices) = self.price_series(a, sigma);
    let loss = weighted_sse(&self.quotes, &market_prices, &model_prices);
    let penalty = self
      .regularization
      .as_ref()
      .map_or(0.0, |reg| reg.penalty(&[a, sigma]));
    Ok(loss + penalty)
  }
}

#[derive(Debug, Clone)]
pub(crate) struct CurveSnapshot {
  times: Vec<f64>,
  rates: Vec<f64>,
  method: crate::curves::InterpolationMethod,
}

impl CurveSnapshot {
  pub(crate) fn rebuild(&self) -> DiscountCurve<f64> {
    let times = ndarray::Array1::from(self.times.clone());
    let rates = ndarray::Array1::from(self.rates.clone());
    DiscountCurve::from_zero_rates(times.view(), rates.view(), self.method)
  }
}

pub(crate) fn serialize_curve(curve: &DiscountCurve<f64>) -> CurveSnapshot {
  let points = curve.points();
  let times: Vec<f64> = points.iter().map(|p| p.time).collect();
  let rates: Vec<f64> = points
    .iter()
    .map(|p| -p.discount_factor.ln() / p.time)
    .collect();
  CurveSnapshot {
    times,
    rates,
    method: curve.method(),
  }
}

#[cfg(test)]
mod cost_tests;

#[cfg(test)]
mod tests;
