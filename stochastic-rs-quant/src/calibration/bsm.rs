//! Black-Scholes-Merton implied-volatility calibration under the generalised carry `b`.
//!
//! $$
//! C=S_0e^{(b-r)T}N(d_1)-Ke^{-rT}N(d_2),\quad d_{1,2}=\frac{\ln(S_0/K)+(b\pm\tfrac12\sigma^2)T}{\sigma\sqrt T}
//! $$
//!
//! Reference: Merton (1973), Bell J. Econ. Manag. Sci. 4(1), 141–183, DOI 10.2307/3003143

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_distributions::RealExt;

use crate::OptionQuote;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::finite_or_nan;
use crate::calibration::least_squares::LeastSquaresProblem;
use crate::calibration::least_squares::Trail;
use crate::calibration::least_squares::solve;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::check_finite_start;
use crate::calibration::quote::validate_quotes;
use crate::pricing::bsm::BsmCoc;
use crate::pricing::bsm::BsmPricer;
use crate::pricing::fourier::BsmFourier;
use crate::traits::ModelPricer;
use crate::traits::ToModel;

/// `SabrCalibrator`'s `ALPHA_MIN`, with no upper edge for the same reason: a fit to a distressed
/// surface can sit anywhere above it.
const V_MIN: f64 = 1e-6;

/// The weight of a quote whose vega has underflowed, so its residual stays finite.
const VEGA_FLOOR: f64 = 1e-8;

impl ToModel for Calibrated<BsmParams> {
  type Model = BsmFourier;

  fn to_model(&self) -> BsmFourier {
    BsmFourier {
      sigma: self.params.sigma,
    }
  }
}

/// Constant volatility fitted to a panel of European option quotes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BsmParams {
  /// Volatility in units per square root of time.
  pub sigma: f64,
}

impl BsmParams {
  /// An annualized volatility before any projection into the fit domain.
  pub const fn new(sigma: f64) -> Self {
    Self { sigma }
  }

  /// Reflect `sigma` onto `[V_MIN, ∞)`, keeping the magnitude of a step that overshot below zero,
  /// where it would price a finite put-shaped call; a non-finite trial gives NaN.
  pub fn project_in_place(&mut self) {
    self.sigma = finite_or_nan(self.sigma).abs().max_or_nan(V_MIN);
  }

  /// [`project_in_place`](Self::project_in_place), by value.
  pub fn projected(mut self) -> Self {
    self.project_in_place();
    self
  }
}

impl From<BsmParams> for Array1<f64> {
  fn from(params: BsmParams) -> Self {
    Array1::from_vec(vec![params.sigma])
  }
}

impl From<Array1<f64>> for BsmParams {
  fn from(params: Array1<f64>) -> Self {
    BsmParams { sigma: params[0] }
  }
}

/// One volatility fitted to vanilla quotes by Levenberg–Marquardt on vega-weighted price
/// residuals, each quote priced at the carry `r − q`.
#[derive(Clone, Debug)]
pub struct BsmCalibrator {
  s: f64,
  r: f64,
  q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// Reflected onto `[1e-6, ∞)` before the first evaluation.
  pub start: BsmParams,
  /// Levenberg–Marquardt knobs; `regularization` pulls `σ`.
  pub options: CalibrationOptions,
}

impl BsmCalibrator {
  /// Panics unless `s` is finite and positive and `r`, `q` finite; `calibrate` checks the quotes.
  pub fn new(s: f64, r: f64, q: f64, quotes: Vec<OptionQuote>) -> Self {
    assert_spot_and_rates(s, r, q);
    Self {
      s,
      r,
      q,
      quotes,
      start: BsmParams { sigma: 0.2 },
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

  /// Panics unless `start.sigma` is finite; the start is stored reflected onto `[1e-6, ∞)`.
  pub fn with_start(mut self, start: BsmParams) -> Self {
    let sigma = start.sigma;
    assert!(
      sigma.is_finite(),
      "start.sigma must satisfy `start.sigma.is_finite()`, got start.sigma = {sigma:?}"
    );
    self.start = start.projected();
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

impl crate::traits::Calibrator for BsmCalibrator {
  type Params = BsmParams;
  type Output = Calibrated<BsmParams>;
  type Error = QuantError;

  /// A start replaces `self.start`; `InvalidInput` unless the one used is finite, `Optimizer` when
  /// the fit cannot evaluate it, and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<BsmParams>) -> Result<Calibrated<BsmParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let start = initial.unwrap_or(self.start);
    check_finite_start(&[("sigma", start.sigma)])?;
    let lm = self.options.lm(false, 1)?;
    let mut solution = solve(BsmProblem::new(self, start.projected()), lm);
    let fitted = solution.problem();
    let params = fitted.effective_params();
    let pricer = BsmPricer::new(params.sigma, BsmCoc::Merton1973);
    let model = self
      .quotes
      .iter()
      .map(|quote| {
        pricer.price_option(
          self.s,
          quote.strike,
          self.r,
          self.q,
          quote.tau,
          quote.option_type,
        )
      })
      .collect::<Vec<_>>();
    let (fitted, report) = solution.repriced(&model, |p| &p.market);
    report.calibrated(
      params,
      &fitted.market,
      &model,
      self.options.loss_metrics,
      fitted.trail.into_entries(),
    )
  }
}

struct BsmProblem<'a> {
  calibrator: &'a BsmCalibrator,
  params: BsmParams,
  /// `dσ/dx` of the reflection `σ = |x|` at the optimiser's raw coordinate.
  reflection: f64,
  market: Vec<f64>,
  trail: Trail<BsmParams>,
}

impl<'a> BsmProblem<'a> {
  fn new(calibrator: &'a BsmCalibrator, start: BsmParams) -> Self {
    Self {
      calibrator,
      params: start,
      reflection: 1.0,
      market: calibrator.quotes.iter().map(|quote| quote.price).collect(),
      trail: Trail::negated(),
    }
  }

  /// The stored iterate reflected, so even a raw start is priced inside the box.
  fn effective_params(&self) -> BsmParams {
    self.params.projected()
  }
}

impl LeastSquaresProblem for BsmProblem<'_> {
  /// Levenberg–Marquardt is unconstrained, so each iterate is stored reflected.
  fn set_params(&mut self, params: ArrayView1<f64>) {
    self.reflection = if params[0] < 0.0 { -1.0 } else { 1.0 };
    self.params = BsmParams::from(params.to_owned()).projected();
  }

  fn params(&self) -> Array1<f64> {
    self.effective_params().into()
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let BsmCalibrator {
      s,
      r,
      q,
      ref quotes,
      ref options,
      ..
    } = *self.calibrator;
    let params = self.effective_params();
    let model = BsmPricer::new(params.sigma, BsmCoc::Merton1973);
    let record = options.record_history;
    let mut prices = Vec::with_capacity(if record { quotes.len() } else { 0 });
    let mut residuals = Array1::zeros(quotes.len());

    for (idx, quote) in quotes.iter().enumerate() {
      let price = model.price_option(s, quote.strike, r, q, quote.tau, quote.option_type);
      // Vega weighting approximates calibration in implied-volatility space.
      let vega = model.vega(s, quote.strike, r, q, quote.tau).abs();
      residuals[idx] = (price - quote.price) / vega.max_or_nan(VEGA_FLOOR);
      if record {
        prices.push(price);
      }
    }

    self
      .trail
      .stage(options, &self.market, &prices, &params, residuals.view());
    Some(residuals)
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    // r = (C − M)/max(vega, floor): r′ = 1 − r·volga/vega above the floor, vega/floor on it,
    // times dσ/dx.
    let BsmCalibrator {
      s,
      r,
      q,
      ref quotes,
      ..
    } = *self.calibrator;
    let model = BsmPricer::new(self.effective_params().sigma, BsmCoc::Merton1973);
    let mut jacobian = Array2::zeros((quotes.len(), 1));

    for (idx, quote) in quotes.iter().enumerate() {
      let (k, tau) = (quote.strike, quote.tau);
      let c_model_i = model.price_option(s, k, r, q, tau, quote.option_type);

      let vega = model.vega(s, k, r, q, tau).abs();
      let slope = if vega > VEGA_FLOOR {
        let volga = model.volga(s, k, r, q, tau);
        1.0 - (c_model_i - quote.price) / vega * (volga / vega)
      } else {
        vega / VEGA_FLOOR
      };
      jacobian[(idx, 0)] = slope * self.reflection;
    }

    Some(jacobian)
  }

  fn accept(&mut self) {
    self.trail.accept();
  }
}

#[cfg(test)]
mod tests;
