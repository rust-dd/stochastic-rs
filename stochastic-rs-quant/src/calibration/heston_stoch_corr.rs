//! Heston stochastic-correlation calibration of `[κ_v, θ_v, σ_v, v₀, κ_r, μ_r, σ_r, ρ₀, ρ₂]` by
//! bounded SLSQP, the optimiser of the Python reference.
//!
//! Reference: Teng et al. (2016), Int. J. Theor. Appl. Finance 19(6), DOI 10.1142/S0219024916500333
//! Source: <https://github.com/tanasr/HestonStochCorr>

use slsqp::FailStatus;
use slsqp::StopTols;
use slsqp::SuccessStatus;
use stochastic_rs_stats::optim::SolverStop;

use crate::LossMetric;
use crate::OptionQuote;
use crate::OptionType;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::Knob;
use crate::calibration::least_squares::PRICER_ACCURACY;
use crate::calibration::least_squares::boxed_stop;
use crate::calibration::least_squares::exact;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::check_finite_start;
use crate::calibration::quote::validate_quotes;
use crate::pricing::heston_stoch_corr::HestonStochCorrPricer;
use crate::traits::ModelPricer;
use crate::traits::ToModel;

/// Parameter bounds for HSCM calibration (matches Python repo).
pub(crate) const BOUNDS: [(f64, f64); 9] = [
  (0.01, 10.0),  // kappa_v
  (0.001, 1.0),  // theta_v
  (0.01, 2.0),   // sigma_v
  (0.001, 0.5),  // v0
  (0.01, 20.0),  // kappa_r
  (-0.99, 0.99), // mu_r
  (0.01, 2.0),   // sigma_r
  (-0.99, 0.99), // rho0
  (-0.99, 0.99), // rho2
];

/// scipy's SLSQP default `ftol`, an absolute change of the objective, as the Python reference ran.
const DEFAULT_FTOL: f64 = 1e-6;

/// A mild-skew, short-tenor SPX-style start in `HscmParams` order.
const DEFAULT_START: [f64; 9] = [2.0, 0.04, 0.3, 0.04, 5.0, -0.5, 0.2, -0.7, 0.3];

const NAMES: [&str; 9] = [
  "kappa_v", "theta_v", "sigma_v", "v0", "kappa_r", "mu_r", "sigma_r", "rho0", "rho2",
];

/// Calibrated parameter set for the Heston-stochastic-correlation model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HscmParams {
  /// Reversion speed of the variance factor.
  pub kappa_v: f64,
  /// Long-run variance level.
  pub theta_v: f64,
  /// Volatility of the variance process.
  pub sigma_v: f64,
  /// Initial variance of the asset.
  pub v0: f64,
  /// Reversion speed of the stochastic correlation.
  pub kappa_r: f64,
  /// Long-run level of the correlation process.
  pub mu_r: f64,
  /// Volatility of the correlation process.
  pub sigma_r: f64,
  /// Correlation at the start of the simulation.
  pub rho0: f64,
  /// Additional correlation coupling the stochastic factors.
  pub rho2: f64,
}

impl HscmParams {
  /// Pass `[kappa_v, theta_v, sigma_v, v0, kappa_r, mu_r, sigma_r, rho0, rho2]` in optimizer order.
  pub const fn new(values: [f64; 9]) -> Self {
    Self::from_values(&values)
  }

  fn values(&self) -> [f64; 9] {
    [
      self.kappa_v,
      self.theta_v,
      self.sigma_v,
      self.v0,
      self.kappa_r,
      self.mu_r,
      self.sigma_r,
      self.rho0,
      self.rho2,
    ]
  }

  const fn from_values(x: &[f64]) -> Self {
    Self {
      kappa_v: x[0],
      theta_v: x[1],
      sigma_v: x[2],
      v0: x[3],
      kappa_r: x[4],
      mu_r: x[5],
      sigma_r: x[6],
      rho0: x[7],
      rho2: x[8],
    }
  }
}

/// Through [`HestonStochCorrPricer::new`], so it panics where `new` does.
impl From<HscmParams> for HestonStochCorrPricer {
  fn from(p: HscmParams) -> Self {
    HestonStochCorrPricer::new(
      p.v0, p.kappa_v, p.theta_v, p.sigma_v, p.rho0, p.kappa_r, p.mu_r, p.sigma_r, p.rho2,
    )
  }
}

impl<D> ToModel for Calibrated<HscmParams, D> {
  type Model = HestonStochCorrPricer;

  fn to_model(&self) -> HestonStochCorrPricer {
    HestonStochCorrPricer::from(self.params.clone())
  }
}

#[derive(Clone)]
struct CalibData {
  s: f64,
  r: f64,
  q: f64,
  quotes: Vec<OptionQuote>,
}

impl CalibData {
  fn price(&self, x: &[f64], quote: &OptionQuote) -> f64 {
    let model = HestonStochCorrPricer::new(x[3], x[0], x[1], x[2], x[7], x[4], x[5], x[6], x[8]);
    let (k, tau) = (quote.strike, quote.tau);
    match quote.option_type {
      OptionType::Call => model.price_call_carr_madan(self.s, k, self.r, self.q, tau),
      OptionType::Put => model.price_put(self.s, k, self.r, self.q, tau),
    }
  }

  /// The sum of squared relative price errors.
  fn sse(&self, x: &[f64]) -> f64 {
    let mut obj = 0.0;
    for quote in &self.quotes {
      let err = (self.price(x, quote) - quote.price) / quote.price.max(1e-6);
      obj += err * err;
    }
    obj
  }
}

/// SLSQP objective with a forward-difference gradient.
fn slsqp_objective(x: &[f64], gradient: Option<&mut [f64]>, data: &mut CalibData) -> f64 {
  if let Some(g) = gradient {
    let h = 1e-5;
    let f0 = data.sse(x);
    for i in 0..x.len() {
      let mut xp = x.to_vec();
      xp[i] += h;
      g[i] = (data.sse(&xp) - f0) / h;
    }
  }
  data.sse(x)
}

/// SLSQP's stop as the shared class: a stop on its own criterion alone is `Converged`.
fn slsqp_stop(status: Result<SuccessStatus, FailStatus>) -> SolverStop {
  match status {
    Ok(SuccessStatus::Success | SuccessStatus::StopValReached) => SolverStop::Converged,
    Ok(SuccessStatus::FtolReached | SuccessStatus::XtolReached) => SolverStop::Converged,
    Ok(SuccessStatus::MaxEvalReached) => SolverStop::EvaluationBudget,
    Err(FailStatus::RoundoffLimited) => SolverStop::NoProgress,
    Err(FailStatus::Failure | FailStatus::InvalidArgs) => SolverStop::Failed,
    Err(FailStatus::OutOfMemory | FailStatus::UnexpectedError) => SolverStop::Failed,
    Ok(SuccessStatus::MaxTimeReached) | Err(FailStatus::ForcedStop) => SolverStop::Other,
  }
}

/// HSCM fit to vanilla quotes by SLSQP inside `BOUNDS`, on the squared relative price errors;
/// `converged` is read at the returned point: stationary along each parameter, not global.
#[derive(Clone, Debug)]
pub struct HscmCalibrator {
  s: f64,
  r: f64,
  q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// `None` starts from (2, 0.04, 0.3, 0.04, 5, −0.5, 0.2, −0.7, 0.3); a start is clamped to
  /// `BOUNDS`.
  pub start: Option<HscmParams>,
  /// SLSQP: `max_iterations` caps its evaluations (default 500), `tolerance` is the absolute change
  /// of the objective it stops on (default 1e-6); the other knobs are `Unsupported`.
  pub options: CalibrationOptions,
}

impl HscmCalibrator {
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

  /// Panics unless every value of `start` is finite.
  pub fn with_start(mut self, start: HscmParams) -> Self {
    check_start(&start).unwrap_or_else(|e| panic!("{e}"));
    self.start = Some(start);
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

fn check_start(start: &HscmParams) -> Result<(), QuantError> {
  let fields = NAMES.into_iter().zip(start.values()).collect::<Vec<_>>();
  check_finite_start(&fields)
}

impl crate::traits::Calibrator for HscmCalibrator {
  type Params = HscmParams;
  type Output = Calibrated<HscmParams>;
  type Error = QuantError;

  /// A start replaces `self.start`; `InvalidInput` unless every value of it is finite, `Optimizer`
  /// when the objective there is not finite, and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<HscmParams>) -> Result<Calibrated<HscmParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let unread = [Knob::Patience, Knob::RecordHistory, Knob::Regularization];
    self.options.check(&unread)?;
    let start = initial.or_else(|| self.start.clone());
    if let Some(start) = &start {
      check_start(start)?;
    }
    let x_init = start
      .map_or(DEFAULT_START, |p| p.values())
      .iter()
      .zip(BOUNDS)
      .map(|(&v, (lower, upper))| v.clamp(lower, upper))
      .collect::<Vec<_>>();
    let data = CalibData {
      s: self.s,
      r: self.r,
      q: self.q,
      quotes: self.quotes.clone(),
    };
    let start_objective = data.sse(&x_init);
    if !start_objective.is_finite() {
      return Err(QuantError::Optimizer {
        what: "slsqp fit",
        reason: format!("the objective at the start is {start_objective:?}"),
      });
    }
    let cons: Vec<&dyn slsqp::Func<CalibData>> = vec![];
    let tolerance = StopTols {
      ftol_abs: self.options.tolerance.unwrap_or(DEFAULT_FTOL),
      ..StopTols::default()
    };
    let (status, x) = match slsqp::minimize(
      slsqp_objective,
      &x_init,
      &BOUNDS,
      &cons,
      data.clone(),
      self.options.max_iterations.unwrap_or(500),
      Some(tolerance),
    ) {
      Ok((status, x_opt, _)) => (Ok(status), x_opt),
      Err((status, x_opt, _)) => (Err(status), x_opt),
    };
    let market = self
      .quotes
      .iter()
      .map(|quote| quote.price)
      .collect::<Vec<_>>();
    let model = self
      .quotes
      .iter()
      .map(|quote| data.price(&x, quote))
      .collect::<Vec<_>>();
    let params = HscmParams::from_values(&x);
    let fit = Calibrated::repriced(params, &market, &model, self.options.loss_metrics, false);
    // SLSQP's own stop words the message only: the verdict is read at the point it returned.
    let cost = |x: &[f64]| Some(data.sse(x)).filter(|cost| cost.is_finite());
    let boxed = std::array::from_fn::<_, 9, _>(|i| (NAMES[i], BOUNDS[i].0, BOUNDS[i].1));
    // The cost of a fit off by the pricers' accuracy on every quote, its errors being relative.
    let floor = market.len() as f64 * PRICER_ACCURACY.powi(2);
    let (converged, message) = match exact(fit.loss.get(LossMetric::Rmse), &market, PRICER_ACCURACY)
    {
      true => (true, SolverStop::Converged.words().to_owned()),
      false => boxed_stop(cost, &x, &boxed, floor, slsqp_stop(status)),
    };
    Ok(Calibrated { converged, ..fit }.with_message(message))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::traits::Calibrator;

  fn quotes(x: &[f64]) -> Vec<OptionQuote> {
    let data = CalibData {
      s: 100.0,
      r: 0.03,
      q: 0.0,
      quotes: Vec::new(),
    };
    [95.0, 100.0, 105.0]
      .map(|k| {
        let call = OptionQuote::new(k, 0.25, 0.0, OptionType::Call);
        OptionQuote::new(k, 0.25, data.price(x, &call), OptionType::Call)
      })
      .to_vec()
  }

  const GUESS: [f64; 9] = [1.5, 0.05, 0.4, 0.05, 4.0, -0.3, 0.3, -0.5, 0.2];

  fn from_guess(options: CalibrationOptions) -> Result<Calibrated<HscmParams>, QuantError> {
    HscmCalibrator::new(100.0, 0.03, 0.0, quotes(&DEFAULT_START)[..1].to_vec())
      .with_start(HscmParams::from_values(&GUESS))
      .with_options(options)
      .calibrate(None)
  }

  #[test]
  #[ignore = "slow: HSCM Carr-Madan FFT × SLSQP iterations. Run with --ignored."]
  fn calibrate_recovers_synthetic_prices() {
    let calibrator = HscmCalibrator::new(100.0, 0.03, 0.0, quotes(&DEFAULT_START))
      .with_start(HscmParams::from_values(&GUESS))
      .with_options(CalibrationOptions::default().with_max_iterations(200));
    let data = CalibData {
      s: 100.0,
      r: 0.03,
      q: 0.0,
      quotes: calibrator.quotes.clone(),
    };
    let fit = calibrator.calibrate(None).unwrap();
    let (initial, last) = (data.sse(&GUESS), data.sse(&fit.params.values()));
    assert!(last < initial * 0.5, "final {last} initial {initial}");
    assert!(fit.loss.get(LossMetric::Rmse) < 1e-2, "{:?}", fit.loss);
  }

  #[test]
  fn an_evaluation_cap_is_not_convergence_and_the_message_names_the_stop() {
    let fit = from_guess(CalibrationOptions::default().with_max_iterations(1)).unwrap();
    assert!(!fit.converged, "{:?}", fit.message);
    assert_eq!(fit.message.as_deref(), Some("evaluation budget exhausted"));
  }

  /// SLSQP stops on its `ftol` at an rmse of 4.2e-3 on quotes its model prices exactly, where a
  /// restart leaves it: a step along one parameter still lowers the cost.
  #[test]
  fn a_default_fit_within_a_percent_of_three_quotes_is_not_stationary() {
    let fit = HscmCalibrator::new(100.0, 0.03, 0.0, quotes(&DEFAULT_START))
      .with_start(HscmParams::from_values(&GUESS))
      .calibrate(None)
      .unwrap();
    assert!(!fit.converged, "{:?}", fit.message);
    assert_eq!(fit.message.as_deref(), Some("not stationary"));
    assert!(fit.loss.get(LossMetric::Rmse) < 5e-2, "{:?}", fit.loss);
  }

  /// `tolerance` is the absolute change of the objective, the default's kind.
  #[test]
  fn the_default_tolerance_is_a_tolerance_of_1e_6() {
    let capped = CalibrationOptions::default().with_max_iterations(60);
    let default = from_guess(capped.clone()).unwrap();
    let explicit = from_guess(capped.with_tolerance(1e-6)).unwrap();
    assert_eq!(
      (default.params, default.converged, default.message),
      (explicit.params, explicit.converged, explicit.message)
    );
  }

  /// A tolerance of 1e9 ends SLSQP on its first step, under the cap of 12 and at an rmse of
  /// 1.0e-2 where a restart reaches 2.2e-5: its own stop is no convergence.
  #[test]
  fn a_tolerance_stops_slsqp_on_the_change_of_its_objective() {
    let options = CalibrationOptions::default()
      .with_max_iterations(12)
      .with_tolerance(1e9);
    let fit = from_guess(options).unwrap();
    assert!(!fit.converged, "{:?}", fit.message);
    assert_eq!(fit.message.as_deref(), Some("not stationary"));
  }

  /// The cap stops the search at its start, the quotes' own parameters: the verdict is the
  /// point's, whatever stopped the search.
  #[test]
  fn a_fit_that_reprices_its_quotes_exactly_is_converged_whatever_stopped_the_search() {
    let fit = HscmCalibrator::new(100.0, 0.03, 0.0, quotes(&DEFAULT_START))
      .with_options(CalibrationOptions::default().with_max_iterations(1))
      .calibrate(None)
      .unwrap();
    assert_eq!(fit.params, HscmParams::from_values(&DEFAULT_START));
    assert!(fit.converged, "{:?}", fit.message);
    assert_eq!(fit.message.as_deref(), Some("converged"));
  }

  #[test]
  fn a_knob_slsqp_cannot_read_is_unsupported_and_a_written_one_is_checked() {
    let capped = || CalibrationOptions::default().with_max_iterations(3);
    let pull = crate::calibration::Regularization::uniform(vec![0.0; 9], 1.0);
    for (options, what) in [
      (capped().with_patience(50), "patience"),
      (capped().with_record_history(true), "record_history"),
      (capped().with_regularization(pull), "regularization"),
    ] {
      let err = from_guess(options).unwrap_err();
      assert_eq!(err, QuantError::Unsupported { what });
    }
    let mut nan = capped();
    nan.tolerance = Some(f64::NAN);
    let err = from_guess(nan).unwrap_err();
    assert!(
      matches!(&err, QuantError::InvalidInput { what: "options", reason } if reason.starts_with("tolerance")),
      "{err}"
    );
  }

  /// The conversion `to_model` reads builds through `new`, so it refuses what `new` refuses.
  #[test]
  #[should_panic(expected = "kappa_v must satisfy `kappa_v * theta_v >= 0.0`, got kappa_v = -2.0")]
  fn the_conversion_to_a_pricer_refuses_what_new_refuses() {
    let _ = HestonStochCorrPricer::from(HscmParams {
      kappa_v: -2.0,
      ..HscmParams::from_values(&DEFAULT_START)
    });
  }

  #[test]
  fn a_start_must_be_finite() {
    let calibrator = HscmCalibrator::new(100.0, 0.03, 0.0, quotes(&DEFAULT_START));
    let start = HscmParams {
      rho2: f64::NAN,
      ..HscmParams::from_values(&DEFAULT_START)
    };
    let err = calibrator.calibrate(Some(start)).unwrap_err();
    assert!(
      matches!(&err, QuantError::InvalidInput { what: "start", reason } if reason.starts_with("rho2")),
      "{err}"
    );
  }
}
