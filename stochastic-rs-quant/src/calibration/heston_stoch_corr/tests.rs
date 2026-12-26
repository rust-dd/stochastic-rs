use super::*;
use crate::LossMetric;
use crate::OptionType;
use crate::traits::Calibrator;
use crate::traits::ModelPricer;

fn quotes(x: &[f64]) -> Vec<OptionQuote> {
  let model = HestonStochCorrPricer::from(HscmParams::from_values(x));
  [95.0, 100.0, 105.0]
    .map(|k| {
      let call = model.price_call_carr_madan(100.0, k, 0.03, 0.0, 0.25);
      OptionQuote::new(k, 0.25, call, OptionType::Call)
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

/// A single maturity with three calls identifies their prices, not nine parameters.
#[test]
fn recovers_three_prices_in_each_currency_unit() {
  let base = quotes(&DEFAULT_START);
  let mut previous = None;
  for scale in [1.0, 2.0_f64.powi(-20), 2.0_f64.powi(10)] {
    let mut market = base.clone();
    for q in &mut market {
      q.price *= scale;
      q.strike *= scale;
    }
    let fit = HscmCalibrator::new(100.0 * scale, 0.03, 0.0, market)
      .with_start(HscmParams::new(GUESS))
      .with_options(CalibrationOptions::default().with_tolerance(1e-12))
      .calibrate(None)
      .unwrap();
    let rmse = fit.loss.get(LossMetric::Rmse) / scale;
    assert!(fit.converged && rmse < 5e-8, "{rmse:?}, {:?}", fit.message);
    let result = (fit.params, fit.iterations, rmse);
    if let Some(first) = &previous {
      assert_eq!(first, &result);
    }
    previous = Some(result);
  }
}

/// Exercise the overdetermined fit with a separate expiry and the opposite start.
#[test]
#[ignore = "full two-expiry HSCM calibration"]
fn calibrate_recovers_synthetic_prices() {
  let pricer = HestonStochCorrPricer::from(HscmParams::new(GUESS));
  let mut market = Vec::new();
  for tau in [0.25, 1.0] {
    for j in 0..9 {
      let k = 80.0 + f64::from(j) * 5.0;
      let call = pricer.price_call_carr_madan(100.0, k, 0.03, 0.0, tau);
      market.push(OptionQuote::new(k, tau, call, OptionType::Call));
    }
  }
  let fit = HscmCalibrator::new(100.0, 0.03, 0.0, market)
    .with_options(CalibrationOptions::default().with_tolerance(1e-12))
    .calibrate(None)
    .unwrap();
  assert!(fit.converged, "{:?}", fit.message);
  assert!(fit.loss.get(LossMetric::Rmse) < 1e-7, "{:?}", fit.loss);
}

#[test]
fn calls_and_puts_reuse_only_transforms_for_the_same_maturity() {
  let mut market = quotes(&DEFAULT_START);
  market[1].option_type = OptionType::Put;
  market[2].strike = 0.01;
  let mut later = market.clone();
  for q in &mut later {
    q.tau = 0.75;
  }
  market.extend(later);
  market.push(market[0]);
  let cal = HscmCalibrator::new(100.0, 0.05, 0.02, market);
  let params = HscmParams::new(GUESS);
  let model = HestonStochCorrPricer::from(params.clone());
  let batch = cal.prices(&params);
  for (&actual, q) in batch.iter().zip(&cal.quotes) {
    let single = model.price_option(cal.s, q.strike, cal.r, cal.q, q.tau, q.option_type);
    assert_eq!(actual, single);
  }
}

#[test]
fn an_iteration_cap_is_not_convergence_and_the_message_names_the_stop() {
  let fit = from_guess(CalibrationOptions::default().with_max_iterations(1)).unwrap();
  assert!(!fit.converged, "{:?}", fit.message);
  assert_eq!(fit.iterations, Some(1));
  assert_eq!(fit.message.as_deref(), Some("iteration cap reached"));
}

#[test]
fn the_default_tolerance_is_a_relative_tolerance_of_1e_10() {
  let capped = CalibrationOptions::default().with_max_iterations(60);
  let default = from_guess(capped.clone()).unwrap();
  let explicit = from_guess(capped.with_tolerance(1e-10)).unwrap();
  assert_eq!(
    (default.params, default.converged, default.message),
    (explicit.params, explicit.converged, explicit.message)
  );
}

#[test]
fn loose_solver_tolerances_do_not_certify_an_inexact_start() {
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
fn unsupported_knobs_and_invalid_tolerances_are_rejected() {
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
