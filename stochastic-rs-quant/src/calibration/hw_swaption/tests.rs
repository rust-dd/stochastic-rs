use ndarray::Array1;

use super::*;
use crate::curves::InterpolationMethod;
use crate::traits::CalibrationResult;
use crate::traits::Calibrator;

const START: HullWhiteParams = HullWhiteParams::new(0.1, 0.01, 0.03, 0.002);

fn curve() -> DiscountCurve<f64> {
  DiscountCurve::from_zero_rates(
    Array1::from_vec(vec![0.5, 1.0, 5.0, 10.0]).view(),
    Array1::from_vec(vec![0.03; 4]).view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  )
}

fn quotes() -> Vec<SwaptionQuote> {
  [(1.0, 2.0, 0.22), (2.0, 3.0, 0.20)]
    .into_iter()
    .map(|(tau, tenor, black_vol)| SwaptionQuote {
      tau,
      tenor,
      black_vol,
      fixed_accrual: 0.5,
      direction: SwaptionDirection::Payer,
      weight: None,
    })
    .collect()
}

/// A heavy pull on the mean reversion pins it at the anchor; the volatility
/// stays free to fit the quotes.
#[test]
fn anchor_on_mean_reversion_pins_it() {
  let (curve, quotes) = (curve(), quotes());
  let plain = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START)
    .calibrate(None)
    .expect("calibration runs");
  let pull = Regularization::new(vec![0.3, 0.01], vec![1e6, 0.0]);
  let pulled = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START)
    .with_options(CalibrationOptions::default().with_regularization(pull))
    .calibrate(None)
    .expect("calibration runs");
  let a = pulled.params.mean_reversion;
  assert!((a - 0.3).abs() < 1e-2, "a {a}");
  assert!(pulled.params.sigma > 0.0 && plain.params.sigma > 0.0);
}

#[test]
fn the_result_carries_the_tree_inputs_it_was_given() {
  let (curve, quotes) = (curve(), quotes());
  let result = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START)
    .calibrate(None)
    .expect("calibration runs");
  let model = result.to_short_rate_model();
  assert_eq!((model.initial_rate, model.theta), (0.03, 0.002));
  assert_eq!(model.sigma, result.params.sigma);
}

#[test]
fn the_recorded_trail_ends_at_the_fit() {
  let (curve, quotes) = (curve(), quotes());
  let calibrator = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START);
  let plain = calibrator.calibrate(None).unwrap();
  let recorded = calibrator
    .clone()
    .with_options(CalibrationOptions::default().with_record_history(true))
    .calibrate(None)
    .unwrap();
  assert!(plain.history().is_empty());
  assert_eq!(recorded.params, plain.params);
  assert_eq!(recorded.history.len(), recorded.iterations.unwrap() + 1);
  let last = recorded.history.last().unwrap();
  assert_eq!(
    (last.iteration, last.params),
    (recorded.iterations.unwrap(), recorded.params)
  );
  assert_eq!(last.loss.get(crate::LossMetric::Rmse), recorded.rmse());
}

/// At `σ = 1e-14` every price is zero and the cost is flat in both parameters.
#[test]
fn a_start_on_the_volatility_floor_still_reaches_the_fit() {
  let (curve, quotes) = (curve(), quotes());
  let calibrator = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START);
  let reference = calibrator.calibrate(None).unwrap();
  let floor = HullWhiteParams {
    sigma: 1e-14,
    ..START
  };
  let fit = calibrator.calibrate(Some(floor)).unwrap();
  assert!(reference.converged && fit.converged, "{:?}", fit.message);
  assert!(
    fit.rmse() < 1e-6 * quotes.len() as f64,
    "rmse {}",
    fit.rmse()
  );
}

#[test]
fn the_fit_and_trail_reprice_the_parameters_used_in_the_objective() {
  let curve = curve();
  for (vertex, [a, sigma], anchor) in [
    (vec![0.1, 0.0], [0.1, 1e-6], vec![0.1, 1e-6]),
    (vec![-1e-8, -0.01], [1e-6, 0.01], vec![0.0, 0.01]),
    (vec![-0.1, -1e-8], [0.1, 1e-6], vec![0.1, 0.0]),
  ] {
    let pull = Regularization::uniform(anchor, 1e8);
    let cost = HullWhiteCost {
      quotes: quotes(),
      curve_points: serialize_curve(&curve),
      notional: 1.0,
      regularization: Some(pull.clone()),
    };
    let (market, model) = cost.price_series(a, sigma);
    let sse = weighted_sse(&cost.quotes, &market, &model);
    assert_eq!(cost.cost(&vertex), Ok(sse + pull.penalty(&[a, sigma])));

    let start = HullWhiteParams::new(vertex[0], vertex[1], START.initial_rate, START.theta);
    let options = CalibrationOptions::default()
      .with_record_history(true)
      .with_regularization(pull);
    let fit = HullWhiteSwaptionCalibrator::new(&cost.quotes, &curve, 1.0, start)
      .with_options(options)
      .calibrate(None)
      .unwrap();
    let first = fit.history[0].params;
    assert_eq!([first.mean_reversion, first.sigma], [a, sigma]);
    for entry in &fit.history {
      let p = entry.params;
      assert!(p.mean_reversion >= 1e-6 && p.sigma >= 1e-6, "{p:?}");
      let (market, model) = cost.price_series(p.mean_reversion, p.sigma);
      let residuals = Array1::from_iter(market.iter().zip(&model).map(|(q, m)| q - m));
      assert_eq!(entry.residuals, residuals);
      assert_eq!(
        entry.loss.get(crate::LossMetric::Rmse),
        crate::loss::rmse(&market, &model)
      );
    }
    let last = fit.history.last().unwrap();
    assert_eq!(fit.params, last.params);
    assert_eq!(fit.rmse(), last.loss.get(crate::LossMetric::Rmse));
  }
}

#[test]
fn rmse_and_max_error_are_unweighted_price_errors() {
  let (curve, mut quotes) = (curve(), quotes());
  quotes[0].weight = Some(4.0);
  quotes[1].weight = Some(0.25);
  let fit = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START)
    .calibrate(None)
    .unwrap();
  let unweighted: Vec<_> = quotes
    .iter()
    .map(|quote| SwaptionQuote {
      weight: None,
      ..quote.clone()
    })
    .collect();
  let cost = HullWhiteCost {
    quotes: unweighted,
    curve_points: serialize_curve(&curve),
    notional: 1.0,
    regularization: None,
  };
  let (market, model) = cost.price_series(fit.params.mean_reversion, fit.params.sigma);
  assert_eq!(fit.rmse(), crate::loss::rmse(&market, &model));
  let worst = market.iter().zip(&model).map(|(m, q)| (m - q).abs());
  assert_eq!(fit.max_error, Some(worst.fold(0.0, f64::max)));
}

#[test]
fn bad_data_is_an_error() {
  let (curve, mut quotes) = (curve(), quotes());
  let fit = |quotes: &[SwaptionQuote], start: Option<HullWhiteParams>, options| {
    HullWhiteSwaptionCalibrator::new(quotes, &curve, 1.0, START)
      .with_options(options)
      .calibrate(start)
      .unwrap_err()
  };
  let defaults = CalibrationOptions::default;
  let empty = fit(&[], None, defaults());
  assert!(
    matches!(empty, QuantError::InsufficientData { got: 0, .. }),
    "{empty}"
  );
  let nan_start = Some(HullWhiteParams {
    sigma: f64::NAN,
    ..START
  });
  let start = fit(&quotes, nan_start, defaults());
  assert!(
    matches!(start, QuantError::InvalidInput { what: "start", .. }),
    "{start}"
  );
  let pull = Regularization::uniform(vec![0.1, 0.01, 0.0], 1.0);
  let reg = fit(&quotes, None, defaults().with_regularization(pull));
  assert!(
    matches!(
      reg,
      QuantError::DimensionMismatch {
        expected: 2,
        got: 3,
        ..
      }
    ),
    "{reg}"
  );
  let patience = fit(&quotes, None, defaults().with_patience(5));
  assert_eq!(patience, QuantError::Unsupported { what: "patience" });
  quotes[1].black_vol = f64::NAN;
  let quote = fit(&quotes, None, defaults());
  assert!(
    matches!(quote, QuantError::InvalidQuote { index: 1, .. }),
    "{quote}"
  );
}

/// The forward turns negative past three years, so the 2y × 3y swap rate is about −3 %.
#[test]
fn a_quote_whose_swap_rate_is_negative_has_no_black_price_and_is_refused() {
  let curve = DiscountCurve::from_zero_rates(
    Array1::from_vec(vec![1.0, 3.0, 5.0]).view(),
    Array1::from_vec(vec![0.02, 0.02, -0.01]).view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let quotes = quotes();
  let err = HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, START)
    .calibrate(None)
    .unwrap_err();
  assert!(
    matches!(&err, QuantError::InvalidQuote { index: 1, reason } if reason.contains("fair_rate")),
    "{err}"
  );
}

#[test]
#[should_panic(expected = "invalid start: theta must satisfy `theta.is_finite()`")]
fn a_non_finite_start_in_new_panics() {
  let (curve, quotes) = (curve(), quotes());
  let start = HullWhiteParams {
    theta: f64::INFINITY,
    ..START
  };
  HullWhiteSwaptionCalibrator::new(&quotes, &curve, 1.0, start);
}

/// Past its one pillar the curve's factors overflow, so a 2y×3y swap rate is `∞ − ∞`.
#[test]
fn a_quote_whose_swap_rate_is_nan_is_refused_as_well() {
  let curve = DiscountCurve::from_zero_rates(
    Array1::from_vec(vec![1.0]).view(),
    Array1::from_vec(vec![-700.0]).view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let err = validate_swaption_quotes(&quotes()[1..], &curve).unwrap_err();
  assert!(
    matches!(&err, QuantError::InvalidQuote { reason, .. } if reason.contains("fair_rate = NaN")),
    "{err}"
  );
}

#[test]
fn an_accrual_that_implies_an_absurd_schedule_is_refused_before_it_is_walked() {
  let mut quotes = quotes();
  quotes[1].fixed_accrual = 1e-10;
  let err = validate_swaption_quotes(&quotes, &curve()).unwrap_err();
  assert!(
    matches!(&err, QuantError::InvalidQuote { index: 1, reason } if reason.contains("fixed_accrual")),
    "{err}"
  );
}
