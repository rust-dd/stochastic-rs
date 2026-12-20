use ndarray::array;
use stochastic_rs_quant::CallPut;
use stochastic_rs_quant::LossMetric;
use stochastic_rs_quant::calibration::heston_slv::HestonSlvCalibrator;
use stochastic_rs_quant::calibration::heston_slv::HestonSlvFit;
use stochastic_rs_quant::instruments::BermudanSwaptionValuation;
use stochastic_rs_quant::portfolio::momentum::AssetModelEstimate;
use stochastic_rs_quant::portfolio::momentum::MomentumScore;
use stochastic_rs_quant::pricing::Cumulants;
use stochastic_rs_quant::pricing::heston::HestonParams;
use stochastic_rs_quant::pricing::slv::HestonSlvParams;
use stochastic_rs_quant::pricing::slv::LeverageSurface;
use stochastic_rs_quant::strategies::StrategyAction;
use stochastic_rs_quant::traits::Calibrator;
use stochastic_rs_quant::traits::Greeks;
use stochastic_rs_quant::traits::StandardResult;

#[test]
fn component_order_preserves_each_named_value_and_its_bits() {
  let nan = f64::from_bits(0xfff8_0000_0000_0042);
  let g = Greeks::new(-0.0, 0.1, 0.2, -0.3, 0.4, nan, 0.6, 0.7, -0.8);
  let names: &'static [&'static str] = Greeks::COMPONENT_NAMES;
  let expected = [
    ("delta", g.delta, -0.0_f64),
    ("gamma", g.gamma, 0.1),
    ("vega", g.vega, 0.2),
    ("theta", g.theta, -0.3),
    ("rho", g.rho, 0.4),
    ("vanna", g.vanna, nan),
    ("charm", g.charm, 0.6),
    ("volga", g.volga, 0.7),
    ("veta", g.veta, -0.8),
  ];
  assert_eq!(names, expected.map(|(name, _, _)| name));
  assert_eq!(g.components().len(), expected.len());
  for ((key, value), (name, field, original)) in g.components().zip(expected) {
    assert_eq!(key, name);
    assert_eq!(value.to_bits(), original.to_bits());
    assert_eq!(field.to_bits(), original.to_bits());
  }
  assert!(Greeks::default().components().all(|(_, v)| v.is_nan()));
}

#[test]
fn all_metrics_keep_their_order_as_a_slice() {
  let all: &'static [LossMetric] = LossMetric::ALL;
  assert_eq!(
    all,
    &[
      LossMetric::Mae,
      LossMetric::Mse,
      LossMetric::Rmse,
      LossMetric::Mpe,
      LossMetric::Mape,
      LossMetric::Mspe,
      LossMetric::Rmspe,
      LossMetric::Mre,
      LossMetric::Mrpe,
    ]
  );
}

#[test]
fn pricing_results_cover_optional_greeks_and_uncertainty() {
  let g = Greeks::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
  for (result, greeks, error) in [
    (StandardResult::npv_only(2.0), None, None),
    (StandardResult::with_greeks(2.0, g), Some(g), None),
    (StandardResult::mc(2.0, None, 0.1), None, Some(0.1)),
    (StandardResult::mc(2.0, Some(g), 0.1), Some(g), Some(0.1)),
  ] {
    assert_eq!(
      (result.npv, result.greeks, result.error_estimate),
      (2.0, greeks, error)
    );
  }
  let pair = CallPut::new(4.0, 1.0);
  assert_eq!((pair.call, pair.put), (4.0, 1.0));
  let c = Cumulants::new(-0.2, 0.4, Some(0.7));
  assert_eq!((c.c1, c.c2, c.c4), (-0.2, 0.4, Some(0.7)));
}

#[test]
fn custom_trees_strategies_and_portfolio_inputs_are_constructible() {
  let v = BermudanSwaptionValuation::new(1.5_f32, 3);
  assert_eq!((v.npv, v.exercise_count), (1.5, 3));
  let a = StrategyAction::new(-2.0, Some("sell".to_owned()));
  assert_eq!(
    (a.target_position, a.signal.as_deref()),
    (-2.0, Some("sell"))
  );
  let estimate = AssetModelEstimate::new("A", 0.07, 0.2, "model", 60, 0.03);
  assert_eq!(
    (estimate.annualized_return, estimate.implied_vol),
    (0.07, 0.2)
  );
  let score = MomentumScore::new("A", 0.07, 0.2, 0.15, "model", 60, 0.03);
  assert_eq!(
    (
      score.predicted_return,
      score.predicted_vol,
      score.momentum_score
    ),
    (0.07, 0.2, 0.15)
  );
  assert_eq!(
    (score.ticker, score.model_label),
    (estimate.ticker, estimate.model_label)
  );
  assert_eq!((score.calibration_window, score.model_error), (60, 0.03));
}

#[test]
fn heston_slv_accepts_a_manually_built_start() {
  let params = HestonSlvParams {
    heston: HestonParams::new(0.05, 1.5, 0.04, 0.5, -0.5),
    eta: 0.9,
  };
  let leverage = LeverageSurface::new(array![100.0], array![1.0], array![[1.25]]);
  let guess: <HestonSlvCalibrator as Calibrator>::Params =
    HestonSlvFit::new(params, leverage, 0.03, 0.01);
  assert_eq!(guess.params, params);
  assert_eq!((guess.r, guess.q), (0.03, 0.01));
  assert_eq!(guess.leverage.interpolate(100.0, 1.0), 1.25);
}
