use jiff::civil::date as d;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_quant::Moneyness;
use stochastic_rs_quant::OptionType;
use stochastic_rs_quant::calendar::DayCountConvention;
use stochastic_rs_quant::calibration::rbergomi::RBergomiCalibrationConfig;
use stochastic_rs_quant::instruments::BermudanDates;
use stochastic_rs_quant::portfolio::engine::PortfolioEngineConfig;
use stochastic_rs_quant::portfolio::momentum::MomentumBuildConfig;
use stochastic_rs_quant::portfolio::momentum::WeightScheme;
use stochastic_rs_quant::portfolio::optimizers::OptimizerConfig;
use stochastic_rs_quant::portfolio::types::OptimizerMethod;
use stochastic_rs_quant::pricing::exotic::VarianceSwapTerms;
use stochastic_rs_quant::pricing::heston_malliavin::HestonMalliavinConfig;
use stochastic_rs_quant::pricing::heston_malliavin::HestonVanillaCfVegaConfig;
use stochastic_rs_quant::strategies::delta_hedge::DeltaHedge;
use stochastic_rs_quant::strategies::delta_hedge::DeltaHedgeSpec;

#[test]
fn simulation_and_optimizer_settings_can_be_changed_independently() {
  let config = RBergomiCalibrationConfig::default()
    .with_n_paths(512)
    .with_steps_per_year(60)
    .with_msoe_terms(9)
    .with_learning_rate(0.01)
    .with_finite_diff_eps(0.002)
    .with_adam_beta1(0.8)
    .with_adam_beta2(0.99)
    .with_adam_eps(1e-9)
    .with_stop_loss(Some(0.03))
    .with_improvement_tol(1e-7);
  assert_eq!(
    (config.n_paths, config.steps_per_year, config.msoe_terms),
    (512, 60, 9)
  );
  assert_eq!(
    (config.learning_rate, config.finite_diff_eps),
    (0.01, 0.002)
  );
  assert_eq!(
    (config.adam_beta1, config.adam_beta2, config.adam_eps),
    (0.8, 0.99, 1e-9)
  );
  assert_eq!(
    (config.stop_loss, config.improvement_tol),
    (Some(0.03), 1e-7)
  );
  assert_eq!(config.with_stop_loss(None).stop_loss, None);
}

#[test]
fn portfolio_settings_keep_the_rate_target_and_cvar_tail_distinct() {
  let optimizer = OptimizerConfig::default()
    .with_periods_per_year(52.0)
    .with_lambda(2.0);
  let portfolio = PortfolioEngineConfig::default()
    .with_optimizer(OptimizerMethod::MeanCvar)
    .with_target_return(0.07)
    .with_r(0.03)
    .with_cvar_alpha(0.025)
    .with_allow_short(true)
    .with_optimizer_config(optimizer);
  assert!(matches!(portfolio.optimizer, OptimizerMethod::MeanCvar));
  assert_eq!(
    (portfolio.target_return, portfolio.r, portfolio.cvar_alpha),
    (0.07, 0.03, 0.025)
  );
  assert!(portfolio.allow_short);
  assert_eq!(portfolio.optimizer_config.periods_per_year, 52.0);
  assert_eq!(portfolio.optimizer_config.lambda, 2.0);

  let basket = MomentumBuildConfig::default()
    .with_long_n(8)
    .with_short_n(4)
    .with_weighting(WeightScheme::ScoreWeighted)
    .with_target_return(Some(0.06));
  assert_eq!((basket.long_n, basket.short_n), (8, 4));
  assert_eq!(basket.weighting, WeightScheme::ScoreWeighted);
  assert_eq!(basket.target_return, Some(0.06));
  assert_eq!(basket.with_target_return(None).target_return, None);
}

#[test]
fn variance_bump_settings_survive_a_seed_change_without_drawing_from_it() {
  let config = HestonMalliavinConfig::default()
    .with_n_paths(2048)
    .with_initial_variance_bump(0.001)
    .with_minimum_relative_initial_variance_bump(0.002)
    .with_seed(Deterministic::new(73))
    .with_n_steps(32)
    .with_minimum_integrated_variance(1e-12)
    .with_minimum_conditional_variance(1e-8)
    .with_minimum_orthogonal_variance_fraction(0.005);
  assert_eq!(config.seed.current(), 73);
  assert_eq!((config.n_paths, config.n_steps), (2048, 32));
  assert_eq!(config.initial_variance_bump, 0.001);
  assert_eq!(config.minimum_relative_initial_variance_bump, 0.002);
  assert_eq!(config.minimum_integrated_variance, 1e-12);
  assert_eq!(config.minimum_conditional_variance, 1e-8);
  assert_eq!(config.minimum_orthogonal_variance_fraction, 0.005);

  let vega = HestonVanillaCfVegaConfig::default()
    .with_initial_variance_bump(0.002)
    .with_minimum_relative_initial_variance_bump(0.003)
    .with_maximum_relative_bump_difference(0.004);
  assert_eq!(vega.initial_variance_bump, 0.002);
  assert_eq!(vega.minimum_relative_initial_variance_bump, 0.003);
  assert_eq!(vega.maximum_relative_bump_difference, 0.004);
}

#[test]
fn opening_a_hedge_and_marking_an_existing_position_use_different_quotes() {
  let opening = DeltaHedgeSpec::new(OptionType::Put, 100.0, 10.0, 125.0, 1.5, -0.2);
  assert_eq!(
    (opening.dotm_threshold(), opening.ditm_threshold()),
    (0.9, 1.1)
  );
  assert_eq!(
    (opening.atm_threshold(), opening.itm_threshold()),
    (0.99, 1.0)
  );
  assert_eq!(DeltaHedge::new(opening).current_hedge_profit(), 0.0);
  assert_eq!(
    DeltaHedge::new(opening).moneyness(),
    Moneyness::DeepOutOfTheMoney
  );
  let marked = opening
    .with_entry(120.0, 2.0)
    .with_dotm_threshold(0.75)
    .with_ditm_threshold(1.2)
    .with_atm_threshold(0.98)
    .with_itm_threshold(1.01);
  assert_eq!(
    (marked.dotm_threshold(), marked.ditm_threshold()),
    (0.75, 1.2)
  );
  assert_eq!(
    (marked.atm_threshold(), marked.itm_threshold()),
    (0.98, 1.01)
  );
  let hedge = DeltaHedge::new(marked);
  assert_eq!(hedge.current_hedge_profit(), -5.0);
  assert_eq!(hedge.moneyness(), Moneyness::OutOfTheMoney);
}

#[test]
fn itm_takes_precedence_over_the_atm_band() {
  let classify = |s| {
    let spec = DeltaHedgeSpec::new(OptionType::Call, 100.0, 10.0, s, 1.5, 0.5);
    DeltaHedge::new(spec).moneyness()
  };
  assert_eq!(classify(99.0), Moneyness::AtTheMoney);
  assert_eq!(classify(100.0), Moneyness::AtTheMoney);
  assert_eq!(classify(100.5), Moneyness::InTheMoney);
}

#[test]
fn a_variance_swap_can_have_a_zero_strike_and_signed_notional() {
  let terms = VarianceSwapTerms::new(0.0, -100.0);
  assert_eq!((terms.strike_variance(), terms.notional()), (0.0, -100.0));
}

#[test]
#[should_panic(expected = "accrual_factors must satisfy")]
fn each_coupon_needs_an_accrual_factor() {
  BermudanDates::<f64>::new(
    d(2024, 1, 15),
    DayCountConvention::Actual365Fixed,
    vec![d(2025, 1, 15)],
    vec![d(2026, 1, 15)],
    vec![],
  );
}

#[test]
#[should_panic(expected = "n_paths must satisfy")]
fn antithetic_paths_must_come_in_pairs() {
  let _ = HestonMalliavinConfig::default().with_n_paths(5);
}

#[test]
#[should_panic(expected = "config.steps_per_year must satisfy")]
fn the_calibration_grid_requires_a_positive_step_count() {
  let _ = RBergomiCalibrationConfig::default().with_steps_per_year(0);
}

#[test]
#[should_panic(expected = "alpha must satisfy")]
fn cvar_takes_a_tail_fraction() {
  let _ = PortfolioEngineConfig::default().with_cvar_alpha(0.95);
}

#[test]
#[should_panic(expected = "lambda must satisfy")]
fn the_optimizer_penalty_must_be_finite() {
  let _ = OptimizerConfig::default().with_lambda(f64::NAN);
}
