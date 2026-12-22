//! Short-rate tree models built from the calibrators' parameter structs, and what prices on them.

use jiff::civil::date as d;
use stochastic_rs_quant::calendar::DayCountConvention;
use stochastic_rs_quant::calibration::hw_swaption::HullWhiteParams;
use stochastic_rs_quant::calibration::tree_swaption::BlackKarasinskiParams;
use stochastic_rs_quant::calibration::tree_swaption::G2ppParams;
use stochastic_rs_quant::instruments::BermudanDates;
use stochastic_rs_quant::instruments::BermudanSwaption;
use stochastic_rs_quant::instruments::BermudanSwaptionValuation;
use stochastic_rs_quant::instruments::BermudanTree;
use stochastic_rs_quant::instruments::ExerciseSchedule;
use stochastic_rs_quant::instruments::SwaptionDirection;
use stochastic_rs_quant::instruments::TreeCouponSchedule;
use stochastic_rs_quant::instruments::option::bermudan::one_factor_valuation;
use stochastic_rs_quant::lattice::BlackKarasinskiTree;
use stochastic_rs_quant::lattice::BlackKarasinskiTreeModel;
use stochastic_rs_quant::lattice::CurveFittedHullWhiteTree;
use stochastic_rs_quant::lattice::G2ppTree;
use stochastic_rs_quant::lattice::G2ppTreeModel;
use stochastic_rs_quant::lattice::HullWhiteTree;
use stochastic_rs_quant::lattice::HullWhiteTreeModel;

const HW: HullWhiteParams = HullWhiteParams::new(0.1, 0.012, 0.03, 0.05);

const BK: BlackKarasinskiParams = BlackKarasinskiParams::new(0.6, 0.15, 0.03, 0.05);

const G2: G2ppParams = G2ppParams::new(0.1, 0.5, 0.01, 0.005, -0.3, 0.04);

fn hw_tree() -> HullWhiteTree<f64> {
  HullWhiteTree::new(HullWhiteTreeModel::new(HW), 5.0, 20)
}

fn bk_tree() -> BlackKarasinskiTree<f64> {
  BlackKarasinskiTree::new(BlackKarasinskiTreeModel::new(BK), 5.0, 20)
}

fn g2_tree() -> G2ppTree<f64> {
  G2ppTree::new(G2ppTreeModel::new(0.002, -0.001, G2), 5.0, 20)
}

fn swaption(direction: SwaptionDirection) -> BermudanSwaption<f64> {
  struck(direction, 0.045)
}

fn struck(direction: SwaptionDirection, strike: f64) -> BermudanSwaption<f64> {
  let levels: Vec<usize> = (4..=20).step_by(4).collect();
  BermudanSwaption::new(
    direction,
    strike,
    100.0,
    ExerciseSchedule::new(levels[..4].to_vec()),
    TreeCouponSchedule::new(levels, vec![1.0; 5]),
  )
}

#[test]
fn a_tree_model_reads_each_field_of_its_params() {
  let hw = HullWhiteTreeModel::<f64>::new(HW);
  assert_eq!(
    (
      hw.initial_rate(),
      hw.mean_reversion(),
      hw.theta(),
      hw.sigma()
    ),
    (0.03, 0.1, 0.05, 0.012)
  );
  let bk = BlackKarasinskiTreeModel::<f64>::new(BK);
  assert_eq!(
    (
      bk.initial_rate(),
      bk.mean_reversion(),
      bk.theta_log(),
      bk.sigma()
    ),
    (0.03, 0.6, 0.05_f64.ln(), 0.15)
  );
  let g2 = G2ppTreeModel::<f64>::new(0.002, -0.001, G2);
  assert_eq!(
    (g2.initial_x(), g2.initial_y(), g2.phi()),
    (0.002, -0.001, 0.04)
  );
  assert_eq!((g2.mean_reversion_x(), g2.mean_reversion_y()), (0.1, 0.5));
  assert_eq!((g2.sigma_x(), g2.sigma_y(), g2.rho()), (0.01, 0.005, -0.3));
  let single = HullWhiteTreeModel::<f32>::new(HW);
  assert_eq!(
    (single.initial_rate(), single.sigma()),
    (0.03_f32, 0.012_f32)
  );
}

/// The trees' own values, to the last bits libm may change between platforms.
fn assert_pinned(got: f64, pinned: f64) {
  let close = (got - pinned).abs() <= 1e-13 * pinned.abs().max(1.0);
  assert!(close, "{got} against {pinned}");
}

#[test]
fn the_trees_price_a_zero_coupon_bond_as_pinned() {
  assert_pinned(hw_tree().zero_coupon_bond_price(), HW_ZCB);
  assert_pinned(bk_tree().zero_coupon_bond_price(), BK_ZCB);
  assert_pinned(g2_tree().zero_coupon_bond_price(), G2_ZCB);
}

/// Every tree answers one `valuation`, at its pinned price.
#[test]
fn a_bermudan_swaption_prices_on_any_bermudan_tree() {
  let pins = [
    (SwaptionDirection::Payer, HW_PAYER, BK_PAYER, G2_PAYER),
    (
      SwaptionDirection::Receiver,
      HW_RECEIVER,
      BK_RECEIVER,
      G2_RECEIVER,
    ),
  ];
  for (direction, hw, bk, g2) in pins {
    let swaption = swaption(direction);
    assert_pinned(swaption.npv(&hw_tree()), hw);
    // No node of the 20-step Black–Karasinski tree has a 4.5 % payer in the money.
    let bk_strike = match direction {
      SwaptionDirection::Payer => 0.04,
      SwaptionDirection::Receiver => 0.045,
    };
    assert_pinned(struck(direction, bk_strike).npv(&bk_tree()), bk);
    let on_g2 = swaption.npv(&g2_tree());
    assert_pinned(on_g2, g2);
    let valuation = swaption.valuation(&g2_tree());
    assert_eq!((valuation.npv, valuation.exercise_count), (on_g2, 4));
  }
}

#[test]
fn a_nan_strike_propagates_at_early_and_terminal_exercise() {
  let hw = hw_tree();
  let g2 = g2_tree();
  for direction in [SwaptionDirection::Payer, SwaptionDirection::Receiver] {
    let mut option = struck(direction, f64::NAN);
    for levels in [vec![4, 8, 12, 16], vec![20]] {
      option.exercise_schedule = ExerciseSchedule::new(levels);
      for valuation in [option.valuation(&hw), option.valuation(&g2)] {
        assert!(valuation.npv.is_nan());
        assert_eq!(
          valuation.exercise_count,
          option.exercise_schedule.levels().len()
        );
      }
    }
  }
}

#[test]
fn an_undefined_early_coupon_cannot_be_replaced_by_continuation() {
  let mut option = swaption(SwaptionDirection::Receiver);
  let mut accruals = option.coupon_schedule.accrual_factors().to_vec();
  accruals[0] = f64::NAN;
  option.coupon_schedule = option.coupon_schedule.with_accrual_factors(accruals);
  assert!(option.npv(&hw_tree()).is_nan());
  assert!(option.npv(&g2_tree()).is_nan());
}

#[test]
fn bermudan_coupon_dates_snapped_to_maturity_pay_the_full_fixed_leg() {
  let dates = BermudanDates::new(
    d(2024, 1, 15),
    DayCountConvention::Actual365Fixed,
    vec![d(2029, 1, 8)],
    vec![d(2029, 1, 8), d(2029, 1, 15)],
    vec![0.25, 0.75],
  );
  let split = BermudanSwaption::from_dates(SwaptionDirection::Receiver, 0.045, 100.0, &dates, 0.25);
  assert_eq!(split.exercise_schedule.levels(), [20]);
  assert_eq!(split.coupon_schedule.levels(), [20, 20]);
  assert_eq!(split.coupon_schedule.accrual_factors(), [0.25, 0.75]);

  // At maturity the floating leg vanishes. The certain fixed coupon is worth 4.5 bonds.
  let hw = hw_tree();
  let g2 = g2_tree();
  assert_pinned(split.npv(&hw), 4.5 * hw.zero_coupon_bond_price());
  assert_pinned(split.npv(&g2), 4.5 * g2.zero_coupon_bond_price());
}

#[test]
fn bermudan_early_coupons_at_one_level_need_not_be_adjacent() {
  let hw = hw_tree();
  let g2 = g2_tree();
  for (direction, strike) in [
    (SwaptionDirection::Receiver, 0.045),
    (SwaptionDirection::Payer, 0.01),
  ] {
    let mut whole = struck(direction, strike);
    whole.exercise_schedule = ExerciseSchedule::new(vec![4]);
    let mut split = whole.clone();
    split.coupon_schedule = TreeCouponSchedule::new(
      vec![4, 8, 12, 8, 16, 20, 8],
      vec![1.0, 0.25, 1.0, 0.5, 1.0, 1.0, 0.25],
    );
    for (expected, actual) in [
      (whole.npv(&hw), split.npv(&hw)),
      (whole.npv(&g2), split.npv(&g2)),
    ] {
      assert!(expected > 0.0);
      assert_eq!(actual, expected);
    }
  }
}

#[test]
fn a_second_bermudan_coupon_can_make_the_exercise_value_undefined() {
  for level in [4, 20] {
    let mut option = swaption(SwaptionDirection::Receiver);
    option.exercise_schedule = ExerciseSchedule::new(vec![level]);
    option.coupon_schedule = TreeCouponSchedule::new(vec![level, level], vec![1.0, f64::NAN]);
    assert!(option.npv(&hw_tree()).is_nan());
    assert!(option.npv(&g2_tree()).is_nan());
  }
}

#[test]
fn missing_and_out_of_horizon_bermudan_coupons_have_no_cash_flow() {
  let hw = hw_tree();
  let g2 = g2_tree();
  let prices = |v: &BermudanSwaption<f64>| [v.npv(&hw), v.npv(&g2)];
  let mut option = swaption(SwaptionDirection::Payer);
  let expected = prices(&option);
  let mut levels = option.coupon_schedule.levels().to_vec();
  let mut accruals = option.coupon_schedule.accrual_factors().to_vec();
  levels.push(21);
  accruals.push(f64::NAN);
  option.coupon_schedule = TreeCouponSchedule::new(levels, accruals);
  assert_eq!(prices(&option), expected);

  option.coupon_schedule = TreeCouponSchedule::new(vec![], vec![]);
  let floating_only = prices(&option);
  assert!(floating_only.iter().all(|&price| price > 0.0));
  option.strike = f64::NAN;
  assert_eq!(prices(&option), floating_only);
}

#[test]
fn a_bermudan_with_no_profitable_exercise_is_worth_zero() {
  let payer = struck(SwaptionDirection::Payer, 1.0);
  assert_eq!(payer.npv(&hw_tree()), 0.0);
  assert_eq!(payer.npv(&g2_tree()), 0.0);
}

#[test]
fn a_curve_fitted_tree_and_a_generic_caller_price_through_the_trait() {
  fn npv_on(tree: &impl BermudanTree<f64>, swaption: &BermudanSwaption<f64>) -> f64 {
    tree.bermudan_valuation(swaption).npv
  }
  let payer = swaption(SwaptionDirection::Payer);
  assert_eq!(npv_on(&hw_tree(), &payer), payer.npv(&hw_tree()));
  assert_pinned(npv_on(&hw_tree(), &payer), HW_PAYER);
  let curve = stochastic_rs_quant::curves::DiscountCurve::from_zero_rates(
    ndarray::array![1.0, 5.0].view(),
    ndarray::array![0.03, 0.035].view(),
    stochastic_rs_quant::curves::InterpolationMethod::LinearOnZeroRates,
  );
  let fitted = CurveFittedHullWhiteTree::new(0.1, 0.012, &curve, 5.0, 20);
  assert_pinned(payer.npv(&fitted), 0.097_845_745_443_896_8);
}

/// Past the last pillar the flat zero rate of 148 underflows the discount factor to zero, so no
/// level shift prices the step there.
#[test]
fn a_curve_fitted_tree_prices_nan_where_its_curve_underflows() {
  let curve = stochastic_rs_quant::curves::DiscountCurve::from_zero_rates(
    ndarray::array![1.0, 5.0].view(),
    ndarray::array![0.03, 148.0].view(),
    stochastic_rs_quant::curves::InterpolationMethod::LinearOnZeroRates,
  );
  assert!(curve.discount_factor(5.0) > 0.0);
  assert_eq!(curve.discount_factor(5.25), 0.0);
  let fitted = CurveFittedHullWhiteTree::<f64>::new(0.1, 0.012, &curve, 6.0, 24);
  let bond = fitted.zero_coupon_bond_price();
  assert!(bond.is_nan(), "{bond}");
}

struct OwnTree(HullWhiteTree<f64>);

impl BermudanTree<f64> for OwnTree {
  fn bermudan_valuation(&self, swaption: &BermudanSwaption<f64>) -> BermudanSwaptionValuation<f64> {
    one_factor_valuation(swaption, self.0.tree(), self.0.model())
  }
}

#[test]
fn a_callers_own_tree_prices_through_the_one_factor_helper() {
  let payer = swaption(SwaptionDirection::Payer);
  assert_eq!(payer.npv(&OwnTree(hw_tree())), payer.npv(&hw_tree()));
}

#[test]
fn a_bermudan_swaption_snaps_its_dates_to_tree_levels() {
  let dates = BermudanDates::new(
    d(2024, 1, 15),
    DayCountConvention::Actual365Fixed,
    (1..=4).map(|i| d(2024 + i, 1, 15)).collect(),
    (1..=5).map(|i| d(2024 + i, 1, 15)).collect(),
    vec![1.0; 5],
  );
  let swaption = BermudanSwaption::from_dates(SwaptionDirection::Payer, 0.045, 100.0, &dates, 0.25);
  assert_eq!(swaption.exercise_schedule.levels(), [4, 8, 12, 16]);
  assert_eq!(swaption.coupon_schedule.levels(), [4, 8, 12, 16, 20]);
  let on_levels = self::swaption(SwaptionDirection::Payer);
  assert_eq!(swaption.npv(&hw_tree()), on_levels.npv(&hw_tree()));
  assert_pinned(swaption.npv(&hw_tree()), HW_PAYER);
}

/// A deterministic tree sits on the exact mean, `σ = 0` and `a = 0` included, and `|ρ| = 1` builds.
#[test]
fn the_domains_boundaries_build_and_price() {
  let mean = |t: f64| 0.05 + (0.03 - 0.05) * (-0.1 * t).exp();
  let left_sum = (0..20).map(|i| mean(i as f64 * 0.25) * 0.25).sum::<f64>();
  let mut params = HW;
  params.sigma = 0.0;
  let flat = HullWhiteTreeModel::<f64>::new(params);
  let bond = HullWhiteTree::new(flat, 5.0, 20).zero_coupon_bond_price();
  assert!((bond - (-left_sum).exp()).abs() < 1e-14, "{bond}");
  let mut params = HW;
  params.mean_reversion = 0.0;
  let ho_lee = HullWhiteTreeModel::<f64>::new(params);
  let bond = HullWhiteTree::new(ho_lee, 5.0, 20).zero_coupon_bond_price();
  assert!(bond.is_finite() && bond > 0.0 && bond < 1.0, "{bond}");
  for rho in [-1.0, 1.0] {
    let mut params = G2;
    params.rho = rho;
    let model = G2ppTreeModel::<f64>::new(0.002, -0.001, params);
    let bond = G2ppTree::new(model, 5.0, 20).zero_coupon_bond_price();
    assert!(
      bond.is_finite() && bond > 0.0 && bond < 1.0,
      "rho {rho}: {bond}"
    );
  }
}

#[test]
#[should_panic(
  expected = "mean_reversion must satisfy `mean_reversion.is_finite() && mean_reversion >= T::zero()`, got mean_reversion = -0.1"
)]
fn a_mean_fleeing_hull_white_model_is_a_precondition() {
  let mut params = HW;
  params.mean_reversion = -0.1;
  HullWhiteTreeModel::<f64>::new(params);
}

#[test]
#[should_panic(expected = "theta must satisfy `theta.is_finite()`, got theta = NaN")]
fn a_nan_hull_white_level_is_a_precondition() {
  let mut params = HW;
  params.theta = f64::NAN;
  HullWhiteTreeModel::<f64>::new(params);
}

#[test]
#[should_panic(
  expected = "long_run_rate must satisfy `long_run_rate.is_finite() && long_run_rate > T::zero()`, got long_run_rate = 0.0"
)]
fn a_black_karasinski_rate_at_zero_is_a_precondition() {
  let mut params = BK;
  params.long_run_rate = 0.0;
  BlackKarasinskiTreeModel::<f64>::new(params);
}

#[test]
#[should_panic(
  expected = "sigma must satisfy `sigma.is_finite() && sigma >= T::zero()`, got sigma = inf"
)]
fn an_infinite_black_karasinski_volatility_is_a_precondition() {
  let mut params = BK;
  params.sigma = f64::INFINITY;
  BlackKarasinskiTreeModel::<f64>::new(params);
}

#[test]
#[should_panic(
  expected = "rho must satisfy `(-T::one()..=T::one()).contains(&rho)`, got rho = 1.5"
)]
fn a_g2pp_correlation_past_one_is_a_precondition() {
  let mut params = G2;
  params.rho = 1.5;
  G2ppTreeModel::<f64>::new(0.0, 0.0, params);
}

#[test]
#[should_panic(
  expected = "rho must satisfy `(-T::one()..=T::one()).contains(&rho)`, got rho = NaN"
)]
fn a_nan_g2pp_correlation_is_a_precondition() {
  let mut params = G2;
  params.rho = f64::NAN;
  G2ppTreeModel::<f64>::new(0.0, 0.0, params);
}

#[test]
#[should_panic(
  expected = "sigma_y must satisfy `sigma_y.is_finite() && sigma_y >= T::zero()`, got sigma_y = -0.005"
)]
fn a_negative_g2pp_volatility_is_a_precondition() {
  let mut params = G2;
  params.sigma_y = -0.005;
  G2ppTreeModel::<f64>::new(0.0, 0.0, params);
}

#[test]
#[should_panic(
  expected = "horizon must satisfy `horizon.is_finite() && horizon > T::zero()`, got horizon = 0.0"
)]
fn a_tree_without_a_horizon_is_a_precondition() {
  HullWhiteTree::new(HullWhiteTreeModel::new(HW), 0.0, 20);
}

#[test]
#[should_panic(expected = "steps must satisfy `steps > 0`, got steps = 0")]
fn a_tree_without_a_step_is_a_precondition() {
  G2ppTree::new(G2ppTreeModel::new(0.0, 0.0, G2), 5.0, 0);
}

/// The fields are public, so the tree checks a model a struct literal built.
#[test]
#[should_panic(
  expected = "sigma must satisfy `sigma.is_finite() && sigma >= T::zero()`, got sigma = -0.01"
)]
fn a_tree_model_rechecks_a_replacement_volatility() {
  let _ = HullWhiteTreeModel::<f64>::new(HW).with_sigma(-0.01);
}

#[test]
#[should_panic(
  expected = "mean_reversion must satisfy `mean_reversion.is_finite() && mean_reversion >= T::zero()`, got mean_reversion = NaN"
)]
fn a_curve_fitted_tree_checks_its_mean_reversion() {
  let curve = stochastic_rs_quant::curves::DiscountCurve::from_zero_rates(
    ndarray::array![1.0, 5.0].view(),
    ndarray::array![0.03, 0.035].view(),
    stochastic_rs_quant::curves::InterpolationMethod::LinearOnZeroRates,
  );
  CurveFittedHullWhiteTree::new(f64::NAN, 0.012, &curve, 5.0, 20);
}

const HW_ZCB: f64 = 0.845_050_365_283_299_2;
const BK_ZCB: f64 = 0.807_717_097_467_35;
const G2_ZCB: f64 = 0.814_831_268_530_417_7;
const HW_PAYER: f64 = 0.064_073_271_966_676_55;
const HW_RECEIVER: f64 = 8.187_272_396_507_296;
const BK_PAYER: f64 = 0.008_026_751_004_676_364;
const BK_RECEIVER: f64 = 4.130_389_556_069_25;
const G2_PAYER: f64 = 0.057_901_985_908_091_126;
const G2_RECEIVER: f64 = 5.941_117_977_275_592;

#[test]
fn replacing_exercise_levels_keeps_them_sorted_and_unique() {
  let levels = ExerciseSchedule::new(vec![8, 4]).with_levels(vec![20, 4, 8, 20, 4]);
  assert_eq!(levels.levels(), &[4, 8, 20]);
  assert!(levels.contains(20) && !levels.contains(12));
}
