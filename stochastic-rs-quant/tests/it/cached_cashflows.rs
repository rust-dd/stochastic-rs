use jiff::civil::date as d;
use ndarray::array;
use stochastic_rs_quant::calendar::DayCountConvention;
use stochastic_rs_quant::calendar::Frequency;
use stochastic_rs_quant::calendar::Schedule;
use stochastic_rs_quant::calendar::ScheduleBuilder;
use stochastic_rs_quant::cashflows::AccrualPeriod;
use stochastic_rs_quant::cashflows::Cashflow;
use stochastic_rs_quant::cashflows::FloatingIndex;
use stochastic_rs_quant::cashflows::IborIndex;
use stochastic_rs_quant::cashflows::Leg;
use stochastic_rs_quant::cashflows::NotionalSchedule;
use stochastic_rs_quant::cashflows::RateTenor;
use stochastic_rs_quant::curves::DiscountCurve;
use stochastic_rs_quant::curves::InterpolationMethod;
use stochastic_rs_quant::fx::currency::EUR;
use stochastic_rs_quant::fx::currency::USD;
use stochastic_rs_quant::instruments::AmortizingFixedRateBond;
use stochastic_rs_quant::instruments::BasisSwap;
use stochastic_rs_quant::instruments::CrossCurrencyBasisSwap;
use stochastic_rs_quant::instruments::CrossCurrencySwapDirection;
use stochastic_rs_quant::instruments::CurrencyLeg;
use stochastic_rs_quant::instruments::FixedRateBond;
use stochastic_rs_quant::instruments::FloatingRateBond;
use stochastic_rs_quant::instruments::InflationLinkedBond;
use stochastic_rs_quant::instruments::SwaptionDirection;
use stochastic_rs_quant::instruments::VanillaInterestRateSwap;
use stochastic_rs_quant::market::FixingHistory;

const A360: DayCountConvention = DayCountConvention::Actual360;
const A365: DayCountConvention = DayCountConvention::Actual365Fixed;
const SEMI: Frequency = Frequency::SemiAnnual;

fn schedule() -> Schedule {
  ScheduleBuilder::new(d(2024, 1, 5), d(2025, 1, 5))
    .frequency(SEMI)
    .build()
}

fn index(name: &str) -> FloatingIndex<f64> {
  FloatingIndex::Ibor(IborIndex::new(name, RateTenor::ThreeMonths, A360))
}

fn assert_same_leg(left: &Leg<f64>, right: &Leg<f64>) {
  let curve = DiscountCurve::from_zero_rates(
    array![0.5, 2.0, 5.0].view(),
    array![0.02, 0.025, 0.03].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let flows = |leg: &Leg<f64>| {
    leg
      .cashflows()
      .iter()
      .map(|cash| {
        let amount = cash.amount(&curve, d(2023, 12, 1), A365);
        assert!(amount.is_finite());
        (cash.payment_date(), amount.to_bits())
      })
      .collect::<Vec<_>>()
  };
  assert_eq!(flows(left), flows(right));
}

#[test]
fn the_accrual_factor_tracks_dates_and_convention() {
  let end = d(2025, 1, 1);
  let p = AccrualPeriod::<f64>::new(d(2024, 1, 1), end, end, A360);
  assert_eq!(p.accrual_factor(), 366.0 / 360.0);
  let p = p.with_day_count(A365).with_accrual_start(d(2024, 1, 2));
  assert_eq!(p.accrual_factor(), 1.0);
  let p = p
    .with_accrual_end(d(2024, 12, 31))
    .with_payment_date(d(2025, 1, 3));
  assert_eq!(p.accrual_factor(), 364.0 / 365.0);
  assert_eq!(p.payment_date(), d(2025, 1, 3));
}

#[test]
fn changing_the_annual_rate_reprices_the_stored_coupon() {
  let s = ScheduleBuilder::new(d(2024, 1, 1), d(2025, 1, 1))
    .frequency(Frequency::Annual)
    .build();
  let bond = |rate| FixedRateBond::new(&s, 100.0, rate, Frequency::Annual, A360);
  let coupon = |b: &FixedRateBond<f64>| match &b.leg().cashflows()[0] {
    Cashflow::Fixed(c) => c.amount(),
    _ => panic!(),
  };
  let before = bond(0.025);
  assert_eq!(coupon(&before), 2.5416666666666665);
  let after = before.with_coupon_rate(0.05);
  assert_eq!(coupon(&after), 5.083333333333333);
  assert_same_leg(after.leg(), bond(0.05).leg());
}

#[test]
#[should_panic(expected = "index_ratios.len() == periods")]
fn index_updates_require_one_ratio_per_payment() {
  let _ = InflationLinkedBond::new(
    &schedule(),
    100.0,
    0.01,
    SEMI,
    A360,
    1.0,
    array![1.01, 1.02],
  )
  .with_index_ratios(array![1.03]);
}

#[test]
#[should_panic(expected = "next <= current")]
fn the_first_balance_cannot_fall_below_the_second() {
  let _ = AmortizingFixedRateBond::new(
    &schedule(),
    NotionalSchedule::bullet(2, 100.0),
    0.03,
    SEMI,
    A360,
  )
  .with_initial_notional(80.0);
}

#[test]
fn coupons_and_redemptions_follow_the_updated_terms() {
  let s = schedule();
  let bond = FixedRateBond::new(&s, 100.0, 0.025, SEMI, A360)
    .with_coupon_rate(0.05)
    .with_face_value(200.0)
    .with_coupon_day_count(A365);
  let fresh = FixedRateBond::new(&s, 200.0, 0.05, SEMI, A365);
  assert_same_leg(bond.leg(), fresh.leg());
  assert_eq!(
    bond.accrued_interest(d(2024, 4, 7)),
    fresh.accrued_interest(d(2024, 4, 7))
  );

  let profile = || NotionalSchedule::from_array(array![140.0, 85.0]);
  let amort =
    AmortizingFixedRateBond::new(&s, NotionalSchedule::bullet(2, 100.0), 0.03, SEMI, A360)
      .with_notionals(profile())
      .with_coupon_day_count(A365)
      .with_coupon_rate(0.06);
  let fresh = AmortizingFixedRateBond::new(&s, profile(), 0.06, SEMI, A365);
  assert_eq!(amort.initial_notional(), 140.0);
  assert_same_leg(amort.leg(), fresh.leg());
}

#[test]
fn a_new_spread_keeps_known_fixings_and_a_new_index_clears_them() {
  let s = schedule();
  let fixes = FixingHistory::new();
  fixes.add_fixing(d(2024, 1, 5), 0.039);
  let b = FloatingRateBond::new(&s, 100.0, index("USD-3M"), 0.01, A360)
    .with_fixings(&fixes)
    .with_face_value(125.0)
    .with_coupon_day_count(A365)
    .with_spread(0.02);
  let fresh = FloatingRateBond::new(&s, 125.0, index("USD-3M"), 0.02, A365).with_fixings(&fixes);
  assert_same_leg(b.leg(), fresh.leg());
  let same = b.clone().with_index(b.index().clone());
  let Cashflow::Floating(coupon) = &same.leg().cashflows()[0] else {
    panic!()
  };
  assert_eq!(coupon.observed_rate, Some(0.039));
  let replaced = b.with_index(index("EUR-3M"));
  let Cashflow::Floating(coupon) = &replaced.leg().cashflows()[0] else {
    panic!()
  };
  assert_eq!(coupon.observed_rate, None);
  assert_same_leg(
    replaced.leg(),
    FloatingRateBond::new(&s, 125.0, index("EUR-3M"), 0.02, A365).leg(),
  );
}

#[test]
fn indexed_coupons_and_accruals_agree_after_repricing() {
  let s = schedule();
  let b = InflationLinkedBond::new(&s, 100.0, 0.01, SEMI, A360, 1.0, array![1.01, 1.02])
    .with_index_ratios(array![1.03, 1.07])
    .with_base_index_ratio(1.01)
    .with_real_face_value(125.0)
    .with_real_coupon_rate(0.035)
    .with_coupon_day_count(A365);
  let fresh = InflationLinkedBond::new(&s, 125.0, 0.035, SEMI, A365, 1.01, array![1.03, 1.07]);
  assert_same_leg(b.leg(), fresh.leg());
  for date in [d(2024, 4, 7), d(2024, 9, 13)] {
    assert_eq!(b.accrued_interest(date), fresh.accrued_interest(date));
  }
}

#[test]
fn swap_rates_and_notionals_update_the_corresponding_legs() {
  let s = schedule();
  let swap = |notional, rate| {
    VanillaInterestRateSwap::new(
      SwaptionDirection::Payer,
      &s,
      &s,
      notional,
      rate,
      A365,
      index("USD-3M"),
      0.0,
      A360,
    )
  };
  let other = swap(90.0, 0.01);
  let changed = swap(100.0, 0.02)
    .with_notional(115.0)
    .with_fixed_rate(0.04)
    .with_floating_leg(other.floating_leg().clone())
    .with_fixed_leg(other.fixed_leg().clone());
  let fresh = swap(115.0, 0.04);
  assert_same_leg(changed.fixed_leg(), fresh.fixed_leg());
  assert_same_leg(changed.floating_leg(), fresh.floating_leg());

  let basis = |pay, receive| {
    BasisSwap::new(
      &s,
      &s,
      100.0,
      index("A"),
      pay,
      A360,
      110.0,
      index("B"),
      receive,
      A365,
    )
  };
  let changed = basis(0.0, 0.0)
    .with_receive_spread(-0.02)
    .with_pay_spread(0.03);
  let fresh = basis(0.03, -0.02);
  assert_same_leg(changed.pay_leg(), fresh.pay_leg());
  assert_same_leg(changed.receive_leg(), fresh.receive_leg());

  let leg = |currency, spread| CurrencyLeg {
    currency,
    notional: 100.0,
    index: index("3M"),
    spread,
    day_count: A360,
    schedule: s.clone(),
  };
  let fx = |domestic, foreign| {
    CrossCurrencyBasisSwap::new(
      CrossCurrencySwapDirection::PayDomesticReceiveForeign,
      1.1,
      leg(USD, domestic),
      leg(EUR, foreign),
      true,
    )
  };
  let changed = fx(0.0, 0.0)
    .with_domestic_spread(-0.01)
    .with_foreign_spread(0.012);
  let changed = changed.with_domestic_leg(fx(0.03, 0.03).domestic_leg().clone());
  let fresh = fx(-0.01, 0.012);
  assert_same_leg(changed.domestic_leg(), fresh.domestic_leg());
  assert_same_leg(changed.foreign_leg(), fresh.foreign_leg());
}

#[test]
#[should_panic(expected = "floating coupons")]
fn a_fixed_coupon_cannot_replace_the_floating_leg() {
  let s = schedule();
  let swap = VanillaInterestRateSwap::new(
    SwaptionDirection::Payer,
    &s,
    &s,
    100.0,
    0.03,
    A365,
    index("USD-3M"),
    0.0,
    A360,
  );
  let _ = swap.clone().with_floating_leg(swap.fixed_leg().clone());
}
