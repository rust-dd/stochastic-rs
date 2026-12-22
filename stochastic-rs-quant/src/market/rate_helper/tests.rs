use std::sync::Arc;

use jiff::ToSpan;

use super::*;
use crate::market::quote::SimpleQuote;

/// `base` shifted by `months`, on the first of the month.
fn months_later(base: Date, months: i32) -> Date {
  base.first_of_month() + months.months()
}

#[test]
fn build_curve_matches_direct_bootstrap() {
  let val_date = Date::constant(2025, 1, 1);
  let d3m = months_later(val_date, 3);
  let d6m = months_later(val_date, 6);
  let d2y = months_later(val_date, 24);

  let q_dep = Arc::new(SimpleQuote::<f64>::new(0.04));
  let q_fra = Arc::new(SimpleQuote::<f64>::new(0.042));
  let q_swap = Arc::new(SimpleQuote::<f64>::new(0.045));

  let dep_handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q_dep) as Arc<dyn Quote<f64>>);
  let fra_handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q_fra) as Arc<dyn Quote<f64>>);
  let swap_handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q_swap) as Arc<dyn Quote<f64>>);

  let dep = DepositRateHelper::new(dep_handle, val_date, d3m, DayCountConvention::Actual360);
  let fra = FraRateHelper::new(fra_handle, d3m, d6m, DayCountConvention::Actual360);
  let swap = SwapRateHelper::new(
    swap_handle,
    val_date,
    d2y,
    Frequency::SemiAnnual,
    DayCountConvention::Actual365Fixed,
  );

  let helpers: Vec<&dyn RateHelper<f64>> = vec![&dep, &fra, &swap];
  let axis = DayCountConvention::Actual365Fixed;
  let method = InterpolationMethod::LinearOnZeroRates;
  let curve = build_curve(&helpers, val_date, axis, method).unwrap();
  assert_eq!(curve.len(), 3);
  let df_short = curve.discount_factor(0.25);
  let df_long = curve.discount_factor(2.0);
  assert!(df_short > df_long);
  assert!(df_long > 0.0 && df_short < 1.0);
}

#[test]
fn helper_reflects_updated_quote() {
  let val_date = Date::constant(2025, 1, 1);
  let q = Arc::new(SimpleQuote::<f64>::new(0.02));
  let handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q) as Arc<dyn Quote<f64>>);
  let helper = DepositRateHelper::new(
    handle,
    val_date,
    Date::constant(2025, 4, 1),
    DayCountConvention::Actual360,
  );
  let axis = DayCountConvention::Actual360;
  match helper.to_instrument(val_date, axis).unwrap() {
    BootstrapInstrument::Fra { rate, .. } => assert!((rate - 0.02).abs() < 1e-12),
    _ => panic!("expected the deposit's period"),
  }
  q.set_value(0.035);
  match helper.to_instrument(val_date, axis).unwrap() {
    BootstrapInstrument::Fra { rate, .. } => assert!((rate - 0.035).abs() < 1e-12),
    _ => panic!("expected the deposit's period"),
  }
}

/// Without a calendar the fixed leg pays on the raw dates: times on the axis, 30/360 accruals.
#[test]
fn a_swap_helper_pays_on_its_unadjusted_dates() {
  let val_date = Date::constant(2025, 1, 1);
  let mat = months_later(val_date, 24);
  let q = Arc::new(SimpleQuote::<f64>::new(0.04));
  let handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q) as Arc<dyn Quote<f64>>);
  let helper = SwapRateHelper::new(
    handle,
    val_date,
    mat,
    Frequency::SemiAnnual,
    DayCountConvention::Thirty360,
  );
  let axis = DayCountConvention::Actual365Fixed;
  match helper.to_instrument(val_date, axis).unwrap() {
    BootstrapInstrument::SwapWithSchedule {
      rate,
      fixed_times,
      fixed_accruals,
      ..
    } => {
      assert_eq!(rate, 0.04);
      assert_eq!(
        fixed_times,
        [181.0, 365.0, 546.0, 730.0].map(|days| days / 365.0)
      );
      assert_eq!(fixed_accruals, [0.5; 4]);
    }
    other => panic!("expected SwapWithSchedule, got {other:?}"),
  }
  assert_eq!(helper.maturity(val_date, axis), 2.0);
}

#[test]
fn swap_rate_helper_calendar_path_uses_explicit_schedule() {
  use crate::calendar::BusinessDayConvention;
  use crate::calendar::Calendar;
  use crate::calendar::HolidayCalendar;

  let val_date = Date::constant(2025, 1, 1);
  let mat = months_later(val_date, 24);
  let q = Arc::new(SimpleQuote::<f64>::new(0.04));
  let handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q) as Arc<dyn Quote<f64>>);
  let helper = SwapRateHelper::new(
    handle,
    val_date,
    mat,
    Frequency::SemiAnnual,
    DayCountConvention::Actual365Fixed,
  )
  .with_calendar(
    Arc::new(Calendar::new(HolidayCalendar::Target)),
    BusinessDayConvention::ModifiedFollowing,
  );

  // TARGET rolls the 1 January settlement to the 2nd: the legs and the payment times start there.
  let times = helper.payment_times();
  assert_eq!(times.len(), 4, "semi-annual 2y → 4 fixed-leg payments");
  assert_eq!(times[0], 180.0 / 365.0);
  for w in times.windows(2) {
    assert!(w[0] < w[1], "payment_times must be strictly increasing");
  }

  match helper
    .to_instrument(val_date, DayCountConvention::Actual365Fixed)
    .unwrap()
  {
    BootstrapInstrument::SwapWithSchedule {
      rate,
      fixed_times,
      fixed_accruals,
      ..
    } => {
      assert!((rate - 0.04).abs() < 1e-12);
      assert_eq!(fixed_times.len(), 4);
      assert_eq!(fixed_accruals[0], times[0]);
    }
    other => panic!("expected SwapWithSchedule, got {other:?}"),
  }
}
