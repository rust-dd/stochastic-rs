use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use jiff::civil::date;

use super::*;
use crate::calendar::CalendarExt;
use crate::market::RelinkableHandle;
use crate::market::SimpleQuote;

thread_local! {
  pub(super) static SCHEDULE_BUILDS: Cell<usize> = const { Cell::new(0) };
  pub(super) static LEG_BUILDS: Cell<usize> = const { Cell::new(0) };
}

const BASIS: DayCountConvention = DayCountConvention::Actual360;

const AXIS: DayCountConvention = DayCountConvention::Actual365Fixed;

const START: Date = Date::constant(2025, 1, 3);

const END: Date = Date::constant(2026, 1, 3);

fn swap(quote: Handle<dyn Quote<f64>>) -> SwapRateHelper<f64> {
  SwapRateHelper::new(quote, START, END, Frequency::SemiAnnual, BASIS)
}

fn payments(
  helper: &SwapRateHelper<f64>,
  valuation: Date,
  axis: DayCountConvention,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
  let Some(BootstrapInstrument::SwapWithSchedule {
    rate,
    start,
    fixed_times,
    fixed_accruals,
    ..
  }) = helper.to_instrument(valuation, axis)
  else {
    panic!("expected a live swap");
  };
  (rate, start, fixed_times, fixed_accruals)
}

#[test]
fn quote_updates_and_relinks_reuse_the_dated_swap_leg() {
  let quote = Arc::new(SimpleQuote::new(0.03));
  let link = RelinkableHandle::<dyn Quote<f64>>::new(quote.clone());
  let helper = swap(link.handle());
  SCHEDULE_BUILDS.set(0);
  LEG_BUILDS.set(0);
  let (_, start, times, accruals) = payments(&helper, START, AXIS);
  quote.set_value(0.04);
  assert_eq!(payments(&helper, START, AXIS).0, 0.04);
  quote.set_value(f64::NAN);
  assert!(helper.to_instrument(START, AXIS).is_none());
  link.unlink();
  assert!(helper.to_instrument(START, AXIS).is_none());
  link.link_to(Arc::new(SimpleQuote::new(0.05)));
  assert_eq!(
    payments(&helper, START, AXIS),
    (0.05, start, times, accruals)
  );
  assert_eq!(helper.maturity(START, AXIS), 1.0);
  assert_eq!(helper.payment_times(), [181.0 / 360.0, 365.0 / 360.0]);
  assert_eq!((SCHEDULE_BUILDS.get(), LEG_BUILDS.get()), (1, 1));
}

#[test]
fn the_valuation_date_axis_and_swap_terms_select_the_payment_times() {
  let quote = Arc::new(SimpleQuote::new(0.03));
  let mut helper = swap(Handle::new(quote));
  let (_, start, times, accruals) = payments(&helper, START, AXIS);
  assert_eq!(start, 0.0);
  assert_eq!(times, [181.0 / 365.0, 1.0]);
  assert_eq!(accruals, [181.0 / 360.0, 184.0 / 360.0]);
  let earlier = date(2025, 1, 2);
  let (_, start, times, basis) = payments(&helper, earlier, AXIS);
  assert_eq!(start, 1.0 / 365.0);
  assert_eq!(times, [182.0 / 365.0, 366.0 / 365.0]);
  assert_eq!(basis, accruals);
  assert_eq!(
    payments(&helper, earlier, BASIS).2,
    [182.0 / 360.0, 366.0 / 360.0]
  );
  assert!(helper.to_instrument(END, AXIS).is_none());
  assert_eq!(payments(&helper, START, AXIS).3, accruals);

  let original = helper.clone();
  helper.day_count = DayCountConvention::Thirty360;
  assert_eq!(payments(&helper, START, AXIS).3, [0.5, 0.5]);
  helper.fixed_frequency = Frequency::Annual;
  assert_eq!(payments(&helper, START, AXIS).3, [1.0]);
  helper.settlement_date = date(2025, 2, 3);
  assert_eq!(payments(&helper, START, AXIS).1, 31.0 / 365.0);
  helper.maturity_date = date(2026, 2, 3);
  assert_eq!(payments(&helper, START, AXIS).2, [396.0 / 365.0]);
  assert_eq!(payments(&original, START, AXIS).3, accruals);
}

#[derive(Debug)]
struct Holiday(AtomicBool);

impl CalendarExt for Holiday {
  fn is_business_day(&self, date: Date) -> bool {
    date != END || !self.0.load(Ordering::Relaxed)
  }
}

#[test]
fn a_shared_calendar_can_change_without_a_relink() {
  let quote = Arc::new(SimpleQuote::new(0.03));
  let helper = swap(Handle::new(quote));
  assert_eq!(payments(&helper, START, AXIS).2[1], 1.0);
  let holiday = Arc::new(Holiday(AtomicBool::new(true)));
  let mut helper = helper.with_calendar(holiday.clone(), BusinessDayConvention::Following);
  assert_eq!(payments(&helper, START, AXIS).2[1], 366.0 / 365.0);
  let builds = (SCHEDULE_BUILDS.get(), LEG_BUILDS.get());
  assert_eq!(payments(&helper.clone(), START, AXIS).3[1], 185.0 / 360.0);
  assert_eq!((SCHEDULE_BUILDS.get(), LEG_BUILDS.get()), builds);
  holiday.0.store(false, Ordering::Relaxed);
  assert_eq!(payments(&helper, START, AXIS).3[1], 184.0 / 360.0);
  holiday.0.store(true, Ordering::Relaxed);
  assert_eq!(helper.maturity(START, AXIS), 366.0 / 365.0);
  helper.convention = Some(BusinessDayConvention::Preceding);
  assert_eq!(payments(&helper, START, AXIS).2[1], 364.0 / 365.0);
  helper.calendar = None;
  assert_eq!(payments(&helper, START, AXIS).2[1], 1.0);
}

#[test]
fn concurrent_clones_keep_their_own_dates_and_accruals() {
  let quote = Handle::<dyn Quote<f64>>::new(Arc::new(SimpleQuote::new(0.03)));
  let first = swap(quote.clone());
  let mut second = first.clone();
  second.fixed_frequency = Frequency::Quarterly;
  second.day_count = AXIS;
  let mut independent = swap(quote.clone());
  independent.fixed_frequency = Frequency::Quarterly;
  independent.day_count = AXIS;
  let earlier = date(2025, 1, 2);
  let a = payments(&swap(quote), START, AXIS);
  let b = payments(&independent, earlier, BASIS);
  let barrier = std::sync::Barrier::new(2);
  std::thread::scope(|scope| {
    for (helper, valuation, axis, expected) in
      [(&first, START, AXIS, a), (&second, earlier, BASIS, b)]
    {
      let barrier = &barrier;
      scope.spawn(move || {
        barrier.wait();
        for _ in 0..128 {
          assert_eq!(payments(helper, valuation, axis), expected);
        }
      });
    }
  });
}
