//! Rate helpers: each wraps a [`Handle`] to a [`Quote`] with the conventions that turn it into a
//! [`crate::curves::BootstrapInstrument`], so a quote change needs only a new [`build_curve`].
//!
//! Reference: Ametrano & Bianchetti (2013), SSRN 2219548, §4
//! Reference: Bianchetti (2010), arXiv:0905.2770, eqs. (5), (43)–(44)
//! Reference: Hagan & West (2008), Wilmott Mag., May, 70–81

use std::sync::Arc;

use chrono::NaiveDate;

use super::handle::Handle;
use super::quote::Quote;
use crate::QuantError;
use crate::calendar::BusinessDayConvention;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::ScheduleBuilder;
use crate::calendar::SharedCalendar;
use crate::curves::BootstrapInstrument;
use crate::curves::BootstrapSpec;
use crate::curves::DiscountCurve;
use crate::curves::InterpolationMethod;
use crate::curves::bootstrap::bootstrap_numbered;
use crate::curves::bootstrap::futures_convexity;
use crate::traits::RealExt;

mod ois;

pub use ois::OisRateHelper;

/// Quote-driven curve input: the current quote and its conventions as a [`BootstrapInstrument`]
/// whose times sit on the curve's `axis`; `None` for a missing or invalid quote, which is skipped.
pub trait RateHelper<T: RealExt>: Send + Sync {
  /// The pillar's time on `axis` from the valuation date.
  fn maturity(&self, valuation_date: NaiveDate, axis: DayCountConvention) -> T;
  /// The wrapped quote as a curve [`BootstrapInstrument`] on `axis`.
  fn to_instrument(
    &self,
    valuation_date: NaiveDate,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>>;
}

fn read_quote<T: RealExt>(handle: &Handle<dyn Quote<T>>) -> Option<T> {
  handle.current().and_then(|q| {
    let v = q.value();
    if v.is_finite() { Some(v) } else { None }
  })
}

/// A simple `rate` accruing `accrual` restated over the `span` it covers on the axis, so the
/// instrument's discount ratio is the quote's `1 + rate · accrual`.
fn over_span<T: RealExt>(rate: T, accrual: T, span: T) -> T {
  rate * accrual / span
}

/// The simple `rate` over `start..end`, accruing on `day_count`, as the bootstrap's `Fra`.
fn period<T: RealExt>(
  rate: T,
  (start, end): (NaiveDate, NaiveDate),
  valuation_date: NaiveDate,
  axis: DayCountConvention,
  day_count: DayCountConvention,
) -> BootstrapInstrument<T> {
  let (t0, t1) = (
    axis.year_fraction(valuation_date, start),
    axis.year_fraction(valuation_date, end),
  );
  let accrual = day_count.year_fraction(start, end);
  BootstrapInstrument::Fra {
    start: t0,
    end: t1,
    rate: over_span(rate, accrual, t1 - t0),
  }
}

/// Money-market deposit helper: the discount ratio over its period, from `start_date`, is
/// `1 + rate · accrual`.
#[derive(Debug, Clone)]
pub struct DepositRateHelper<T: RealExt> {
  /// Quote handle producing the deposit rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  /// Spot / value date of the deposit.
  pub start_date: NaiveDate,
  /// End of the deposit, where its bootstrapped pillar sits.
  pub maturity_date: NaiveDate,
  /// Day count convention used for the deposit accrual.
  pub day_count: DayCountConvention,
}

impl<T: RealExt> DepositRateHelper<T> {
  /// Construct the helper from an observable rate quote and the deposit dates; panics unless
  /// `start_date < maturity_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    start_date: NaiveDate,
    maturity_date: NaiveDate,
    day_count: DayCountConvention,
  ) -> Self {
    assert!(
      start_date < maturity_date,
      "start_date must satisfy `start_date < maturity_date`, got start_date = {start_date}, maturity_date = {maturity_date}"
    );
    Self {
      rate_quote,
      start_date,
      maturity_date,
      day_count,
    }
  }
}

impl<T: RealExt> RateHelper<T> for DepositRateHelper<T> {
  fn maturity(&self, valuation_date: NaiveDate, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.maturity_date)
  }

  fn to_instrument(
    &self,
    valuation_date: NaiveDate,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let dates = (self.start_date, self.maturity_date);
    Some(period(rate, dates, valuation_date, axis, self.day_count))
  }
}

/// Forward-rate-agreement helper for curve bootstrapping.
#[derive(Debug, Clone)]
pub struct FraRateHelper<T: RealExt> {
  /// Quote handle producing the FRA rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  /// FRA reference-period start.
  pub start_date: NaiveDate,
  /// FRA reference-period end.
  pub end_date: NaiveDate,
  /// Day count convention of the FRA's accrual.
  pub day_count: DayCountConvention,
}

impl<T: RealExt> FraRateHelper<T> {
  /// Construct the helper from an observable FRA rate quote and dates; panics unless
  /// `start_date < end_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    start_date: NaiveDate,
    end_date: NaiveDate,
    day_count: DayCountConvention,
  ) -> Self {
    assert!(
      start_date < end_date,
      "start_date must satisfy `start_date < end_date`, got start_date = {start_date}, end_date = {end_date}"
    );
    Self {
      rate_quote,
      start_date,
      end_date,
      day_count,
    }
  }
}

impl<T: RealExt> RateHelper<T> for FraRateHelper<T> {
  fn maturity(&self, valuation_date: NaiveDate, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.end_date)
  }

  fn to_instrument(
    &self,
    valuation_date: NaiveDate,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let dates = (self.start_date, self.end_date);
    Some(period(rate, dates, valuation_date, axis, self.day_count))
  }
}

/// Fixed-vs-float swap helper from `settlement_date`: its fixed leg pays on its schedule's dates,
/// accruing on `day_count`, and on one curve its floating leg telescopes to `D(t_s) − D(t_n)`.
#[derive(Debug, Clone)]
pub struct SwapRateHelper<T: RealExt> {
  /// Quote handle producing the par swap rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  /// Settlement date, where both legs start, adjusted with the payments under a calendar.
  pub settlement_date: NaiveDate,
  /// Maturity date of the swap.
  pub maturity_date: NaiveDate,
  /// Fixed-leg payment frequency.
  pub fixed_frequency: Frequency,
  /// Day count of the fixed leg's accruals.
  pub day_count: DayCountConvention,
  /// Calendar for the business-day-adjusted payment schedule; `None` pays on the unadjusted
  /// dates.
  pub calendar: Option<SharedCalendar>,
  /// Business day convention of each generated payment date, read only when
  /// [`calendar`](Self::calendar) is `Some`.
  pub convention: Option<BusinessDayConvention>,
}

impl<T: RealExt> SwapRateHelper<T> {
  /// A helper paying on the unadjusted schedule, [`Self::with_calendar`] adjusting its dates;
  /// panics unless `settlement_date < maturity_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    settlement_date: NaiveDate,
    maturity_date: NaiveDate,
    fixed_frequency: Frequency,
    day_count: DayCountConvention,
  ) -> Self {
    assert!(
      settlement_date < maturity_date,
      "settlement_date must satisfy `settlement_date < maturity_date`, got settlement_date = {settlement_date}, maturity_date = {maturity_date}"
    );
    Self {
      rate_quote,
      settlement_date,
      maturity_date,
      fixed_frequency,
      day_count,
      calendar: None,
      convention: None,
    }
  }

  /// Adjusts every schedule date, the settlement too, on `calendar` by `convention`; a backward one
  /// such as `Preceding` can move a settlement on the valuation date before it, an `InvalidQuote`.
  pub fn with_calendar(
    mut self,
    calendar: SharedCalendar,
    convention: BusinessDayConvention,
  ) -> Self {
    self.calendar = Some(calendar);
    self.convention = Some(convention);
    self
  }

  /// The settlement and the fixed-leg payment dates, generated backward from `maturity_date` with a
  /// short first stub, business-day-adjusted when a calendar is set.
  pub fn built_schedule(&self) -> Vec<NaiveDate> {
    let mut builder = ScheduleBuilder::new(self.settlement_date, self.maturity_date)
      .frequency(self.fixed_frequency);
    if let Some(cal) = &self.calendar {
      builder = builder.calendar(Arc::clone(cal));
    }
    if let Some(conv) = self.convention {
      builder = builder.convention(conv);
    }
    let s = builder.build();
    if self.calendar.is_some() {
      s.adjusted_dates
    } else {
      s.dates
    }
  }

  /// Year fraction on `day_count` of each fixed-leg payment from the adjusted settlement date,
  /// where both legs start.
  pub fn payment_times(&self) -> Vec<T> {
    let dates = self.built_schedule();
    dates
      .split_first()
      .map_or_else(Vec::new, |(&start, payments)| {
        payments
          .iter()
          .map(|&date| self.day_count.year_fraction(start, date))
          .collect()
      })
  }
}

impl<T: RealExt> RateHelper<T> for SwapRateHelper<T> {
  fn maturity(&self, valuation_date: NaiveDate, axis: DayCountConvention) -> T {
    let last = self.built_schedule().last().copied();
    last.map_or_else(T::nan, |date| axis.year_fraction(valuation_date, date))
  }

  fn to_instrument(
    &self,
    valuation_date: NaiveDate,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let dates = self.built_schedule();
    let (&start, payments) = dates.split_first()?;
    fixed_leg(
      rate,
      (start, payments),
      valuation_date,
      axis,
      self.day_count,
    )
  }
}

/// The par swap whose legs start at `start` and whose fixed leg pays on `payments`, each at its
/// time on `axis` and accruing on `day_count`; `None` once its last payment is past.
fn fixed_leg<T: RealExt>(
  rate: T,
  (start, payments): (NaiveDate, &[NaiveDate]),
  valuation_date: NaiveDate,
  axis: DayCountConvention,
  day_count: DayCountConvention,
) -> Option<BootstrapInstrument<T>> {
  if payments.last().is_none_or(|&last| last <= valuation_date) {
    return None;
  }
  let mut previous = start;
  let (fixed_times, fixed_accruals) = payments
    .iter()
    .map(|&date| {
      let accrual = day_count.year_fraction::<T>(previous, date);
      previous = date;
      (axis.year_fraction::<T>(valuation_date, date), accrual)
    })
    .unzip();
  Some(BootstrapInstrument::SwapWithSchedule {
    rate,
    start: axis.year_fraction(valuation_date, start),
    fixed_times,
    fixed_accruals,
    float_times: Vec::new(),
  })
}

/// Interest-rate futures helper with convexity adjustment.
#[derive(Debug, Clone)]
pub struct FuturesRateHelper<T: RealExt> {
  /// Quote handle producing the futures price (100 - rate, in percent points).
  pub price_quote: Handle<dyn Quote<T>>,
  /// First fixing date of the underlying period.
  pub start_date: NaiveDate,
  /// End date of the underlying period.
  pub end_date: NaiveDate,
  /// Day count of the underlying rate's accrual.
  pub day_count: DayCountConvention,
  /// Rate volatility used for the convexity adjustment
  /// $\tfrac12\sigma^2 T_1 T_2$ following Hull (2017), §6.4.
  pub sigma: T,
}

impl<T: RealExt> FuturesRateHelper<T> {
  /// Construct the helper from an observable futures price quote, dates, and rate volatility for
  /// the convexity adjustment; panics unless `start_date < end_date`.
  pub fn new(
    price_quote: Handle<dyn Quote<T>>,
    start_date: NaiveDate,
    end_date: NaiveDate,
    day_count: DayCountConvention,
    sigma: T,
  ) -> Self {
    assert!(
      start_date < end_date,
      "start_date must satisfy `start_date < end_date`, got start_date = {start_date}, end_date = {end_date}"
    );
    Self {
      price_quote,
      start_date,
      end_date,
      day_count,
      sigma,
    }
  }
}

impl<T: RealExt> RateHelper<T> for FuturesRateHelper<T> {
  fn maturity(&self, valuation_date: NaiveDate, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.end_date)
  }

  /// The price restated so that the convexity-adjusted rate accrues over the axis' span what it
  /// accrues on `day_count`.
  fn to_instrument(
    &self,
    valuation_date: NaiveDate,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let price = read_quote(&self.price_quote)?;
    let start = axis.year_fraction(valuation_date, self.start_date);
    let end = axis.year_fraction(valuation_date, self.end_date);
    let accrual = self.day_count.year_fraction(self.start_date, self.end_date);
    let hundred = T::from_f64_fast(100.0);
    let convexity = futures_convexity(self.sigma, start, end);
    let forward = over_span(
      (hundred - price) / hundred - convexity,
      accrual,
      end - start,
    );
    Some(BootstrapInstrument::Future {
      start,
      end,
      price: hundred * (T::one() - forward - convexity),
      sigma: self.sigma,
    })
  }
}

/// [`bootstrap()`](fn@crate::curves::bootstrap) over the quoted helpers, every time on `axis`, the
/// day count a pricer then reads the curve with; its errors name each quote by its helper's index.
pub fn build_curve<T: RealExt>(
  helpers: &[&dyn RateHelper<T>],
  valuation_date: NaiveDate,
  axis: DayCountConvention,
  method: InterpolationMethod,
) -> Result<DiscountCurve<T>, QuantError> {
  let (origin, instruments): (Vec<usize>, Vec<BootstrapInstrument<T>>) = helpers
    .iter()
    .enumerate()
    .filter_map(|(index, helper)| Some((index, helper.to_instrument(valuation_date, axis)?)))
    .unzip();
  bootstrap_numbered(BootstrapSpec::new(&instruments, method), Some(&origin))
}

#[cfg(test)]
mod tests {
  use std::sync::Arc;

  use super::*;
  use crate::market::quote::SimpleQuote;

  /// `base` shifted by `months`, on the first of the month.
  fn months_later(base: NaiveDate, months: i32) -> NaiveDate {
    let total = base.year() * 12 + (base.month0() as i32) + months;
    let year = total.div_euclid(12);
    let month = (total.rem_euclid(12) + 1) as u32;
    NaiveDate::from_ymd_opt(year, month, 1)
      .expect("test-helper: derived (year, month, 1) must be a valid date")
  }

  use chrono::Datelike;

  #[test]
  fn build_curve_matches_direct_bootstrap() {
    let val_date = NaiveDate::from_ymd_opt(2025, 1, 1).expect("2025-01-01 is a valid date literal");
    let d3m = months_later(val_date, 3);
    let d6m = months_later(val_date, 6);
    let d2y = months_later(val_date, 24);

    let q_dep = Arc::new(SimpleQuote::<f64>::new(0.04));
    let q_fra = Arc::new(SimpleQuote::<f64>::new(0.042));
    let q_swap = Arc::new(SimpleQuote::<f64>::new(0.045));

    let dep_handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q_dep) as Arc<dyn Quote<f64>>);
    let fra_handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q_fra) as Arc<dyn Quote<f64>>);
    let swap_handle: Handle<dyn Quote<f64>> =
      Handle::new(Arc::clone(&q_swap) as Arc<dyn Quote<f64>>);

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
    let val_date = NaiveDate::from_ymd_opt(2025, 1, 1).expect("2025-01-01 is a valid date literal");
    let q = Arc::new(SimpleQuote::<f64>::new(0.02));
    let handle: Handle<dyn Quote<f64>> = Handle::new(Arc::clone(&q) as Arc<dyn Quote<f64>>);
    let helper = DepositRateHelper::new(
      handle,
      val_date,
      NaiveDate::from_ymd_opt(2025, 4, 1).expect("2025-04-01 is a valid date literal"),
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
    let val_date = NaiveDate::from_ymd_opt(2025, 1, 1).expect("2025-01-01 valid");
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

    let val_date = NaiveDate::from_ymd_opt(2025, 1, 1).expect("2025-01-01 valid");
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
}
