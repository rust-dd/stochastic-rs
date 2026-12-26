//! Rate helpers: each wraps a [`Handle`] to a [`Quote`] with the conventions that turn it into a
//! [`crate::curves::BootstrapInstrument`], so a quote change needs only a new [`build_curve`].
//!
//! Reference: Ametrano & Bianchetti (2013), SSRN 2219548, §4
//! Reference: Bianchetti (2010), arXiv:0905.2770, eqs. (5), (43)–(44)
//! Reference: Hagan & West (2008), Wilmott Mag., May, 70–81

use jiff::civil::Date;

use super::handle::Handle;
use super::quote::Quote;
use crate::QuantError;
use crate::calendar::BusinessDayConvention;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::SharedCalendar;
use crate::curves::BootstrapInstrument;
use crate::curves::BootstrapSpec;
use crate::curves::DiscountCurve;
use crate::curves::InterpolationMethod;
use crate::curves::bootstrap::bootstrap_numbered;
use crate::curves::bootstrap::futures_convexity;
use crate::traits::RealExt;

mod ois;
mod swap_schedule;

pub use ois::OisRateHelper;

/// Quote-driven curve input: the current quote and its conventions as a [`BootstrapInstrument`]
/// whose times sit on the curve's `axis`; `None` for a missing or invalid quote, which is skipped.
pub trait RateHelper<T: RealExt>: Send + Sync {
  /// The pillar's time on `axis` from the valuation date.
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T;
  /// The wrapped quote as a curve [`BootstrapInstrument`] on `axis`.
  fn to_instrument(
    &self,
    valuation_date: Date,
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
  (start, end): (Date, Date),
  valuation_date: Date,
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
#[non_exhaustive]
pub struct DepositRateHelper<T: RealExt> {
  /// Quote handle producing the deposit rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  pub(crate) start_date: Date,
  pub(crate) maturity_date: Date,
  /// Day count convention used for the deposit accrual.
  pub day_count: DayCountConvention,
}

impl<T: RealExt> DepositRateHelper<T> {
  /// Construct the helper from an observable rate quote and the deposit dates; panics unless
  /// `start_date < maturity_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    start_date: Date,
    maturity_date: Date,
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

  checked_inputs! {
    |p| Self::new(p.rate_quote, p.start_date, p.maturity_date, p.day_count);
    /// Spot / value date of the deposit.
    start_date: Date => with_start_date,
    /// End of the deposit, where its bootstrapped pillar sits.
    maturity_date: Date => with_maturity_date,
  }
}

impl<T: RealExt> RateHelper<T> for DepositRateHelper<T> {
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.maturity_date)
  }

  fn to_instrument(
    &self,
    valuation_date: Date,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let dates = (self.start_date, self.maturity_date);
    Some(period(rate, dates, valuation_date, axis, self.day_count))
  }
}

/// Forward-rate-agreement helper for curve bootstrapping.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FraRateHelper<T: RealExt> {
  /// Quote handle producing the FRA rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  pub(crate) start_date: Date,
  pub(crate) end_date: Date,
  /// Day count convention of the FRA's accrual.
  pub day_count: DayCountConvention,
}

impl<T: RealExt> FraRateHelper<T> {
  /// Construct the helper from an observable FRA rate quote and dates; panics unless
  /// `start_date < end_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    start_date: Date,
    end_date: Date,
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

  checked_inputs! {
    |p| Self::new(p.rate_quote, p.start_date, p.end_date, p.day_count);
    /// FRA reference-period start.
    start_date: Date => with_start_date,
    /// FRA reference-period end.
    end_date: Date => with_end_date,
  }
}

impl<T: RealExt> RateHelper<T> for FraRateHelper<T> {
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.end_date)
  }

  fn to_instrument(
    &self,
    valuation_date: Date,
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
#[non_exhaustive]
pub struct SwapRateHelper<T: RealExt> {
  /// Quote handle producing the par swap rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  pub(crate) settlement_date: Date,
  pub(crate) maturity_date: Date,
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
  cache: swap_schedule::SwapCache<T>,
}

impl<T: RealExt> SwapRateHelper<T> {
  /// A helper paying on the unadjusted schedule, [`Self::with_calendar`] adjusting its dates;
  /// panics unless `settlement_date < maturity_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    settlement_date: Date,
    maturity_date: Date,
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
      cache: Default::default(),
    }
  }

  checked_inputs! {
    |p| Self {
      calendar: p.calendar,
      convention: p.convention,
      ..Self::new(p.rate_quote, p.settlement_date, p.maturity_date, p.fixed_frequency, p.day_count)
    };
    /// Settlement date, where both legs start, adjusted with the payments under a calendar.
    settlement_date: Date => with_settlement_date,
    /// Maturity date of the swap.
    maturity_date: Date => with_maturity_date,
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
  pub fn built_schedule(&self) -> Vec<Date> {
    self.schedule(None).dates().to_vec()
  }

  /// Year fraction on `day_count` of each fixed-leg payment from the adjusted settlement date,
  /// where both legs start.
  pub fn payment_times(&self) -> Vec<T> {
    self
      .schedule(None)
      .dates()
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
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T {
    let last = self.schedule(None).dates().last().copied();
    last.map_or_else(T::nan, |date| axis.year_fraction(valuation_date, date))
  }

  fn to_instrument(
    &self,
    valuation_date: Date,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let schedule = self.schedule(Some((valuation_date, axis)));
    Some(schedule.leg.clone()?.into_instrument(rate))
  }
}

#[derive(Clone, Debug)]
struct FixedLeg<T> {
  start: T,
  fixed_times: Vec<T>,
  fixed_accruals: Vec<T>,
}

impl<T: RealExt> FixedLeg<T> {
  fn into_instrument(self, rate: T) -> BootstrapInstrument<T> {
    BootstrapInstrument::SwapWithSchedule {
      rate,
      start: self.start,
      fixed_times: self.fixed_times,
      fixed_accruals: self.fixed_accruals,
      float_times: Vec::new(),
    }
  }
}

/// Payment times on `axis` and accruals on `day_count`; `None` once the last payment is past.
fn fixed_leg<T: RealExt>(
  (start, payments): (Date, &[Date]),
  valuation_date: Date,
  axis: DayCountConvention,
  day_count: DayCountConvention,
) -> Option<FixedLeg<T>> {
  if payments.last().is_none_or(|&last| last <= valuation_date) {
    return None;
  }
  #[cfg(test)]
  swap_tests::LEG_BUILDS.set(swap_tests::LEG_BUILDS.get() + 1);
  let mut previous = start;
  let (fixed_times, fixed_accruals) = payments
    .iter()
    .map(|&date| {
      let accrual = day_count.year_fraction::<T>(previous, date);
      previous = date;
      (axis.year_fraction::<T>(valuation_date, date), accrual)
    })
    .unzip();
  Some(FixedLeg {
    start: axis.year_fraction(valuation_date, start),
    fixed_times,
    fixed_accruals,
  })
}

/// Interest-rate futures helper with convexity adjustment.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FuturesRateHelper<T: RealExt> {
  /// Quote handle producing the futures price (100 - rate, in percent points).
  pub price_quote: Handle<dyn Quote<T>>,
  pub(crate) start_date: Date,
  pub(crate) end_date: Date,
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
    start_date: Date,
    end_date: Date,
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

  checked_inputs! {
    |p| Self::new(p.price_quote, p.start_date, p.end_date, p.day_count, p.sigma);
    /// First fixing date of the underlying period.
    start_date: Date => with_start_date,
    /// End date of the underlying period.
    end_date: Date => with_end_date,
  }
}

impl<T: RealExt> RateHelper<T> for FuturesRateHelper<T> {
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T {
    axis.year_fraction(valuation_date, self.end_date)
  }

  /// The price restated so that the convexity-adjusted rate accrues over the axis' span what it
  /// accrues on `day_count`.
  fn to_instrument(
    &self,
    valuation_date: Date,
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
  valuation_date: Date,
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
mod swap_tests;

#[cfg(test)]
mod tests;
