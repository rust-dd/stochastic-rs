//! OIS helper. From the settlement `t_0` the compounded floating leg telescopes on one curve to
//! `D(t_0) − D(t_n)`, so the par condition `D(t_0) = S Σ δ_i D(t_i) + D(t_n)` needs the fixed leg.
//!
//! Reference: Ametrano & Bianchetti (2013), SSRN 2219548, §3

use jiff::ToSpan;
use jiff::civil::Date;

use super::RateHelper;
use super::fixed_leg;
use super::read_quote;
use crate::calendar::BusinessDayConvention;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::ScheduleBuilder;
use crate::curves::BootstrapInstrument;
use crate::market::handle::Handle;
use crate::market::indices::NamedOvernightIndex;
use crate::market::quote::Quote;
use crate::traits::RealExt;

/// Par-OIS quote helper producing the fixed-leg schedule the bootstrap
/// consumes.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OisRateHelper<T: RealExt> {
  /// Quote handle producing the par OIS rate.
  pub rate_quote: Handle<dyn Quote<T>>,
  pub(crate) settlement_date: Date,
  pub(crate) maturity_date: Date,
  /// Overnight index: supplies the accrual day count and the payment
  /// calendar.
  pub index: NamedOvernightIndex<T>,
  /// Fixed-leg frequency beyond one year (market standard: annual).
  pub fixed_frequency: Frequency,
  /// Business day convention of the payment dates.
  pub convention: BusinessDayConvention,
}

impl<T: RealExt> OisRateHelper<T> {
  /// One payment up to a year, annual beyond, modified following on the index calendar; panics
  /// unless `settlement_date < maturity_date`.
  pub fn new(
    rate_quote: Handle<dyn Quote<T>>,
    settlement_date: Date,
    maturity_date: Date,
    index: NamedOvernightIndex<T>,
  ) -> Self {
    assert!(
      settlement_date < maturity_date,
      "settlement_date must satisfy `settlement_date < maturity_date`, got settlement_date = {settlement_date}, maturity_date = {maturity_date}"
    );
    Self {
      rate_quote,
      settlement_date,
      maturity_date,
      index,
      fixed_frequency: Frequency::Annual,
      convention: BusinessDayConvention::ModifiedFollowing,
    }
  }

  checked_inputs! {
    |p| Self {
      fixed_frequency: p.fixed_frequency,
      convention: p.convention,
      ..Self::new(p.rate_quote, p.settlement_date, p.maturity_date, p.index)
    };
    /// Settlement (effective) date of the swap.
    settlement_date: Date => with_settlement_date,
    /// Maturity date of the swap.
    maturity_date: Date => with_maturity_date,
  }

  /// Overrides the fixed-leg frequency used beyond one year.
  pub fn with_fixed_frequency(mut self, frequency: Frequency) -> Self {
    self.fixed_frequency = frequency;
    self
  }

  /// Overrides the convention of every schedule date, the settlement's too; a backward one such as
  /// `Preceding` can move a settlement on the valuation date before it, an `InvalidQuote`.
  pub fn with_convention(mut self, convention: BusinessDayConvention) -> Self {
    self.convention = convention;
    self
  }

  /// Whether the fixed leg pays once, at maturity: a tenor of twelve months or less is
  /// zero-coupon.
  pub fn is_single_payment(&self) -> bool {
    self.maturity_date <= self.settlement_date.saturating_add(12.months())
  }

  /// Adjusted fixed-leg payment dates without settlement: the maturity alone for a zero-coupon
  /// tenor, otherwise the backward-generated schedule on the index calendar.
  pub fn payment_dates(&self) -> Vec<Date> {
    self.leg().1
  }

  /// The adjusted settlement date, where both legs start, and [`Self::payment_dates`].
  fn leg(&self) -> (Date, Vec<Date>) {
    let schedule = ScheduleBuilder::new(self.settlement_date, self.maturity_date)
      .frequency(self.fixed_frequency)
      .calendar(self.index.calendar.clone())
      .convention(self.convention)
      .build();
    let mut dates = schedule.adjusted_dates;
    let start = dates.remove(0);
    if self.is_single_payment() {
      dates = dates.last().copied().into_iter().collect();
    }
    (start, dates)
  }
}

impl<T: RealExt> RateHelper<T> for OisRateHelper<T> {
  fn maturity(&self, valuation_date: Date, axis: DayCountConvention) -> T {
    let last = self.payment_dates().last().copied();
    last.map_or_else(T::nan, |date| axis.year_fraction(valuation_date, date))
  }

  /// The fixed leg accrues on the index's day count, its times on `axis`.
  fn to_instrument(
    &self,
    valuation_date: Date,
    axis: DayCountConvention,
  ) -> Option<BootstrapInstrument<T>> {
    let rate = read_quote(&self.rate_quote)?;
    let (start, payments) = self.leg();
    let day_count = self.index.index.day_count;
    Some(fixed_leg((start, &payments), valuation_date, axis, day_count)?.into_instrument(rate))
  }
}

#[cfg(test)]
mod tests {
  use std::sync::Arc;

  use jiff::civil::Date;
  use jiff::civil::date;

  use super::*;
  use crate::curves::BootstrapSpec;
  use crate::curves::InterpolationMethod;
  use crate::curves::bootstrap;
  use crate::market::indices::overnight;
  use crate::market::quote::SimpleQuote;

  fn handle(rate: f64) -> Handle<dyn Quote<f64>> {
    Handle::new(Arc::new(SimpleQuote::<f64>::new(rate)) as Arc<dyn Quote<f64>>)
  }

  #[test]
  fn a_short_tenor_in_the_last_civil_year_pays_once() {
    let helper = OisRateHelper::new(
      handle(0.04),
      date(9999, 1, 5),
      Date::MAX,
      overnight::sofr::<f64>(),
    );
    assert!(helper.is_single_payment());
  }

  #[test]
  fn short_tenors_pay_once_and_long_tenors_pay_annually() {
    let settle = date(2026, 1, 5);
    let short = OisRateHelper::new(
      handle(0.04),
      settle,
      date(2026, 7, 6),
      overnight::sofr::<f64>(),
    );
    assert!(short.is_single_payment());
    assert_eq!(short.payment_dates().len(), 1);
    let one_year = OisRateHelper::new(
      handle(0.04),
      settle,
      date(2027, 1, 5),
      overnight::sofr::<f64>(),
    );
    assert!(one_year.is_single_payment());
    let long = OisRateHelper::new(
      handle(0.04),
      settle,
      date(2029, 1, 5),
      overnight::sofr::<f64>(),
    );
    assert!(!long.is_single_payment());
    let dates = long.payment_dates();
    assert_eq!(dates.len(), 3, "three annual payments: {dates:?}");
    assert!(dates.windows(2).all(|w| w[0] < w[1]));
    let Some(BootstrapInstrument::SwapWithSchedule {
      fixed_times,
      fixed_accruals,
      rate,
      ..
    }) = long.to_instrument(settle, DayCountConvention::Actual365Fixed)
    else {
      panic!("expected a scheduled swap")
    };
    assert_eq!(rate, 0.04);
    // Times on the ACT/365F axis, accruals on SOFR's ACT/360; 2028 is a leap year.
    assert_eq!(fixed_times, [1.0, 2.0, 1096.0 / 365.0]);
    assert_eq!(
      fixed_accruals,
      [365.0 / 360.0, 365.0 / 360.0, 366.0 / 360.0]
    );
  }

  /// The par OIS rates of a flat 3 % continuously compounded curve bootstrap back to its
  /// discount factors at every pillar.
  #[test]
  fn bootstrap_from_ois_helpers_recovers_the_generating_curve() {
    let settle = date(2026, 1, 5);
    let df = |t: f64| (-0.03 * t).exp();
    let mut instruments = Vec::new();
    for years in [1, 2, 3, 4, 5] {
      let maturity = date(2026 + years, 1, 5);
      let probe = OisRateHelper::new(handle(0.0), settle, maturity, overnight::sofr::<f64>());
      let dc = probe.index.index.day_count;
      let times: Vec<f64> = probe
        .payment_dates()
        .into_iter()
        .map(|d| dc.year_fraction(settle, d))
        .collect();
      let mut annuity = 0.0;
      let mut prev = 0.0;
      for t in &times {
        annuity += (t - prev) * df(*t);
        prev = *t;
      }
      let par = (1.0 - df(*times.last().unwrap())) / annuity;
      let helper = OisRateHelper::new(handle(par), settle, maturity, overnight::sofr::<f64>());
      instruments.push(helper.to_instrument(settle, dc).expect("quote present"));
    }
    let curve = bootstrap(BootstrapSpec::new(
      &instruments,
      InterpolationMethod::LogLinearOnDiscountFactors,
    ))
    .unwrap();
    for inst in &instruments {
      let t = inst.maturity();
      assert!(
        (curve.discount_factor(t) - df(t)).abs() < 1e-10,
        "pillar {t}: {} vs {}",
        curve.discount_factor(t),
        df(t)
      );
    }
  }

  /// The par OIS rates of a flat 3 % curve, both legs from a T+2 settlement, bootstrap back to it.
  #[test]
  fn an_ois_helper_settling_after_the_valuation_date_recovers_its_generating_curve() {
    let (valuation, settle) = (date(2026, 1, 2), date(2026, 1, 6));
    let axis = DayCountConvention::Actual365Fixed;
    let df = |day: Date| (-0.03 * axis.year_fraction::<f64>(valuation, day)).exp();
    let mut instruments = Vec::new();
    for years in [1, 2, 3, 5] {
      let maturity = date(2026 + years, 1, 6);
      let probe = OisRateHelper::new(handle(0.0), settle, maturity, overnight::sofr::<f64>());
      let day_count = probe.index.index.day_count;
      let (mut annuity, mut previous) = (0.0, settle);
      for payment in probe.payment_dates() {
        annuity += day_count.year_fraction::<f64>(previous, payment) * df(payment);
        previous = payment;
      }
      let par = (df(settle) - df(previous)) / annuity;
      let helper = OisRateHelper::new(handle(par), settle, maturity, overnight::sofr::<f64>());
      instruments.push(
        helper
          .to_instrument(valuation, axis)
          .expect("quote present"),
      );
    }
    let method = InterpolationMethod::LogLinearOnDiscountFactors;
    let curve = bootstrap(BootstrapSpec::new(&instruments, method)).unwrap();
    for p in curve.points() {
      let want = (-0.03 * p.time).exp();
      assert!(
        (p.discount_factor - want).abs() < 1e-14,
        "pillar {}: {} against {want}",
        p.time,
        p.discount_factor
      );
    }
  }

  #[test]
  #[should_panic(
    expected = "settlement_date must satisfy `settlement_date < maturity_date`, got settlement_date = 2028-01-05, maturity_date = 2026-01-05"
  )]
  fn an_ois_helper_settling_after_its_maturity_is_a_precondition() {
    let sofr = overnight::sofr::<f64>();
    let _ = OisRateHelper::new(handle(0.04), date(2028, 1, 5), date(2026, 1, 5), sofr);
  }

  #[test]
  fn missing_quote_yields_no_instrument() {
    let settle = date(2026, 1, 5);
    let helper = OisRateHelper::new(
      handle(f64::NAN),
      settle,
      date(2028, 1, 5),
      overnight::estr::<f64>(),
    );
    assert!(
      helper
        .to_instrument(settle, DayCountConvention::Actual365Fixed)
        .is_none()
    );
  }
}
