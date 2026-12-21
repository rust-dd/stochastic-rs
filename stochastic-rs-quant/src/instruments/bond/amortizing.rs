//! Fixed-rate amortizing bonds on an explicit outstanding-notional schedule.

use jiff::civil::Date;

use super::shared::accrued_interest_for_deterministic_leg;
use super::shared::bond_analytics_from_dirty_price;
use super::shared::price_deterministic_leg_from_curve;
use super::shared::price_with_constant_spread_for_leg;
use super::shared::solve_constant_spread_for_leg;
use super::types::BondAnalytics;
use super::types::BondPrice;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::Schedule;
use crate::cashflows::AccrualPeriod;
use crate::cashflows::Cashflow;
use crate::cashflows::CurveProvider;
use crate::cashflows::FixedRateCoupon;
use crate::cashflows::Leg;
use crate::cashflows::NotionalSchedule;
use crate::cashflows::SimpleCashflow;
use crate::curves::Compounding;
use crate::traits::RealExt;

/// Fixed-rate amortizing bond with explicit outstanding-notional schedule.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AmortizingFixedRateBond<T: RealExt> {
  /// Annual coupon rate.
  coupon_rate: T,
  /// Coupon frequency used for the standard market yield convention.
  coupon_frequency: Frequency,
  /// Coupon accrual day-count convention.
  coupon_day_count: DayCountConvention,
  notionals: NotionalSchedule<T>,
  leg: Leg<T>,
}

impl<T: RealExt> AmortizingFixedRateBond<T> {
  /// Annual coupon rate.
  pub fn coupon_rate(&self) -> T {
    self.coupon_rate
  }

  /// Coupon frequency used for the standard market yield convention.
  pub fn coupon_frequency(&self) -> Frequency {
    self.coupon_frequency
  }

  /// Coupon accrual day-count convention.
  pub fn coupon_day_count(&self) -> DayCountConvention {
    self.coupon_day_count
  }

  /// Outstanding notional of the first period.
  pub fn initial_notional(&self) -> T {
    self.notionals.notionals()[0]
  }

  /// Replace the first balance. Panics if it falls below the next balance or zero.
  #[must_use]
  pub fn with_initial_notional(self, initial_notional: T) -> Self {
    let mut balances = self.notionals.notionals().clone();
    balances[0] = initial_notional;
    self.with_notionals(NotionalSchedule::from_array(balances))
  }

  /// Replace the balances and rebuild principal payments. Panics on a different length,
  /// increasing balances or a negative final balance.
  #[must_use]
  pub fn with_notionals(mut self, notionals: NotionalSchedule<T>) -> Self {
    notionals.validate(self.notionals.len());
    let periods = self.leg.cashflows().iter().filter_map(|flow| match flow {
      Cashflow::Fixed(c) => Some(c.period.clone()),
      _ => None,
    });
    self.leg = Self::build_leg(periods, &notionals, self.coupon_rate);
    self.notionals = notionals;
    self
  }

  /// Apply the new annual rate to every fixed coupon.
  #[must_use]
  pub fn with_coupon_rate(mut self, coupon_rate: T) -> Self {
    self.leg.set_fixed_rate(coupon_rate);
    self.coupon_rate = coupon_rate;
    self
  }

  /// Set the yield compounding frequency. The payment schedule stays fixed.
  #[must_use]
  pub fn with_coupon_frequency(mut self, coupon_frequency: Frequency) -> Self {
    self.coupon_frequency = coupon_frequency;
    self
  }

  /// Recompute the year fraction of every coupon on the existing dates.
  #[must_use]
  pub fn with_coupon_day_count(mut self, coupon_day_count: DayCountConvention) -> Self {
    self.leg.set_coupon_day_count(coupon_day_count);
    self.coupon_day_count = coupon_day_count;
    self
  }

  /// Panics unless there is at least one period with one outstanding notional per period,
  /// nonincreasing down to the zero balance at maturity.
  pub fn new(
    schedule: &Schedule,
    notionals: NotionalSchedule<T>,
    coupon_rate: T,
    coupon_frequency: Frequency,
    coupon_day_count: DayCountConvention,
  ) -> Self {
    let periods = schedule.adjusted_dates.len().saturating_sub(1);
    notionals.validate(periods);
    assert!(
      periods > 0,
      "schedule must satisfy `periods > 0`, got periods = {periods}"
    );

    let accruals = schedule
      .adjusted_dates
      .windows(2)
      .map(|w| AccrualPeriod::new(w[0], w[1], w[1], coupon_day_count));
    let leg = Self::build_leg(accruals, &notionals, coupon_rate);

    Self {
      coupon_rate,
      coupon_frequency,
      coupon_day_count,
      notionals,
      leg,
    }
  }

  fn build_leg(
    periods: impl Iterator<Item = AccrualPeriod<T>>,
    notionals: &NotionalSchedule<T>,
    coupon_rate: T,
  ) -> Leg<T> {
    let mut coupons = Vec::with_capacity(notionals.len());
    let mut principal = Vec::new();
    for (idx, period) in periods.enumerate() {
      let current = notionals.notionals()[idx];
      let next = if idx + 1 < notionals.len() {
        notionals.notionals()[idx + 1]
      } else {
        T::zero()
      };
      assert!(
        next <= current,
        "notionals[{idx}] must satisfy `next <= current`, got current = {current:?}, next = \
         {next:?}"
      );
      let principal_payment = current - next;
      if principal_payment.abs() > T::min_positive_val() {
        principal.push(Cashflow::Simple(SimpleCashflow {
          payment_date: period.payment_date(),
          amount: principal_payment,
        }));
      }
      coupons.push(Cashflow::Fixed(FixedRateCoupon {
        period,
        notional: current,
        fixed_rate: coupon_rate,
      }));
    }
    coupons.extend(principal);
    Leg::from_cashflows(coupons)
  }

  /// Borrow the outstanding-notional schedule.
  pub fn notionals(&self) -> &NotionalSchedule<T> {
    &self.notionals
  }

  /// Borrow the underlying deterministic cashflow leg.
  pub fn leg(&self) -> &Leg<T> {
    &self.leg
  }

  /// Standard YTM compounding convention for the coupon frequency.
  pub fn standard_yield_compounding(&self) -> Compounding {
    Compounding::Periodic(self.coupon_frequency.periods_per_year())
  }

  /// Present value from the curve stack.
  pub fn price_from_curve(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> BondPrice<T> {
    price_deterministic_leg_from_curve(&self.leg, valuation_date, discount_day_count, curves)
  }

  /// Coupon accrued from the last coupon date to `settlement_date`.
  pub fn accrued_interest(&self, settlement_date: Date) -> T {
    accrued_interest_for_deterministic_leg(&self.leg, settlement_date)
  }

  /// Analytics implied by the curve stack; the yield, durations and convexity are `NaN` when the
  /// curve price is not positive and finite or no yield in the search bracket reproduces it.
  pub fn analytics_from_curve(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
    yield_day_count: DayCountConvention,
    compounding: Compounding,
  ) -> BondAnalytics<T> {
    let price = self.price_from_curve(valuation_date, discount_day_count, curves);
    bond_analytics_from_dirty_price(
      &self.leg,
      valuation_date,
      price.dirty_price,
      price.accrued_interest,
      yield_day_count,
      compounding,
    )
  }

  /// Price using a constant continuously-compounded Z-spread over the discount curve.
  pub fn dirty_price_from_z_spread(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
    z_spread: T,
  ) -> T {
    price_with_constant_spread_for_leg(
      &self.leg,
      valuation_date,
      discount_day_count,
      curves,
      z_spread,
    )
  }

  /// Z-spread implied by a dirty market price; `NaN` when the price is not positive and finite or
  /// no spread in the expanded search bracket reproduces it.
  pub fn z_spread_from_dirty_price(
    &self,
    valuation_date: Date,
    market_dirty_price: T,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    solve_constant_spread_for_leg(
      &self.leg,
      valuation_date,
      market_dirty_price,
      discount_day_count,
      curves,
      T::zero(),
    )
  }
}
