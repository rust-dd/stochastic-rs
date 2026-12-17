//! Floating-rate notes: a floating coupon leg plus redemption.

use chrono::NaiveDate;

use super::types::BondPrice;
use crate::calendar::DayCountConvention;
use crate::cashflows::CashflowPricer;
use crate::cashflows::CurveProvider;
use crate::cashflows::FloatingIndex;
use crate::cashflows::Leg;
use crate::cashflows::NotionalSchedule;
use crate::market::FixingHistory;
use crate::traits::RealExt;

/// Floating-rate note backed by a floating coupon leg plus redemption.
#[derive(Debug, Clone)]
pub struct FloatingRateBond<T: RealExt> {
  /// Face amount redeemed at maturity.
  pub face_value: T,
  /// Index whose fixings set each coupon.
  pub index: FloatingIndex<T>,
  /// Quoted spread over the index.
  pub spread: T,
  /// Coupon accrual day-count convention.
  pub coupon_day_count: DayCountConvention,
  leg: Leg<T>,
}

impl<T: RealExt> FloatingRateBond<T> {
  /// Panics unless the floating leg has at least one accrual period.
  pub fn new(
    schedule: &crate::calendar::Schedule,
    face_value: T,
    index: FloatingIndex<T>,
    spread: T,
    coupon_day_count: DayCountConvention,
  ) -> Self {
    assert!(
      schedule.adjusted_dates.len() >= 2,
      "schedule must satisfy `schedule.adjusted_dates.len() >= 2`, got \
       schedule.adjusted_dates.len() = {}",
      schedule.adjusted_dates.len()
    );
    let maturity = *schedule.adjusted_dates.last().unwrap();
    let leg = Leg::floating_rate(
      schedule,
      NotionalSchedule::bullet(schedule.adjusted_dates.len() - 1, face_value),
      index.clone(),
      spread,
      coupon_day_count,
    )
    .with_redemption(maturity, face_value);

    Self {
      face_value,
      index,
      spread,
      coupon_day_count,
      leg,
    }
  }

  /// [`Leg::with_fixings`] on the coupons: a seasoned note is NaN until its running coupon has its
  /// fixing.
  pub fn with_fixings(mut self, fixings: &FixingHistory<T>) -> Self {
    self.leg = self.leg.with_fixings(fixings);
    self
  }

  /// Borrow the underlying cashflow leg.
  pub fn leg(&self) -> &Leg<T> {
    &self.leg
  }

  /// Present value from the curve stack.
  pub fn price_from_curve(
    &self,
    valuation_date: NaiveDate,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> BondPrice<T> {
    let summary =
      CashflowPricer::new(valuation_date, discount_day_count).summarize_leg(&self.leg, curves);
    BondPrice {
      dirty_price: summary.dirty_npv,
      accrued_interest: summary.accrued_interest,
      clean_price: summary.clean_npv,
    }
  }

  /// Accrued interest under the projected or observed fixing state.
  pub fn accrued_interest(
    &self,
    valuation_date: NaiveDate,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    CashflowPricer::new(valuation_date, self.coupon_day_count)
      .leg_accrued_interest(&self.leg, curves)
  }
}
