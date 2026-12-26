//! Floating-rate notes: a floating coupon leg plus redemption.

use jiff::civil::Date;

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
#[non_exhaustive]
pub struct FloatingRateBond<T: RealExt> {
  /// Face amount redeemed at maturity.
  face_value: T,
  /// Index whose fixings set each coupon.
  index: FloatingIndex<T>,
  /// Quoted spread over the index.
  spread: T,
  /// Coupon accrual day-count convention.
  coupon_day_count: DayCountConvention,
  leg: Leg<T>,
}

impl<T: RealExt> FloatingRateBond<T> {
  /// Face amount redeemed at maturity.
  pub fn face_value(&self) -> T {
    self.face_value
  }

  /// Index whose fixings set each coupon.
  pub fn index(&self) -> &FloatingIndex<T> {
    &self.index
  }

  /// Quoted spread over the index.
  pub fn spread(&self) -> T {
    self.spread
  }

  /// Coupon accrual day-count convention.
  pub fn coupon_day_count(&self) -> DayCountConvention {
    self.coupon_day_count
  }

  /// Change the coupon notional and the principal paid at maturity.
  #[must_use]
  pub fn with_face_value(mut self, face_value: T) -> Self {
    self.leg.set_bullet_notional(face_value);
    self.face_value = face_value;
    self
  }

  /// Keep fixings for the same index. Changing the index clears its predecessor’s fixings.
  #[must_use]
  pub fn with_index(mut self, index: FloatingIndex<T>) -> Self {
    if self.index != index {
      self.leg.set_index(&index);
      self.index = index;
    }
    self
  }

  /// Change the spread without disturbing observed fixings.
  #[must_use]
  pub fn with_spread(mut self, spread: T) -> Self {
    self.leg.set_spread(spread);
    self.spread = spread;
    self
  }

  /// Recompute the year fraction of every coupon on the existing dates.
  #[must_use]
  pub fn with_coupon_day_count(mut self, coupon_day_count: DayCountConvention) -> Self {
    self.leg.set_coupon_day_count(coupon_day_count);
    self.coupon_day_count = coupon_day_count;
    self
  }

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
    valuation_date: Date,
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
    valuation_date: Date,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    CashflowPricer::new(valuation_date, self.coupon_day_count)
      .leg_accrued_interest(&self.leg, curves)
  }
}
