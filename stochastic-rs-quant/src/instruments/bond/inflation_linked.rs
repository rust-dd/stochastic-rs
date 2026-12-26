//! Deterministic inflation-linked bonds on projected index ratios.

use jiff::civil::Date;
use ndarray::Array1;

use super::types::BondPrice;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::Schedule;
use crate::cashflows::AccrualPeriod;
use crate::cashflows::Cashflow;
use crate::cashflows::CashflowPricer;
use crate::cashflows::CurveProvider;
use crate::cashflows::Leg;
use crate::cashflows::SimpleCashflow;
use crate::traits::RealExt;

/// Deterministic inflation-linked bond using projected index ratios.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct InflationLinkedBond<T: RealExt> {
  /// Real face amount redeemed at maturity before indexation.
  real_face_value: T,
  /// Coupon rate applied to the inflation-indexed principal.
  real_coupon_rate: T,
  /// Quoted coupons per year. The schedule supplies the accrual dates.
  coupon_frequency: Frequency,
  /// Coupon accrual day-count convention.
  coupon_day_count: DayCountConvention,
  /// Index ratio at the start of the first coupon period.
  base_index_ratio: T,
  index_ratios: Array1<T>,
  periods: Vec<AccrualPeriod<T>>,
  leg: Leg<T>,
}

impl<T: RealExt> InflationLinkedBond<T> {
  /// Real face amount redeemed at maturity before indexation.
  pub fn real_face_value(&self) -> T {
    self.real_face_value
  }

  /// Coupon rate applied to the inflation-indexed principal.
  pub fn real_coupon_rate(&self) -> T {
    self.real_coupon_rate
  }

  /// Quoted coupons per year. The schedule supplies the accrual dates.
  pub fn coupon_frequency(&self) -> Frequency {
    self.coupon_frequency
  }

  /// Coupon accrual day-count convention.
  pub fn coupon_day_count(&self) -> DayCountConvention {
    self.coupon_day_count
  }

  /// Index ratio at the start of the first coupon period.
  pub fn base_index_ratio(&self) -> T {
    self.base_index_ratio
  }

  /// Update indexed coupons and principal for a new real face value.
  #[must_use]
  pub fn with_real_face_value(mut self, real_face_value: T) -> Self {
    self.real_face_value = real_face_value;
    self.rebuild_leg();
    self
  }

  /// Apply the new real rate to every indexed coupon.
  #[must_use]
  pub fn with_real_coupon_rate(mut self, real_coupon_rate: T) -> Self {
    self.real_coupon_rate = real_coupon_rate;
    self.rebuild_leg();
    self
  }

  /// Set the quoted frequency, keeping the supplied schedule.
  #[must_use]
  pub fn with_coupon_frequency(mut self, coupon_frequency: Frequency) -> Self {
    self.coupon_frequency = coupon_frequency;
    self
  }

  /// Update accruals and indexed coupon amounts for the new convention.
  #[must_use]
  pub fn with_coupon_day_count(mut self, coupon_day_count: DayCountConvention) -> Self {
    self.coupon_day_count = coupon_day_count;
    for period in &mut self.periods {
      *period = period.clone().with_day_count(coupon_day_count);
    }
    self.rebuild_leg();
    self
  }

  /// Set the reference ratio for accrual in the first period.
  #[must_use]
  pub fn with_base_index_ratio(mut self, base_index_ratio: T) -> Self {
    self.base_index_ratio = base_index_ratio;
    self
  }

  /// Update payments for new index ratios. Panics unless there is one per coupon.
  #[must_use]
  pub fn with_index_ratios(mut self, index_ratios: Array1<T>) -> Self {
    self.index_ratios = index_ratios;
    self.rebuild_leg();
    self
  }

  /// Panics unless the schedule has at least one period and one projected index ratio per period.
  pub fn new(
    schedule: &Schedule,
    real_face_value: T,
    real_coupon_rate: T,
    coupon_frequency: Frequency,
    coupon_day_count: DayCountConvention,
    base_index_ratio: T,
    index_ratios: Array1<T>,
  ) -> Self {
    let periods = schedule.adjusted_dates.len().saturating_sub(1);
    assert!(
      periods > 0,
      "schedule must satisfy `periods > 0`, got periods = {periods}"
    );

    let accrual_periods: Vec<_> = schedule
      .adjusted_dates
      .windows(2)
      .map(|window| AccrualPeriod::new(window[0], window[1], window[1], coupon_day_count))
      .collect();
    let leg = Self::build_leg(
      &accrual_periods,
      real_face_value,
      real_coupon_rate,
      &index_ratios,
    );

    Self {
      real_face_value,
      real_coupon_rate,
      coupon_frequency,
      coupon_day_count,
      base_index_ratio,
      index_ratios,
      periods: accrual_periods,
      leg,
    }
  }

  fn build_leg(
    accrual_periods: &[AccrualPeriod<T>],
    real_face_value: T,
    real_coupon_rate: T,
    index_ratios: &Array1<T>,
  ) -> Leg<T> {
    let periods = accrual_periods.len();
    assert!(
      index_ratios.len() == periods,
      "index_ratios must satisfy `index_ratios.len() == periods`, got index_ratios.len() = \
       {}, periods = {periods}",
      index_ratios.len()
    );
    let mut cashflows = Vec::with_capacity(periods + 1);
    for (idx, period) in accrual_periods.iter().enumerate() {
      let ratio = index_ratios[idx];
      let coupon_amount = real_face_value * real_coupon_rate * period.accrual_factor() * ratio;
      cashflows.push(Cashflow::Simple(SimpleCashflow {
        payment_date: period.payment_date(),
        amount: coupon_amount,
      }));
    }
    let maturity = accrual_periods.last().unwrap().payment_date();
    cashflows.push(Cashflow::Simple(SimpleCashflow {
      payment_date: maturity,
      amount: real_face_value * index_ratios[index_ratios.len() - 1],
    }));

    Leg::from_cashflows(cashflows)
  }

  fn rebuild_leg(&mut self) {
    self.leg = Self::build_leg(
      &self.periods,
      self.real_face_value,
      self.real_coupon_rate,
      &self.index_ratios,
    );
  }

  /// Borrow the projected payment-date index ratios.
  pub fn index_ratios(&self) -> &Array1<T> {
    &self.index_ratios
  }

  /// Borrow the projected deterministic cashflow leg.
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
    let pricer = CashflowPricer::new(valuation_date, discount_day_count);
    let dirty_price = pricer.leg_npv(&self.leg, curves);
    let accrued_interest = self.accrued_interest(valuation_date);
    BondPrice {
      dirty_price,
      accrued_interest,
      clean_price: dirty_price - accrued_interest,
    }
  }

  /// Accrued real coupon interest indexed by the interpolated reference ratio.
  pub fn accrued_interest(&self, as_of: Date) -> T {
    for (idx, period) in self.periods.iter().enumerate() {
      if as_of > period.accrual_start() && as_of < period.accrual_end() {
        let full_factor = period.accrual_factor();
        if full_factor.abs() <= T::min_positive_val() {
          return T::zero();
        }
        let accrued_factor = period.accrued_factor(as_of);
        let elapsed_weight = accrued_factor / full_factor;
        let start_ratio = if idx == 0 {
          self.base_index_ratio
        } else {
          self.index_ratios[idx - 1]
        };
        let end_ratio = self.index_ratios[idx];
        let interpolated_ratio = start_ratio + (end_ratio - start_ratio) * elapsed_weight;
        return self.real_face_value * self.real_coupon_rate * accrued_factor * interpolated_ratio;
      }
    }
    T::zero()
  }
}
