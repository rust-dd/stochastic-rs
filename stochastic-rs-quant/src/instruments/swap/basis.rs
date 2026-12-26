//! Same-currency basis swaps, one floating leg against another.

use jiff::civil::Date;

use super::shared::check_floating_leg;
use super::shared::floating_leg_spread_annuity;
use super::types::BasisSwapValuation;
use crate::calendar::DayCountConvention;
use crate::calendar::Schedule;
use crate::cashflows::CashflowPricer;
use crate::cashflows::CurveProvider;
use crate::cashflows::FloatingIndex;
use crate::cashflows::Leg;
use crate::cashflows::NotionalSchedule;
use crate::traits::RealExt;

/// Same-currency floating-versus-floating basis swap.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BasisSwap<T: RealExt> {
  /// Pay-leg spread.
  pay_spread: T,
  /// Receive-leg spread.
  receive_spread: T,
  /// Floating leg the holder pays.
  pay_leg: Leg<T>,
  /// Floating leg the holder receives.
  receive_leg: Leg<T>,
}

impl<T: RealExt> BasisSwap<T> {
  /// Pay-leg spread.
  pub fn pay_spread(&self) -> T {
    self.pay_spread
  }

  /// Receive-leg spread.
  pub fn receive_spread(&self) -> T {
    self.receive_spread
  }

  /// Floating leg the holder pays.
  pub fn pay_leg(&self) -> &Leg<T> {
    &self.pay_leg
  }

  /// Floating leg the holder receives.
  pub fn receive_leg(&self) -> &Leg<T> {
    &self.receive_leg
  }

  /// Apply the new spread to the pay leg, retaining observed fixings.
  #[must_use]
  pub fn with_pay_spread(mut self, pay_spread: T) -> Self {
    self.pay_leg.set_spread(pay_spread);
    self.pay_spread = pay_spread;
    self
  }

  /// Replace the pay leg and apply its current spread to the new coupons.
  /// Panics unless the leg consists of one or more floating coupons.
  #[must_use]
  pub fn with_pay_leg(mut self, mut pay_leg: Leg<T>) -> Self {
    check_floating_leg(&pay_leg, false);
    pay_leg.set_spread(self.pay_spread);
    self.pay_leg = pay_leg;
    self
  }

  /// Apply the new spread to the receive leg, retaining observed fixings.
  #[must_use]
  pub fn with_receive_spread(mut self, receive_spread: T) -> Self {
    self.receive_leg.set_spread(receive_spread);
    self.receive_spread = receive_spread;
    self
  }

  /// Replace the receive leg and apply its current spread to the new coupons.
  /// Panics unless the leg consists of one or more floating coupons.
  #[must_use]
  pub fn with_receive_leg(mut self, mut receive_leg: Leg<T>) -> Self {
    check_floating_leg(&receive_leg, false);
    receive_leg.set_spread(self.receive_spread);
    self.receive_leg = receive_leg;
    self
  }

  /// Build a basis swap from two floating legs.
  // One argument per term of the swap.
  /// Panics unless each floating leg has at least one accrual period.
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    pay_schedule: &Schedule,
    receive_schedule: &Schedule,
    pay_notional: T,
    pay_index: FloatingIndex<T>,
    pay_spread: T,
    pay_day_count: DayCountConvention,
    receive_notional: T,
    receive_index: FloatingIndex<T>,
    receive_spread: T,
    receive_day_count: DayCountConvention,
  ) -> Self {
    assert!(
      pay_schedule.adjusted_dates.len() >= 2,
      "pay_schedule must satisfy `pay_schedule.adjusted_dates.len() >= 2`, got \
       pay_schedule.adjusted_dates.len() = {}",
      pay_schedule.adjusted_dates.len()
    );
    assert!(
      receive_schedule.adjusted_dates.len() >= 2,
      "receive_schedule must satisfy `receive_schedule.adjusted_dates.len() >= 2`, got \
       receive_schedule.adjusted_dates.len() = {}",
      receive_schedule.adjusted_dates.len()
    );

    let pay_leg = Leg::floating_rate(
      pay_schedule,
      NotionalSchedule::bullet(pay_schedule.adjusted_dates.len() - 1, pay_notional),
      pay_index,
      pay_spread,
      pay_day_count,
    );
    let receive_leg = Leg::floating_rate(
      receive_schedule,
      NotionalSchedule::bullet(receive_schedule.adjusted_dates.len() - 1, receive_notional),
      receive_index,
      receive_spread,
      receive_day_count,
    );

    Self {
      pay_spread,
      receive_spread,
      pay_leg,
      receive_leg,
    }
  }

  /// Basis-swap valuation summary; NaN while a coupon that fixed before the valuation date has no
  /// observed rate ([`Leg::with_fixings`]).
  pub fn valuation(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> BasisSwapValuation<T> {
    let pricer = CashflowPricer::new(valuation_date, discount_day_count);
    let pay_leg_npv = pricer.leg_npv(&self.pay_leg, curves);
    let receive_leg_npv = pricer.leg_npv(&self.receive_leg, curves);
    let net_npv = receive_leg_npv - pay_leg_npv;
    let pay_leg_annuity =
      floating_leg_spread_annuity(&self.pay_leg, valuation_date, discount_day_count, curves);
    let receive_leg_annuity = floating_leg_spread_annuity(
      &self.receive_leg,
      valuation_date,
      discount_day_count,
      curves,
    );
    let fair_spread_on_pay_leg = if pay_leg_annuity > T::zero() {
      self.pay_spread + net_npv / pay_leg_annuity
    } else {
      self.pay_spread
    };
    let fair_spread_on_receive_leg = if receive_leg_annuity > T::zero() {
      self.receive_spread - net_npv / receive_leg_annuity
    } else {
      self.receive_spread
    };

    BasisSwapValuation {
      pay_leg_npv,
      receive_leg_npv,
      net_npv,
      fair_spread_on_pay_leg,
      fair_spread_on_receive_leg,
      pay_leg_bpv: pay_leg_annuity * T::from_f64_fast(1e-4),
      receive_leg_bpv: receive_leg_annuity * T::from_f64_fast(1e-4),
    }
  }

  /// Net present value.
  pub fn npv(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, curves)
      .net_npv
  }
}
