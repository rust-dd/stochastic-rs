//! Vanilla interest-rate swaps on a fixed and a floating leg.

use jiff::civil::Date;

use super::shared::check_floating_leg;
use super::shared::fixed_leg_bpv_annuity;
use super::types::SwapValuation;
use crate::calendar::DayCountConvention;
use crate::calendar::Schedule;
use crate::cashflows::Cashflow;
use crate::cashflows::CashflowPricer;
use crate::cashflows::CurveProvider;
use crate::cashflows::FloatingIndex;
use crate::cashflows::Leg;
use crate::cashflows::NotionalSchedule;
use crate::cashflows::OvernightIndex;
use crate::instruments::SwaptionDirection;
use crate::traits::RealExt;

/// Vanilla interest-rate swap backed by fixed and floating legs.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VanillaInterestRateSwap<T: RealExt> {
  /// Pay/receive direction.
  direction: SwaptionDirection,
  /// Contract notional.
  notional: T,
  /// Fixed coupon rate.
  fixed_rate: T,
  /// Leg paying `fixed_rate` on `notional`; `direction` says which side pays it.
  fixed_leg: Leg<T>,
  /// Leg paying the floating-index fixings, opposite the fixed leg.
  floating_leg: Leg<T>,
}

impl<T: RealExt> VanillaInterestRateSwap<T> {
  /// Pay/receive direction.
  pub fn direction(&self) -> SwaptionDirection {
    self.direction
  }

  /// Contract notional.
  pub fn notional(&self) -> T {
    self.notional
  }

  /// Fixed coupon rate.
  pub fn fixed_rate(&self) -> T {
    self.fixed_rate
  }

  /// Leg paying `fixed_rate` on `notional`; `direction` says which side pays it.
  pub fn fixed_leg(&self) -> &Leg<T> {
    &self.fixed_leg
  }

  /// Leg paying the floating-index fixings, opposite the fixed leg.
  pub fn floating_leg(&self) -> &Leg<T> {
    &self.floating_leg
  }

  /// Select which side pays the fixed leg.
  #[must_use]
  pub fn with_direction(mut self, direction: SwaptionDirection) -> Self {
    self.direction = direction;
    self
  }

  /// Apply the new constant notional to both legs.
  #[must_use]
  pub fn with_notional(mut self, notional: T) -> Self {
    self.fixed_leg.set_bullet_notional(notional);
    self.floating_leg.set_bullet_notional(notional);
    self.notional = notional;
    self
  }

  /// Apply the fixed rate to all fixed coupons.
  #[must_use]
  pub fn with_fixed_rate(mut self, fixed_rate: T) -> Self {
    self.fixed_leg.set_fixed_rate(fixed_rate);
    self.fixed_rate = fixed_rate;
    self
  }

  /// Replace the fixed leg, applying this swap’s notional and fixed rate.
  /// Panics unless the leg consists of one or more fixed coupons.
  #[must_use]
  pub fn with_fixed_leg(mut self, mut fixed_leg: Leg<T>) -> Self {
    assert!(
      !fixed_leg.cashflows().is_empty()
        && fixed_leg
          .cashflows()
          .iter()
          .all(|c| matches!(c, Cashflow::Fixed(_))),
      "a fixed leg must contain one or more fixed coupons"
    );
    fixed_leg.set_bullet_notional(self.notional);
    fixed_leg.set_fixed_rate(self.fixed_rate);
    self.fixed_leg = fixed_leg;
    self
  }

  /// Replace the floating leg at the current notional, retaining any observed fixings.
  /// Panics unless the leg consists of one or more floating coupons.
  #[must_use]
  pub fn with_floating_leg(mut self, mut floating_leg: Leg<T>) -> Self {
    check_floating_leg(&floating_leg, false);
    floating_leg.set_bullet_notional(self.notional);
    self.floating_leg = floating_leg;
    self
  }

  /// Build a vanilla fixed-versus-floating swap.
  // One argument per term of the swap.
  /// Panics unless the fixed and floating legs each have at least one accrual period.
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    direction: SwaptionDirection,
    fixed_schedule: &Schedule,
    float_schedule: &Schedule,
    notional: T,
    fixed_rate: T,
    fixed_day_count: DayCountConvention,
    float_index: FloatingIndex<T>,
    float_spread: T,
    float_day_count: DayCountConvention,
  ) -> Self {
    assert!(
      fixed_schedule.adjusted_dates.len() >= 2,
      "fixed_schedule must satisfy `fixed_schedule.adjusted_dates.len() >= 2`, got \
       fixed_schedule.adjusted_dates.len() = {}",
      fixed_schedule.adjusted_dates.len()
    );
    assert!(
      float_schedule.adjusted_dates.len() >= 2,
      "float_schedule must satisfy `float_schedule.adjusted_dates.len() >= 2`, got \
       float_schedule.adjusted_dates.len() = {}",
      float_schedule.adjusted_dates.len()
    );

    let fixed_leg = Leg::fixed_rate(
      fixed_schedule,
      NotionalSchedule::bullet(fixed_schedule.adjusted_dates.len() - 1, notional),
      fixed_rate,
      fixed_day_count,
    );
    let floating_leg = Leg::floating_rate(
      float_schedule,
      NotionalSchedule::bullet(float_schedule.adjusted_dates.len() - 1, notional),
      float_index,
      float_spread,
      float_day_count,
    );

    Self {
      direction,
      notional,
      fixed_rate,
      fixed_leg,
      floating_leg,
    }
  }

  /// Build an overnight-indexed swap using the built-in overnight index type.
  // One argument per term of the swap.
  #[allow(clippy::too_many_arguments)]
  pub fn overnight_indexed(
    direction: SwaptionDirection,
    fixed_schedule: &Schedule,
    float_schedule: &Schedule,
    notional: T,
    fixed_rate: T,
    fixed_day_count: DayCountConvention,
    overnight_index: OvernightIndex<T>,
    overnight_spread: T,
    float_day_count: DayCountConvention,
  ) -> Self {
    Self::new(
      direction,
      fixed_schedule,
      float_schedule,
      notional,
      fixed_rate,
      fixed_day_count,
      FloatingIndex::Overnight(overnight_index),
      overnight_spread,
      float_day_count,
    )
  }

  /// Swap valuation summary; NaN while a floating coupon that fixed before the valuation date has
  /// no observed rate ([`Leg::with_fixings`]).
  pub fn valuation(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> SwapValuation<T> {
    let pricer = CashflowPricer::new(valuation_date, discount_day_count);
    let fixed_leg_npv = pricer.leg_npv(&self.fixed_leg, curves);
    let floating_leg_npv = pricer.leg_npv(&self.floating_leg, curves);
    let annuity =
      fixed_leg_bpv_annuity(&self.fixed_leg, valuation_date, discount_day_count, curves);
    let fair_rate = if annuity > T::zero() {
      floating_leg_npv / annuity
    } else {
      T::zero()
    };
    let bpv = annuity * T::from_f64_fast(1e-4);
    let dv01 = match self.direction {
      SwaptionDirection::Payer => -bpv,
      SwaptionDirection::Receiver => bpv,
    };
    let net_npv = match self.direction {
      SwaptionDirection::Payer => floating_leg_npv - fixed_leg_npv,
      SwaptionDirection::Receiver => fixed_leg_npv - floating_leg_npv,
    };

    SwapValuation {
      fixed_leg_npv,
      floating_leg_npv,
      net_npv,
      fair_rate,
      annuity,
      bpv,
      dv01,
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

  /// Fair fixed rate implied by the current curves.
  pub fn fair_rate(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, curves)
      .fair_rate
  }

  /// Absolute basis-point value of the fixed rate.
  pub fn bpv(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, curves)
      .bpv
  }

  /// Signed DV01 with respect to a 1 bp bump in the fixed rate.
  pub fn dv01(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, curves)
      .dv01
  }
}
