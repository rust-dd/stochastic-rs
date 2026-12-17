//! Vanilla interest-rate swaps on a fixed and a floating leg.

use chrono::NaiveDate;

use super::shared::fixed_leg_bpv_annuity;
use super::types::SwapValuation;
use crate::calendar::DayCountConvention;
use crate::calendar::Schedule;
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
pub struct VanillaInterestRateSwap<T: RealExt> {
  /// Pay/receive direction.
  pub direction: SwaptionDirection,
  /// Contract notional.
  pub notional: T,
  /// Fixed coupon rate.
  pub fixed_rate: T,
  /// Leg paying `fixed_rate` on `notional`; `direction` says which side pays it.
  pub fixed_leg: Leg<T>,
  /// Leg paying the floating-index fixings, opposite the fixed leg.
  pub floating_leg: Leg<T>,
}

impl<T: RealExt> VanillaInterestRateSwap<T> {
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
    valuation_date: NaiveDate,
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
    valuation_date: NaiveDate,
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
    valuation_date: NaiveDate,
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
    valuation_date: NaiveDate,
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
    valuation_date: NaiveDate,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, curves)
      .dv01
  }
}
