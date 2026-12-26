use jiff::civil::Date;

use crate::calendar::DayCountConvention;
use crate::cashflows::Cashflow;
use crate::cashflows::CurveProvider;
use crate::cashflows::Leg;
use crate::traits::RealExt;

pub(super) fn check_floating_leg<T: RealExt>(leg: &Leg<T>, allow_redemption: bool) {
  let coupons = match leg.cashflows() {
    [coupons @ .., Cashflow::Simple(_)] if allow_redemption => coupons,
    coupons => coupons,
  };
  assert!(
    !coupons.is_empty() && coupons.iter().all(|c| matches!(c, Cashflow::Floating(_))),
    "a floating leg must contain one or more floating coupons"
  );
}

pub(crate) fn fixed_leg_bpv_annuity<T: RealExt>(
  leg: &Leg<T>,
  valuation_date: Date,
  discount_day_count: DayCountConvention,
  curves: &(impl CurveProvider<T> + ?Sized),
) -> T {
  leg
    .cashflows()
    .iter()
    .map(|cashflow| match cashflow {
      Cashflow::Fixed(coupon) if coupon.period.payment_date() >= valuation_date => {
        let tau = discount_day_count.year_fraction(valuation_date, coupon.period.payment_date());
        let df = curves.discount_curve().discount_factor(tau);
        df * coupon.notional * coupon.period.accrual_factor()
      }
      _ => T::zero(),
    })
    .fold(T::zero(), |acc, value| acc + value)
}

pub(crate) fn floating_leg_spread_annuity<T: RealExt>(
  leg: &Leg<T>,
  valuation_date: Date,
  discount_day_count: DayCountConvention,
  curves: &(impl CurveProvider<T> + ?Sized),
) -> T {
  leg
    .cashflows()
    .iter()
    .map(|cashflow| match cashflow {
      Cashflow::Floating(coupon) if coupon.period.payment_date() >= valuation_date => {
        let tau = discount_day_count.year_fraction(valuation_date, coupon.period.payment_date());
        let df = curves.discount_curve().discount_factor(tau);
        df * coupon.notional * coupon.period.accrual_factor()
      }
      _ => T::zero(),
    })
    .fold(T::zero(), |acc, value| acc + value)
}
