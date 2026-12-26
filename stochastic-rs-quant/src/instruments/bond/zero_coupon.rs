//! Zero-coupon bonds priced directly off the discount curve.

use jiff::civil::Date;

use crate::calendar::DayCountConvention;
use crate::cashflows::CurveProvider;
use crate::curves::Compounding;
use crate::traits::RealExt;

/// Zero-coupon bond priced directly from the discount curve.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ZeroCouponBond<T: RealExt> {
  /// Face amount paid at maturity.
  pub face_value: T,
  /// Date `face_value` is paid and the discount factor is read.
  pub maturity_date: Date,
}

impl<T: RealExt> ZeroCouponBond<T> {
  /// Create a zero-coupon bond.
  pub fn new(face_value: T, maturity_date: Date) -> Self {
    Self {
      face_value,
      maturity_date,
    }
  }

  /// Present value from the curve stack.
  pub fn price_from_curve(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    if self.maturity_date < valuation_date {
      return T::zero();
    }
    let tau = discount_day_count.year_fraction(valuation_date, self.maturity_date);
    self.face_value * curves.discount_curve().discount_factor(tau)
  }

  /// Present value from a quoted yield.
  pub fn price_from_yield(
    &self,
    settlement_date: Date,
    yield_to_maturity: T,
    yield_day_count: DayCountConvention,
    compounding: Compounding,
  ) -> T {
    if self.maturity_date < settlement_date {
      return T::zero();
    }
    let tau = yield_day_count.year_fraction(settlement_date, self.maturity_date);
    self.face_value * compounding.discount_factor(yield_to_maturity, tau)
  }

  /// Yield to maturity implied by a price; `NaN` when the price is not positive and finite or
  /// the maturity is not after the settlement date.
  pub fn yield_to_maturity(
    &self,
    settlement_date: Date,
    price: T,
    yield_day_count: DayCountConvention,
    compounding: Compounding,
  ) -> T {
    if !(price.is_finite() && price > T::zero()) || self.maturity_date <= settlement_date {
      return T::nan();
    }
    let tau = yield_day_count.year_fraction(settlement_date, self.maturity_date);
    let discount_factor = price / self.face_value;
    compounding.zero_rate(discount_factor, tau)
  }
}
