//! Updates for the coupon and principal amounts of a constructed leg.

use super::Cashflow;
use super::DayCountConvention;
use super::FloatingIndex;
use super::Leg;
use super::RealExt;

impl<T: RealExt> Leg<T> {
  pub(crate) fn set_fixed_rate(&mut self, rate: T) {
    for cashflow in &mut self.cashflows {
      if let Cashflow::Fixed(coupon) = cashflow {
        coupon.fixed_rate = rate;
      }
    }
  }

  pub(crate) fn set_spread(&mut self, spread: T) {
    for cashflow in &mut self.cashflows {
      if let Cashflow::Floating(coupon) = cashflow {
        coupon.spread = spread;
      }
    }
  }

  pub(crate) fn set_index(&mut self, index: &FloatingIndex<T>) {
    for cashflow in &mut self.cashflows {
      if let Cashflow::Floating(coupon) = cashflow {
        coupon.index = index.clone();
        coupon.observed_rate = None;
      }
    }
  }

  pub(crate) fn set_coupon_day_count(&mut self, day_count: DayCountConvention) {
    for cashflow in &mut self.cashflows {
      let period = match cashflow {
        Cashflow::Fixed(c) => &mut c.period,
        Cashflow::Floating(c) => &mut c.period,
        Cashflow::Cms(c) => &mut c.period,
        Cashflow::Simple(_) => continue,
      };
      *period = period.clone().with_day_count(day_count);
    }
  }

  /// A bullet leg has one notional for every coupon and repays it in full at maturity.
  pub(crate) fn set_bullet_notional(&mut self, notional: T) {
    for cashflow in &mut self.cashflows {
      match cashflow {
        Cashflow::Fixed(c) => c.notional = notional,
        Cashflow::Floating(c) => c.notional = notional,
        Cashflow::Cms(c) => c.notional = notional,
        Cashflow::Simple(c) => c.amount = notional,
      }
    }
  }
}
