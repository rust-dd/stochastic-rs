//! Cross-currency swaps, one floating leg per currency.

use jiff::civil::Date;

use super::shared::check_floating_leg;
use super::shared::floating_leg_spread_annuity;
use super::types::CrossCurrencyBasisSwapValuation;
use super::types::CrossCurrencySwapDirection;
use crate::calendar::DayCountConvention;
use crate::calendar::Schedule;
use crate::cashflows::CashflowPricer;
use crate::cashflows::CurveProvider;
use crate::cashflows::FloatingIndex;
use crate::cashflows::Leg;
use crate::cashflows::NotionalSchedule;
use crate::fx::Currency;
use crate::traits::RealExt;

/// One floating leg of a cross-currency swap, in its own currency.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CurrencyLeg<T: RealExt> {
  /// Currency the leg pays in.
  pub currency: Currency,
  /// Constant notional in `currency`.
  pub notional: T,
  /// Floating index the coupons fix on.
  pub index: FloatingIndex<T>,
  /// Spread over the index.
  pub spread: T,
  /// Accrual day count.
  pub day_count: DayCountConvention,
  /// Accrual and payment schedule.
  pub schedule: Schedule,
}

impl<T: RealExt> CurrencyLeg<T> {
  /// The schedule belongs to this currency and can differ from the other leg’s.
  pub const fn new(
    currency: Currency,
    notional: T,
    index: FloatingIndex<T>,
    spread: T,
    day_count: DayCountConvention,
    schedule: Schedule,
  ) -> Self {
    Self {
      currency,
      notional,
      index,
      spread,
      day_count,
      schedule,
    }
  }
}

/// Constant-notional cross-currency basis swap with domestic reporting currency.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CrossCurrencyBasisSwap<T: RealExt> {
  /// Receive/pay orientation in domestic currency terms.
  direction: CrossCurrencySwapDirection,
  /// Currency the swap's value is reported in.
  domestic_currency: Currency,
  /// Currency of the foreign leg, converted at `fx_spot_domestic_per_foreign`.
  foreign_currency: Currency,
  /// Spot FX rate expressed as domestic-currency units per one foreign-currency unit.
  fx_spot_domestic_per_foreign: T,
  /// Domestic-leg spread.
  domestic_spread: T,
  /// Foreign-leg spread.
  foreign_spread: T,
  /// Domestic floating leg.
  domestic_leg: Leg<T>,
  /// Foreign floating leg.
  foreign_leg: Leg<T>,
}

impl<T: RealExt> CrossCurrencyBasisSwap<T> {
  /// Receive/pay orientation in domestic currency terms.
  pub fn direction(&self) -> CrossCurrencySwapDirection {
    self.direction
  }

  /// Currency the swap's value is reported in.
  pub fn domestic_currency(&self) -> Currency {
    self.domestic_currency
  }

  /// Currency of the foreign leg, converted at `fx_spot_domestic_per_foreign`.
  pub fn foreign_currency(&self) -> Currency {
    self.foreign_currency
  }

  /// Spot FX rate expressed as domestic-currency units per one foreign-currency unit.
  pub fn fx_spot_domestic_per_foreign(&self) -> T {
    self.fx_spot_domestic_per_foreign
  }

  /// Domestic-leg spread.
  pub fn domestic_spread(&self) -> T {
    self.domestic_spread
  }

  /// Foreign-leg spread.
  pub fn foreign_spread(&self) -> T {
    self.foreign_spread
  }

  /// Domestic floating leg.
  pub fn domestic_leg(&self) -> &Leg<T> {
    &self.domestic_leg
  }

  /// Foreign floating leg.
  pub fn foreign_leg(&self) -> &Leg<T> {
    &self.foreign_leg
  }

  /// Set the direction of the two cash flow streams.
  #[must_use]
  pub fn with_direction(mut self, direction: CrossCurrencySwapDirection) -> Self {
    self.direction = direction;
    self
  }

  /// Set the currency label of the domestic leg.
  #[must_use]
  pub fn with_domestic_currency(mut self, domestic_currency: Currency) -> Self {
    self.domestic_currency = domestic_currency;
    self
  }

  /// Set the currency label of the foreign leg.
  #[must_use]
  pub fn with_foreign_currency(mut self, foreign_currency: Currency) -> Self {
    self.foreign_currency = foreign_currency;
    self
  }

  /// Set the spot rate used to convert the foreign leg.
  #[must_use]
  pub fn with_fx_spot_domestic_per_foreign(mut self, fx_spot_domestic_per_foreign: T) -> Self {
    self.fx_spot_domestic_per_foreign = fx_spot_domestic_per_foreign;
    self
  }

  /// Apply the new spread to the domestic leg, retaining observed fixings.
  #[must_use]
  pub fn with_domestic_spread(mut self, domestic_spread: T) -> Self {
    self.domestic_leg.set_spread(domestic_spread);
    self.domestic_spread = domestic_spread;
    self
  }

  /// Replace the domestic leg and apply its current spread to the new coupons.
  /// Requires at least one floating coupon and allows an optional final redemption.
  #[must_use]
  pub fn with_domestic_leg(mut self, mut domestic_leg: Leg<T>) -> Self {
    check_floating_leg(&domestic_leg, true);
    domestic_leg.set_spread(self.domestic_spread);
    self.domestic_leg = domestic_leg;
    self
  }

  /// Apply the new spread to the foreign leg, retaining observed fixings.
  #[must_use]
  pub fn with_foreign_spread(mut self, foreign_spread: T) -> Self {
    self.foreign_leg.set_spread(foreign_spread);
    self.foreign_spread = foreign_spread;
    self
  }

  /// Replace the foreign leg and apply its current spread to the new coupons.
  /// Requires at least one floating coupon and allows an optional final redemption.
  #[must_use]
  pub fn with_foreign_leg(mut self, mut foreign_leg: Leg<T>) -> Self {
    check_floating_leg(&foreign_leg, true);
    foreign_leg.set_spread(self.foreign_spread);
    self.foreign_leg = foreign_leg;
    self
  }

  /// A swap whose initial notional exchange is settled or neutral at spot; panics unless both
  /// schedules hold at least two dates.
  pub fn new(
    direction: CrossCurrencySwapDirection,
    fx_spot_domestic_per_foreign: T,
    domestic: CurrencyLeg<T>,
    foreign: CurrencyLeg<T>,
    exchange_final_notionals: bool,
  ) -> Self {
    let dates = domestic.schedule.adjusted_dates.len();
    assert!(
      dates >= 2,
      "domestic.schedule must satisfy `adjusted_dates.len() >= 2`, got adjusted_dates.len() = {dates}"
    );
    let dates = foreign.schedule.adjusted_dates.len();
    assert!(
      dates >= 2,
      "foreign.schedule must satisfy `adjusted_dates.len() >= 2`, got adjusted_dates.len() = {dates}"
    );
    Self {
      direction,
      domestic_currency: domestic.currency,
      foreign_currency: foreign.currency,
      fx_spot_domestic_per_foreign,
      domestic_spread: domestic.spread,
      foreign_spread: foreign.spread,
      domestic_leg: floating_leg(domestic, exchange_final_notionals),
      foreign_leg: floating_leg(foreign, exchange_final_notionals),
    }
  }

  /// Cross-currency valuation summary in domestic currency terms.
  pub fn valuation(
    &self,
    valuation_date: Date,
    domestic_discount_day_count: DayCountConvention,
    domestic_curves: &(impl CurveProvider<T> + ?Sized),
    foreign_discount_day_count: DayCountConvention,
    foreign_curves: &(impl CurveProvider<T> + ?Sized),
  ) -> CrossCurrencyBasisSwapValuation<T> {
    let domestic_pricer = CashflowPricer::new(valuation_date, domestic_discount_day_count);
    let foreign_pricer = CashflowPricer::new(valuation_date, foreign_discount_day_count);
    let domestic_leg_npv = domestic_pricer.leg_npv(&self.domestic_leg, domestic_curves);
    let foreign_leg_npv_foreign = foreign_pricer.leg_npv(&self.foreign_leg, foreign_curves);
    let foreign_leg_npv_domestic = self.fx_spot_domestic_per_foreign * foreign_leg_npv_foreign;
    let domestic_leg_annuity = floating_leg_spread_annuity(
      &self.domestic_leg,
      valuation_date,
      domestic_discount_day_count,
      domestic_curves,
    );
    let foreign_leg_annuity_foreign = floating_leg_spread_annuity(
      &self.foreign_leg,
      valuation_date,
      foreign_discount_day_count,
      foreign_curves,
    );
    let foreign_leg_annuity_domestic =
      self.fx_spot_domestic_per_foreign * foreign_leg_annuity_foreign;
    let net_npv = match self.direction {
      CrossCurrencySwapDirection::PayDomesticReceiveForeign => {
        foreign_leg_npv_domestic - domestic_leg_npv
      }
      CrossCurrencySwapDirection::ReceiveDomesticPayForeign => {
        domestic_leg_npv - foreign_leg_npv_domestic
      }
    };

    let fair_domestic_spread = if domestic_leg_annuity > T::zero() {
      match self.direction {
        CrossCurrencySwapDirection::PayDomesticReceiveForeign => {
          self.domestic_spread + net_npv / domestic_leg_annuity
        }
        CrossCurrencySwapDirection::ReceiveDomesticPayForeign => {
          self.domestic_spread - net_npv / domestic_leg_annuity
        }
      }
    } else {
      self.domestic_spread
    };
    let fair_foreign_spread = if foreign_leg_annuity_domestic > T::zero() {
      match self.direction {
        CrossCurrencySwapDirection::PayDomesticReceiveForeign => {
          self.foreign_spread - net_npv / foreign_leg_annuity_domestic
        }
        CrossCurrencySwapDirection::ReceiveDomesticPayForeign => {
          self.foreign_spread + net_npv / foreign_leg_annuity_domestic
        }
      }
    } else {
      self.foreign_spread
    };

    CrossCurrencyBasisSwapValuation {
      domestic_leg_npv,
      foreign_leg_npv_foreign,
      foreign_leg_npv_domestic,
      net_npv,
      domestic_leg_bpv: domestic_leg_annuity * T::from_f64_fast(1e-4),
      foreign_leg_bpv_domestic: foreign_leg_annuity_domestic * T::from_f64_fast(1e-4),
      fair_domestic_spread,
      fair_foreign_spread,
    }
  }

  /// Net present value in domestic currency.
  pub fn npv(
    &self,
    valuation_date: Date,
    domestic_discount_day_count: DayCountConvention,
    domestic_curves: &(impl CurveProvider<T> + ?Sized),
    foreign_discount_day_count: DayCountConvention,
    foreign_curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    self
      .valuation(
        valuation_date,
        domestic_discount_day_count,
        domestic_curves,
        foreign_discount_day_count,
        foreign_curves,
      )
      .net_npv
  }
}

fn floating_leg<T: RealExt>(leg: CurrencyLeg<T>, exchange_final_notional: bool) -> Leg<T> {
  let periods = leg.schedule.adjusted_dates.len() - 1;
  let floating = Leg::floating_rate(
    &leg.schedule,
    NotionalSchedule::bullet(periods, leg.notional),
    leg.index,
    leg.spread,
    leg.day_count,
  );
  match leg.schedule.adjusted_dates.last() {
    Some(&maturity) if exchange_final_notional => floating.with_redemption(maturity, leg.notional),
    _ => floating,
  }
}
