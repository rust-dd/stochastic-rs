//! Present-value routines for cashflow legs.
//!
//! Reference: Hagan & West (2006), Applied Mathematical Finance 13(2), 89–129

use jiff::civil::Date;

use super::CurveProvider;
use super::coupon::Cashflow;
use super::leg::Leg;
use crate::calendar::DayCountConvention;
use crate::traits::RealExt;

/// Dirty / clean PV breakdown.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CashflowSummary<T: RealExt> {
  /// Present value including accrued interest.
  pub dirty_npv: T,
  /// Accrued interest at the valuation date.
  pub accrued_interest: T,
  /// Present value net of accrued interest.
  pub clean_npv: T,
}

/// Cashflow pricer using the existing curve stack.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CashflowPricer {
  /// Curve time zero; a cash flow paid before it is worth nothing.
  pub valuation_date: Date,
  /// Day count convention used to convert payment dates to curve times.
  pub discount_day_count: DayCountConvention,
}

impl CashflowPricer {
  /// Construct a cashflow pricer.
  pub fn new(valuation_date: Date, discount_day_count: DayCountConvention) -> Self {
    Self {
      valuation_date,
      discount_day_count,
    }
  }

  /// Present value of a single cashflow.
  pub fn cashflow_npv<T: RealExt>(
    &self,
    cashflow: &Cashflow<T>,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    let payment_date = cashflow.payment_date();
    if payment_date < self.valuation_date {
      return T::zero();
    }
    let tau = self
      .discount_day_count
      .year_fraction(self.valuation_date, payment_date);
    let df = curves.discount_curve().discount_factor(tau);
    df * cashflow.amount(curves, self.valuation_date, self.discount_day_count)
  }

  /// Sum the discounted NPV of every cashflow in a leg.
  pub fn leg_npv<T: RealExt>(&self, leg: &Leg<T>, curves: &(impl CurveProvider<T> + ?Sized)) -> T {
    leg
      .cashflows()
      .iter()
      .map(|cashflow| self.cashflow_npv(cashflow, curves))
      .fold(T::zero(), |acc, value| acc + value)
  }

  /// Accrued interest of the leg on the valuation date.
  pub fn leg_accrued_interest<T: RealExt>(
    &self,
    leg: &Leg<T>,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> T {
    leg
      .cashflows()
      .iter()
      .map(|cashflow| {
        let (date, axis) = (self.valuation_date, self.discount_day_count);
        cashflow.accrued_interest(curves, date, axis, date)
      })
      .fold(T::zero(), |acc, value| acc + value)
  }

  /// Dirty / clean PV summary for a leg.
  pub fn summarize_leg<T: RealExt>(
    &self,
    leg: &Leg<T>,
    curves: &(impl CurveProvider<T> + ?Sized),
  ) -> CashflowSummary<T> {
    let dirty_npv = self.leg_npv(leg, curves);
    let accrued_interest = self.leg_accrued_interest(leg, curves);
    CashflowSummary {
      dirty_npv,
      accrued_interest,
      clean_npv: dirty_npv - accrued_interest,
    }
  }
}
