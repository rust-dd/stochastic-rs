//! CDS legs on a survival curve `Q`, a discount curve `D` and a recovery `R ∈ [0, 1)`; the premium
//! integral is the accrual on default, and both integrals run on a daily grid by trapezoid.
//!
//! $$
//! \mathrm{PV}\_{\text{prem}} = N\\,s\\!\left\[\sum\_i \alpha\_i\\,Q(t\_i)\\,D(t\_i)\\,
//! +\\,\int\_0^T D(u)(u-t\_{i(u)-1})\bigl(-dQ(u)\bigr)\right\],
//! $$
//!
//! $$
//! \mathrm{PV}_{\text{prot}}
//! = N(1-R)\int_0^T D(u)\\,\bigl(-dQ(u)\bigr).
//! $$
//!
//! Reference: O'Kane & Turnbull (2003), "Valuation of Credit Default Swaps", Lehman Brothers QCR
//! Reference: ISDA (2009), "The ISDA CDS Standard Model", <https://www.cdsmodel.com/>
//! Reference: Brigo & Mercurio (2006), "Interest Rate Models", 2nd ed., Ch. 22

use std::fmt::Display;

use jiff::ToSpan;
use jiff::civil::Date;

use super::survival_curve::SurvivalCurve;
use crate::calendar::DateGenerationRule;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::Schedule;
use crate::cashflows::CurveProvider;
use crate::traits::RealExt;

/// Pay / receive direction of a CDS contract.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CdsPosition {
  /// Protection buyer pays the running premium and receives $N(1-R)$ on
  /// default.  Net PV is $\mathrm{PV}\_{\text{prot}}-\mathrm{PV}\_{\text{prem}}$.
  #[default]
  Buyer,
  /// Protection seller — opposite sign of the buyer.
  Seller,
}

impl Display for CdsPosition {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Buyer => write!(f, "Protection buyer"),
      Self::Seller => write!(f, "Protection seller"),
    }
  }
}

/// Full CDS valuation breakdown.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CdsValuation<T: RealExt> {
  /// Discounted expected protection payment (present value of $N(1-R)$ on
  /// default).
  pub protection_leg_npv: T,
  /// Discounted expected fee payments at the running spread $s$.
  pub premium_leg_coupons_npv: T,
  /// Discounted expected fee accrual from the last coupon to the default time.
  pub premium_leg_accrual_npv: T,
  /// Total premium-leg PV (coupons + accrual on default).
  pub premium_leg_npv: T,
  /// Present value of a 1 bp running premium (aka risky PV01).
  pub risky_annuity: T,
  /// Fair running spread $s^\star=\mathrm{PV}\_{\text{prot}}/\mathrm{PV}\_{\text{risky-annuity}}$.
  pub fair_spread: T,
  /// Net signed PV consistent with the contract direction.
  pub net_npv: T,
  /// Direction used for the sign convention.
  pub direction: CdsPosition,
}

#[derive(Clone, Copy)]
pub(super) struct LegUnits<T> {
  periods: usize,
  coupons: T,
  accrual: T,
  protection: T,
}

impl<T: RealExt> Default for LegUnits<T> {
  fn default() -> Self {
    Self {
      periods: 0,
      coupons: T::zero(),
      accrual: T::zero(),
      protection: T::zero(),
    }
  }
}

/// Running-spread Credit Default Swap contract.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CreditDefaultSwap<T: RealExt> {
  /// Protection buyer / seller flag.
  pub direction: CdsPosition,
  /// Contract notional.
  pub notional: T,
  /// Running contractual spread (annualised, decimal form; e.g. 0.01 = 100 bps).
  pub spread: T,
  pub(crate) recovery_rate: T,
  pub(crate) premium_schedule: Schedule,
  /// Day count convention for the premium accrual.
  pub day_count: DayCountConvention,
  pub(crate) effective_date: Date,
  pub(crate) maturity_date: Date,
  /// Whether accrual on default is paid (ISDA standard is `true`).
  pub accrual_on_default: bool,
  pub(crate) integration_step_days: i64,
}

impl<T: RealExt> CreditDefaultSwap<T> {
  /// Build a running-spread CDS using the provided premium schedule; panics unless
  /// `0 ≤ recovery_rate < 1`, the schedule has two dates and `effective_date < maturity_date`.
  // One argument per term of the contract.
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    direction: CdsPosition,
    notional: T,
    spread: T,
    recovery_rate: T,
    premium_schedule: Schedule,
    day_count: DayCountConvention,
    effective_date: Date,
    maturity_date: Date,
  ) -> Self {
    assert!(
      recovery_rate >= T::zero() && recovery_rate < T::one(),
      "recovery_rate must satisfy `recovery_rate >= T::zero() && recovery_rate < T::one()`, got recovery_rate = {recovery_rate:?}"
    );
    assert!(
      premium_schedule.adjusted_dates.len() >= 2,
      "premium_schedule must satisfy `premium_schedule.adjusted_dates.len() >= 2`, got premium_schedule.adjusted_dates.len() = {}",
      premium_schedule.adjusted_dates.len()
    );
    assert!(
      effective_date < maturity_date,
      "effective_date must satisfy `effective_date < maturity_date`, got effective_date = {effective_date}, maturity_date = {maturity_date}"
    );
    Self {
      direction,
      notional,
      spread,
      recovery_rate,
      premium_schedule,
      day_count,
      effective_date,
      maturity_date,
      accrual_on_default: true,
      integration_step_days: 1,
    }
  }

  checked_inputs! {
    |p| Self {
      accrual_on_default: p.accrual_on_default,
      integration_step_days: p.integration_step_days,
      ..Self::new(p.direction, p.notional, p.spread, p.recovery_rate, p.premium_schedule, p.day_count, p.effective_date, p.maturity_date)
    };
    /// Deterministic recovery rate $R$ used on default.
    recovery_rate: T => with_recovery_rate,
    /// Premium accrual schedule (coupon start / end / payment dates).
    premium_schedule: Schedule => with_premium_schedule as Schedule,
    /// Protection and premium accrual start here (inclusive).
    effective_date: Date => with_effective_date,
    /// Contract maturity (protection end, inclusive).
    maturity_date: Date => with_maturity_date,
  }

  /// Integration step (in days) used on the fine grid for the protection and
  /// accrual integrals. The ISDA standard uses 1.
  pub fn integration_step_days(&self) -> i64 {
    self.integration_step_days
  }

  /// Running CDS on a plain `frequency` schedule from `effective_date` to `maturity_date`, unlike
  /// [`Self::standard`]; panics as `new`.
  // One argument per term of the contract.
  #[allow(clippy::too_many_arguments)]
  pub fn vanilla(
    direction: CdsPosition,
    notional: T,
    spread: T,
    recovery_rate: T,
    effective_date: Date,
    maturity_date: Date,
    frequency: Frequency,
    day_count: DayCountConvention,
  ) -> Self {
    let schedule = crate::calendar::ScheduleBuilder::new(effective_date, maturity_date)
      .frequency(frequency)
      .build();
    Self::new(
      direction,
      notional,
      spread,
      recovery_rate,
      schedule,
      day_count,
      effective_date,
      maturity_date,
    )
  }

  /// SNAC schedule: quarterly premiums on the unadjusted CDS rolls, the first accruing from the
  /// step-in date `effective_date`; panics unless `maturity_date` is a roll date, or as `new`.
  pub fn standard(
    direction: CdsPosition,
    notional: T,
    spread: T,
    recovery_rate: T,
    effective_date: Date,
    maturity_date: Date,
    day_count: DayCountConvention,
  ) -> Self {
    let schedule = crate::calendar::ScheduleBuilder::new(effective_date, maturity_date)
      .frequency(Frequency::Quarterly)
      .rule(DateGenerationRule::Cds)
      .build();
    Self::new(
      direction,
      notional,
      spread,
      recovery_rate,
      schedule,
      day_count,
      effective_date,
      maturity_date,
    )
  }

  /// Sets the spacing of the protection-leg integration grid. Panics unless `days >= 1`.
  pub fn with_integration_step(mut self, days: i64) -> Self {
    assert!(
      days >= 1,
      "days must satisfy `days >= 1`, got days = {days}"
    );
    self.integration_step_days = days;
    self
  }

  /// Toggle accrual on default.
  pub fn with_accrual_on_default(mut self, enabled: bool) -> Self {
    self.accrual_on_default = enabled;
    self
  }

  /// Full valuation breakdown.
  pub fn valuation(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
  ) -> CdsValuation<T> {
    self.valuation_from(
      valuation_date,
      discount_day_count,
      discount,
      survival,
      LegUnits::default(),
    )
  }

  pub(super) fn accumulate(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
    through: Date,
    mut units: LegUnits<T>,
  ) -> LegUnits<T> {
    let discount = discount.discount_curve();
    let remaining = &self.premium_schedule.adjusted_dates[units.periods..];
    for window in remaining.windows(2) {
      let coupon_start = window[0];
      let coupon_end = window[1];
      if coupon_end > through {
        break;
      }
      units.periods += 1;
      if coupon_end <= valuation_date || coupon_end <= self.effective_date {
        continue;
      }
      let alpha: T = self
        .day_count
        .year_fraction(coupon_start.max(self.effective_date), coupon_end);
      let payment_tau: T = tau_year_fraction(discount_day_count, valuation_date, coupon_end);
      let df_end = discount.discount_factor(payment_tau);
      let q_end = survival.survival_probability(tau_year_fraction(
        DayCountConvention::Actual365Fixed,
        valuation_date,
        coupon_end,
      ));

      units.coupons += alpha * df_end * q_end;

      let (accrual_unit, protection_period) = self.integrate_period(
        valuation_date,
        discount_day_count,
        coupon_start.max(self.effective_date).max(valuation_date),
        coupon_end.min(self.maturity_date),
        discount,
        survival,
      );

      if self.accrual_on_default {
        units.accrual += accrual_unit;
      }
      units.protection += protection_period;
    }

    units
  }

  pub(super) fn valuation_from(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
    prefix: LegUnits<T>,
  ) -> CdsValuation<T> {
    let units = self.accumulate(
      valuation_date,
      discount_day_count,
      discount,
      survival,
      Date::MAX,
      prefix,
    );
    let premium_leg_coupons_npv = self.notional * self.spread * units.coupons;
    let premium_leg_accrual_npv = self.notional * self.spread * units.accrual;
    let premium_leg_npv = premium_leg_coupons_npv + premium_leg_accrual_npv;
    let protection_leg_npv = self.notional * (T::one() - self.recovery_rate) * units.protection;

    let risky_annuity = self.notional * (units.coupons + units.accrual);
    let fair_spread = if risky_annuity.abs() <= T::min_positive_val() {
      T::zero()
    } else {
      protection_leg_npv / risky_annuity
    };

    let net_npv = match self.direction {
      CdsPosition::Buyer => protection_leg_npv - premium_leg_npv,
      CdsPosition::Seller => premium_leg_npv - protection_leg_npv,
    };

    CdsValuation {
      protection_leg_npv,
      premium_leg_coupons_npv,
      premium_leg_accrual_npv,
      premium_leg_npv,
      risky_annuity,
      fair_spread,
      net_npv,
      direction: self.direction,
    }
  }

  /// Net present value.
  pub fn npv(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, discount, survival)
      .net_npv
  }

  /// Fair (par) running spread consistent with the provided curves.
  pub fn fair_spread(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, discount, survival)
      .fair_spread
  }

  /// Risky PV01 — PV of a 1-unit running spread (ISDA annuity).
  pub fn risky_annuity(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    discount: &(impl CurveProvider<T> + ?Sized),
    survival: &SurvivalCurve<T>,
  ) -> T {
    self
      .valuation(valuation_date, discount_day_count, discount, survival)
      .risky_annuity
  }

  /// Discrete trapezoidal integration of the accrual-on-default and protection
  /// integrals over a single coupon period.
  fn integrate_period(
    &self,
    valuation_date: Date,
    discount_day_count: DayCountConvention,
    period_start: Date,
    period_end: Date,
    discount: &crate::curves::DiscountCurve<T>,
    survival: &SurvivalCurve<T>,
  ) -> (T, T) {
    if period_end <= period_start {
      return (T::zero(), T::zero());
    }
    let total_days = i64::from((period_end - period_start).get_days());
    if total_days <= 0 {
      return (T::zero(), T::zero());
    }
    let step = self.integration_step_days.min(total_days).max(1);

    let mut cursor = period_start;
    let mut df_prev = discount.discount_factor(tau_year_fraction(
      discount_day_count,
      valuation_date,
      cursor,
    ));
    let mut q_prev = survival.survival_probability(tau_year_fraction(
      DayCountConvention::Actual365Fixed,
      valuation_date,
      cursor,
    ));

    let mut accrual_unit = T::zero();
    let mut protection_unit = T::zero();
    let half = T::from_f64_fast(0.5);

    while cursor < period_end {
      let delta_days = step.min(i64::from((period_end - cursor).get_days()));
      let next = cursor + delta_days.days();

      let df_next =
        discount.discount_factor(tau_year_fraction(discount_day_count, valuation_date, next));
      let q_next = survival.survival_probability(tau_year_fraction(
        DayCountConvention::Actual365Fixed,
        valuation_date,
        next,
      ));

      let df_mid = half * (df_prev + df_next);
      let dq = q_prev - q_next;

      // Mid-period accrual fraction α(period_start, u_mid).
      let alpha_to_cursor: T = self.day_count.year_fraction(period_start, cursor);
      let alpha_slice: T = self.day_count.year_fraction(cursor, next);
      let accrual_factor_mid = alpha_to_cursor + half * alpha_slice;

      accrual_unit += df_mid * dq * accrual_factor_mid;
      protection_unit += df_mid * dq;

      cursor = next;
      df_prev = df_next;
      q_prev = q_next;
    }

    (accrual_unit, protection_unit)
  }
}

fn tau_year_fraction<T: RealExt>(dcc: DayCountConvention, valuation_date: Date, target: Date) -> T {
  if target <= valuation_date {
    T::zero()
  } else {
    dcc.year_fraction(valuation_date, target)
  }
}
