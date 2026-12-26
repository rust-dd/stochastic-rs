//! Inflation-linked swaps: the zero-coupon swap pays once at `T`, with fair rate
//! `K* = (I(0, T)/I(0))^{1/T} − 1`, and the year-on-year swap pays annually.
//!
//! $$
//! \text{ZCIIS:}\quad N\left\[\frac{I(T)}{I(0)} - 1\right\]
//! \ \text{against}\ N\left\[(1 + K)^T - 1\right\],
//! \qquad
//! \text{YYIIS:}\quad N\left\[\frac{I(T_i)}{I(T_{i-1})} - 1\right\]\tau_i
//! \ \text{against}\ N \cdot K \cdot \tau_i
//! $$
//!
//! Reference: Mercurio (2005), Quant. Finance 5, §6 (YoY convexity), DOI 10.1080/14697680500148851
//! Reference: Brigo & Mercurio (2006), "Interest Rate Models", 2nd ed., §16.5 (YoY convexity)
use ndarray::Array1;

use super::InflationCurve;
use crate::traits::RealExt;

/// Leg values, net value and fair fixed rate of an inflation swap.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct InflationSwapValuation<T: RealExt> {
  /// Payments indexed to realized or projected inflation.
  pub inflation_leg: T,
  /// Contractual payments exchanged for the inflation-linked leg.
  pub fixed_leg: T,
  /// Inflation leg minus fixed leg.
  pub npv: T,
  /// Fixed rate at which `npv` is zero.
  pub fair_fixed_rate: T,
}

/// Zero-coupon inflation-indexed swap.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ZeroCouponInflationSwap<T: RealExt> {
  /// Notional of the single exchange at maturity.
  pub notional: T,
  /// Fixed (par) rate.
  pub fixed_rate: T,
  /// Time to maturity in years.
  pub tau: T,
}

impl<T: RealExt> ZeroCouponInflationSwap<T> {
  /// The fixed rate is annualized and the tenor is in years.
  pub const fn new(notional: T, fixed_rate: T, tau: T) -> Self {
    Self {
      notional,
      fixed_rate,
      tau,
    }
  }

  /// Net present value, inflation leg minus fixed leg, paid at $T$ and discounted by the
  /// caller's `nominal_df`, $P_n(0,T)$.
  pub fn npv(&self, curve: &(impl InflationCurve<T> + ?Sized), nominal_df: T) -> T {
    let (inflation_leg, fixed_leg) = self.undiscounted_legs(curve);
    nominal_df * (inflation_leg - fixed_leg)
  }

  /// Both legs discounted by `nominal_df`, with [`npv`](Self::npv) and the fair fixed rate.
  pub fn valuation(
    &self,
    curve: &(impl InflationCurve<T> + ?Sized),
    nominal_df: T,
  ) -> InflationSwapValuation<T> {
    let (inflation_leg, fixed_leg) = self.undiscounted_legs(curve);
    InflationSwapValuation {
      inflation_leg: nominal_df * inflation_leg,
      fixed_leg: nominal_df * fixed_leg,
      npv: nominal_df * (inflation_leg - fixed_leg),
      fair_fixed_rate: self.fair_fixed_rate(curve),
    }
  }

  fn undiscounted_legs(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> (T, T) {
    let inflation_leg = self.notional * (curve.forward_index_ratio(self.tau) - T::one());
    let fixed_leg = self.notional * ((T::one() + self.fixed_rate).powf(self.tau) - T::one());
    (inflation_leg, fixed_leg)
  }

  /// Par rate that makes the swap NPV zero.
  pub fn fair_fixed_rate(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> T {
    if self.tau <= T::machine_epsilon() {
      return T::zero();
    }
    curve
      .forward_index_ratio(self.tau)
      .powf(T::one() / self.tau)
      - T::one()
  }
}

/// Year-on-year inflation-indexed swap (YYIIS) with annual settlements.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct YearOnYearInflationSwap<T: RealExt> {
  /// Notional of each annual exchange.
  pub notional: T,
  /// Fixed rate paid against each year's inflation rate.
  pub fixed_rate: T,
  payment_times: Array1<T>,
  accrual_factors: Array1<T>,
  nominal_discount_factors: Array1<T>,
}

impl<T: RealExt> YearOnYearInflationSwap<T> {
  /// Panics unless payment times, accrual factors and nominal discount factors have equal lengths.
  pub fn new(
    notional: T,
    fixed_rate: T,
    payment_times: Array1<T>,
    accrual_factors: Array1<T>,
    nominal_discount_factors: Array1<T>,
  ) -> Self {
    assert!(
      payment_times.len() == accrual_factors.len(),
      "accrual_factors must satisfy `payment_times.len() == accrual_factors.len()`, got \
       payment_times.len() = {}, accrual_factors.len() = {}",
      payment_times.len(),
      accrual_factors.len()
    );
    assert!(
      payment_times.len() == nominal_discount_factors.len(),
      "nominal_discount_factors must satisfy `payment_times.len() == \
       nominal_discount_factors.len()`, got payment_times.len() = {}, \
       nominal_discount_factors.len() = {}",
      payment_times.len(),
      nominal_discount_factors.len()
    );
    Self {
      notional,
      fixed_rate,
      payment_times,
      accrual_factors,
      nominal_discount_factors,
    }
  }

  checked_inputs! {
    |p| Self::new(
      p.notional,
      p.fixed_rate,
      p.payment_times,
      p.accrual_factors,
      p.nominal_discount_factors,
    );
    /// Year-fractions (in years, from the trade date to each payment).
    payment_times: Array1<T> => with_payment_times as Array1<T>,
    /// Year-fractions for accrual periods (typically all 1.0 for an annual
    /// schedule).
    accrual_factors: Array1<T> => with_accrual_factors as Array1<T>,
    /// Discount factors $P_n(0, t_i)$ matching `payment_times`.
    nominal_discount_factors: Array1<T> => with_nominal_discount_factors as Array1<T>,
  }

  /// Inflation-leg PV with $E^{T_i}\[I(t_i)/I(t_{i-1})\] = I^{ZC}(t_i)/I^{ZC}(t_{i-1})$: exact for
  /// deterministic curves, without the convexity adjustment of stochastic inflation.
  pub fn inflation_leg_pv(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> T {
    let mut pv = T::zero();
    let mut prev_t = T::zero();
    for i in 0..self.payment_times.len() {
      let t_i = self.payment_times[i];
      let r_prev = if prev_t <= T::machine_epsilon() {
        T::one()
      } else {
        curve.forward_index_ratio(prev_t)
      };
      let r_curr = curve.forward_index_ratio(t_i);
      let yoy = r_curr / r_prev - T::one();
      pv += self.notional * yoy * self.accrual_factors[i] * self.nominal_discount_factors[i];
      prev_t = t_i;
    }
    pv
  }

  /// Fixed-leg PV.
  pub fn fixed_leg_pv(&self) -> T {
    let mut pv = T::zero();
    for i in 0..self.payment_times.len() {
      pv += self.notional
        * self.fixed_rate
        * self.accrual_factors[i]
        * self.nominal_discount_factors[i];
    }
    pv
  }

  /// Net PV (inflation leg minus fixed leg).
  pub fn npv(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> T {
    self.inflation_leg_pv(curve) - self.fixed_leg_pv()
  }

  /// Both legs, with [`npv`](Self::npv) and the fair fixed rate.
  pub fn valuation(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> InflationSwapValuation<T> {
    InflationSwapValuation {
      inflation_leg: self.inflation_leg_pv(curve),
      fixed_leg: self.fixed_leg_pv(),
      npv: self.npv(curve),
      fair_fixed_rate: self.fair_fixed_rate(curve),
    }
  }

  /// Par fixed rate that makes NPV zero.
  pub fn fair_fixed_rate(&self, curve: &(impl InflationCurve<T> + ?Sized)) -> T {
    let inf_pv = self.inflation_leg_pv(curve);
    let mut weight = T::zero();
    for i in 0..self.payment_times.len() {
      weight += self.notional * self.accrual_factors[i] * self.nominal_discount_factors[i];
    }
    if weight.abs() < T::machine_epsilon() {
      return T::zero();
    }
    inf_pv / weight
  }
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;
  use crate::inflation::ZeroCouponInflationCurve;

  #[test]
  fn zciis_par_makes_npv_zero() {
    let curve: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 5.0, 10.0], array![0.025, 0.024, 0.023]);
    let s = ZeroCouponInflationSwap::<f64> {
      notional: 1_000_000.0,
      fixed_rate: 0.0,
      tau: 5.0,
    };
    let par = s.fair_fixed_rate(&curve);
    let s_par = ZeroCouponInflationSwap::<f64> {
      notional: 1_000_000.0,
      fixed_rate: par,
      tau: 5.0,
    };
    let npv = s_par.npv(&curve, (-0.04_f64 * 5.0).exp());
    assert!(npv.abs() < 1e-7, "npv at par={npv}");
  }

  #[test]
  fn zciis_value_increases_when_curve_steepens() {
    let curve_lo: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![5.0], array![0.02]);
    let curve_hi: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![5.0], array![0.04]);
    let s = ZeroCouponInflationSwap::<f64> {
      notional: 1_000_000.0,
      fixed_rate: 0.025,
      tau: 5.0,
    };
    let df = (-0.04_f64 * 5.0).exp();
    let lo = s.npv(&curve_lo, df);
    let hi = s.npv(&curve_hi, df);
    assert!(hi > lo, "lo={lo}, hi={hi}");
  }

  #[test]
  fn yyiis_telescopes_to_zc_under_constant_breakeven() {
    let breakeven = 0.025_f64;
    let curve: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 5.0], array![breakeven, breakeven]);
    let nominal_r = 0.04_f64;
    let n = 5;
    let payment_times = Array1::from_iter((1..=n).map(|i| i as f64));
    let accrual_factors = Array1::from_elem(n, 1.0_f64);
    let dfs = Array1::from_iter((1..=n).map(|i| (-nominal_r * i as f64).exp()));
    let s = YearOnYearInflationSwap::<f64>::new(
      1_000_000.0,
      breakeven,
      payment_times,
      accrual_factors,
      dfs,
    );
    let npv = s.npv(&curve);
    // Under constant breakeven and YoY = breakeven exactly each year, the
    // YYIIS NPV is identically zero at fixed_rate = breakeven.
    assert!(npv.abs() < 1e-7, "npv={npv}");
  }

  #[test]
  fn yyiis_par_rate_zero_npv() {
    let curve: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 3.0, 5.0], array![0.02, 0.025, 0.03]);
    let nominal_r = 0.035_f64;
    let n = 5;
    let payment_times = Array1::from_iter((1..=n).map(|i| i as f64));
    let accrual_factors = Array1::from_elem(n, 1.0);
    let dfs = Array1::from_iter((1..=n).map(|i| (-nominal_r * i as f64).exp()));
    let s = YearOnYearInflationSwap::<f64>::new(
      100.0,
      0.0,
      payment_times.clone(),
      accrual_factors.clone(),
      dfs.clone(),
    );
    let par = s.fair_fixed_rate(&curve);
    let s_par =
      YearOnYearInflationSwap::<f64>::new(100.0, par, payment_times, accrual_factors, dfs);
    assert!(s_par.npv(&curve).abs() < 1e-9);
  }
}
