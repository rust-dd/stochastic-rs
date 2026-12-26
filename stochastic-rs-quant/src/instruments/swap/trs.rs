//! Total return swap: the receiver gets capital gain plus dividends, whose risk-neutral growth
//! is `e^{rΔt}` whatever the dividend yield, and pays `funding_rate + spread`.
//!
//! $$
//! F_{\mathrm{TR}}(t) = S_0\\,e^{r\\,t},\qquad
//! R_i = \frac{F_{\mathrm{TR}}(t_i)}{F_{\mathrm{TR}}(t_{i-1})} - 1 = e^{r\\,\alpha_i} - 1
//! $$
//!
//! $$
//! \mathrm{PV}\_{\mathrm{eq}} = N \sum\_i D(t\_i)\\, R\_i,\qquad
//! \mathrm{PV}\_{\mathrm{fnd}} = N \sum\_i D(t\_i)\\,\alpha\_i\\,(r\_i + s)
//! $$
//!
//! Reference: Hull (2021), "Options, Futures, and Other Derivatives", 11th ed., §35.8
//! Reference: Brigo et al. (2013), "Counterparty Credit Risk, Collateral and Funding", Wiley, §13

use crate::traits::RealExt;

/// Direction in which the swap is held.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrsDirection {
  /// Receive equity total return, pay funding leg.
  #[default]
  ReceiveEquity,
  /// Pay equity total return, receive funding leg.
  PayEquity,
}

/// Schedule entry: accrual end time (in years) and day-count fraction.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TrsPeriod<T: RealExt> {
  /// End of the financing period in years.
  pub end_time: T,
  /// Year fraction used to convert a quoted rate to a cash amount.
  pub accrual: T,
  /// Annualized financing rate applied to the notional.
  pub funding_rate: T,
}

impl<T: RealExt> TrsPeriod<T> {
  /// The end time is measured from valuation and the accrual covers this period alone.
  pub const fn new(end_time: T, accrual: T, funding_rate: T) -> Self {
    Self {
      end_time,
      accrual,
      funding_rate,
    }
  }
}

/// Total return swap on one equity reference or a basket NAV. The reference's total wealth
/// grows at `equity_drift_rate` in expectation, so the dividend yield is not an input.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TotalReturnSwap<T: RealExt> {
  /// Principal used to scale the cash flows.
  pub notional: T,
  /// Spot price of the reference asset.
  pub s: T,
  /// Continuously compounded drift of the reference's total wealth, capital plus dividends:
  /// the OIS rate under OIS collateral, the funding rate for a funded TRS.
  pub equity_drift_rate: T,
  /// Accrual schedule — one entry per period.
  pub schedule: Vec<TrsPeriod<T>>,
  /// Spread paid on top of the funding rate.
  pub spread: T,
  /// Determines which leg the position receives.
  pub direction: TrsDirection,
}

/// Valuation summary for a TRS.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrsValuation<T: RealExt> {
  /// PV of the equity total-return leg (positive value to the receiver).
  pub equity_leg_pv: T,
  /// PV of the funding leg (positive value to the receiver of the funding
  /// payments, negative to the payer).
  pub funding_leg_pv: T,
  /// Signed net PV under the swap direction.
  pub net_pv: T,
  /// Fair spread (added to funding rate) that makes `net_pv = 0` for the
  /// prevailing equity-drift / dividend / discount inputs.
  pub fair_spread: T,
  /// Annuity = $\sum_i D(t_i)\\,\alpha_i$ — basis-point value of the spread.
  pub spread_annuity: T,
  /// Per-period equity cash flows (forward returns × notional).
  pub equity_cashflows: Vec<T>,
  /// Per-period funding cash flows ((rate + spread) × accrual × notional).
  pub funding_cashflows: Vec<T>,
}

impl<T: RealExt> TotalReturnSwap<T> {
  /// Each period supplies its own funding rate. The spread applies to every period.
  pub const fn new(
    notional: T,
    s: T,
    equity_drift_rate: T,
    schedule: Vec<TrsPeriod<T>>,
    spread: T,
    direction: TrsDirection,
  ) -> Self {
    Self {
      notional,
      s,
      equity_drift_rate,
      schedule,
      spread,
      direction,
    }
  }

  /// Total-return forward $F_{\mathrm{TR}}(t) = S_0\\,e^{r\\,t}$ — the
  /// reference for per-period total-return calculations.
  pub fn total_return_forward(&self, t: T) -> T {
    self.s * (self.equity_drift_rate * t).exp()
  }

  /// Value the swap given a discount-factor function `df(t)`.
  pub fn valuation<F: Fn(T) -> T>(&self, df: F) -> TrsValuation<T> {
    let one = T::one();
    let zero = T::zero();
    let n = self.schedule.len();
    let mut prev_fwd = self.s;
    let mut equity_pv = zero;
    let mut funding_pv = zero;
    let mut annuity = zero;
    let mut equity_cf = Vec::with_capacity(n);
    let mut funding_cf = Vec::with_capacity(n);

    for period in &self.schedule {
      let fwd_now = self.total_return_forward(period.end_time);
      let r_eq = fwd_now / prev_fwd - one;
      let cf_eq = self.notional * r_eq;
      let cf_fund = self.notional * period.accrual * (period.funding_rate + self.spread);
      let disc = df(period.end_time);
      equity_pv += disc * cf_eq;
      funding_pv += disc * cf_fund;
      annuity += disc * period.accrual;
      equity_cf.push(cf_eq);
      funding_cf.push(cf_fund);
      prev_fwd = fwd_now;
    }

    let funding_no_spread: T = self
      .schedule
      .iter()
      .map(|p| df(p.end_time) * p.accrual * p.funding_rate)
      .fold(zero, |acc, x| acc + x);
    let fair_spread = if annuity != zero {
      (equity_pv - funding_no_spread * self.notional) / (annuity * self.notional)
    } else {
      T::nan()
    };
    let net_pv = match self.direction {
      TrsDirection::ReceiveEquity => equity_pv - funding_pv,
      TrsDirection::PayEquity => funding_pv - equity_pv,
    };

    TrsValuation {
      equity_leg_pv: equity_pv,
      funding_leg_pv: funding_pv,
      net_pv,
      fair_spread,
      spread_annuity: annuity * self.notional,
      equity_cashflows: equity_cf,
      funding_cashflows: funding_cf,
    }
  }

  /// Net present value given a discount-factor function.
  pub fn npv<F: Fn(T) -> T>(&self, df: F) -> T {
    self.valuation(df).net_pv
  }

  /// Net present value at a flat continuously compounded discount rate.
  pub fn npv_flat(&self, discount_rate: T) -> T {
    self.valuation_flat(discount_rate).net_pv
  }

  /// Value both legs at a flat continuously compounded discount rate.
  pub fn valuation_flat(&self, discount_rate: T) -> TrsValuation<T> {
    self.valuation(|t| (-discount_rate * t).exp())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn quarterly_schedule(maturity: f64, rate: f64) -> Vec<TrsPeriod<f64>> {
    let n = (maturity * 4.0).round() as usize;
    let dt = maturity / n as f64;
    (1..=n)
      .map(|i| TrsPeriod {
        end_time: dt * i as f64,
        accrual: dt,
        funding_rate: rate,
      })
      .collect()
  }

  #[test]
  fn fair_spread_small_for_self_financing_continuous() {
    // The receiver gets e^{rα} − 1 against the payer's rα: the gap is the compounding
    // correction ½ r² α² + O(α³), small but not zero.
    let trs = TotalReturnSwap {
      notional: 1_000_000.0,
      s: 100.0,
      equity_drift_rate: 0.04,
      schedule: quarterly_schedule(1.0, 0.04),
      spread: 0.0,
      direction: TrsDirection::ReceiveEquity,
    };
    let v = trs.valuation_flat(0.04);
    assert_eq!(v.net_pv, trs.npv_flat(0.04));
    assert_eq!(v.net_pv, trs.npv(|t| (-0.04_f64 * t).exp()));
    // For r=4%, quarterly: per-period gap ≈ 0.5·0.04²·0.25 = 2e-4.
    assert!(v.fair_spread.abs() < 5e-4, "fair_spread={}", v.fair_spread);
    assert!(
      v.fair_spread > 0.0,
      "TR ≥ simple-funding ⇒ fair spread positive"
    );
  }

  #[test]
  fn dividend_yield_does_not_enter_total_return() {
    // The swap pays capital plus dividends, and E[total return] = e^{r·dt} − 1 whatever q is,
    // so the model has no dividend-yield field.
    let trs = TotalReturnSwap {
      notional: 1.0,
      s: 100.0,
      equity_drift_rate: 0.05,
      schedule: quarterly_schedule(1.0, 0.05),
      spread: 0.0,
      direction: TrsDirection::ReceiveEquity,
    };
    let v = trs.valuation_flat(0.05);
    assert!(v.equity_leg_pv > 0.0);
  }

  #[test]
  fn pay_vs_receive_have_opposite_signs() {
    let mut trs = TotalReturnSwap {
      notional: 1_000_000.0,
      s: 100.0,
      equity_drift_rate: 0.06,
      schedule: quarterly_schedule(1.0, 0.04),
      spread: 0.005,
      direction: TrsDirection::ReceiveEquity,
    };
    let v_recv = trs.valuation_flat(0.04);
    trs.direction = TrsDirection::PayEquity;
    let v_pay = trs.valuation_flat(0.04);
    assert!((v_recv.net_pv + v_pay.net_pv).abs() < 1e-9);
  }

  #[test]
  fn fair_spread_zeroes_net_pv() {
    let mut trs = TotalReturnSwap {
      notional: 1_000_000.0,
      s: 100.0,
      equity_drift_rate: 0.06,
      schedule: quarterly_schedule(2.0, 0.04),
      spread: 0.0,
      direction: TrsDirection::ReceiveEquity,
    };
    let v0 = trs.valuation_flat(0.04);
    trs.spread = v0.fair_spread;
    let v1 = trs.valuation_flat(0.04);
    assert!(
      v1.net_pv.abs() < 1e-7,
      "net_pv at fair spread = {}",
      v1.net_pv
    );
  }

  #[test]
  fn cashflows_match_period_count() {
    let trs = TotalReturnSwap {
      notional: 1.0,
      s: 100.0,
      equity_drift_rate: 0.05,
      schedule: quarterly_schedule(1.0, 0.05),
      spread: 0.0,
      direction: TrsDirection::ReceiveEquity,
    };
    let v = trs.valuation_flat(0.05);
    assert_eq!(v.equity_cashflows.len(), 4);
    assert_eq!(v.funding_cashflows.len(), 4);
  }

  #[test]
  fn matches_textbook_one_period_formula() {
    // Single-period bullet TRS, total return = e^{r·T}-1, funding = r·T.
    // Fair spread × T ≈ 0.5 r² T (Taylor expansion of e^{rT}-1-rT).
    let r = 0.05;
    let t: f64 = 1.0;
    let trs = TotalReturnSwap {
      notional: 1.0,
      s: 100.0,
      equity_drift_rate: r,
      schedule: vec![TrsPeriod {
        end_time: t,
        accrual: t,
        funding_rate: r,
      }],
      spread: 0.0,
      direction: TrsDirection::ReceiveEquity,
    };
    let v = trs.valuation_flat(r);
    let expected_eq_cf = (r * t).exp() - 1.0;
    let expected_fund_cf = r * t;
    assert!((v.equity_cashflows[0] - expected_eq_cf).abs() < 1e-12);
    assert!((v.funding_cashflows[0] - expected_fund_cf).abs() < 1e-12);
    let expected_spread = (expected_eq_cf - expected_fund_cf) / t;
    assert!((v.fair_spread - expected_spread).abs() < 1e-12);
  }
}
