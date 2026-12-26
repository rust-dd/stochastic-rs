//! Inflation curves: zero-coupon breakevens from ZCIIS quotes, with `I(0, T)` the forward CPI,
//! and year-on-year breakevens from YYIIS quotes.
//!
//! $$
//! \big(1 + b_{\text{ZC}}(T)\big)^T = \frac{I(0, T)}{I(0)},\qquad
//! 1 + b_{\text{YoY}}(T_{i-1}, T_i) = E^{\mathbb Q_{T_i}}\\!\big\[I(T_i)/I(T_{i-1})\big\]
//! $$
use std::fmt::Debug;

use ndarray::Array1;

use crate::traits::RealExt;

/// Generic interface used by inflation-linked instruments to obtain the
/// projected (forward) CPI value at any settlement time.
pub trait InflationCurve<T: RealExt>: Debug + Send + Sync {
  /// Forward CPI level at year-fraction `t` from the curve's reference
  /// date, as a multiple of the base index.
  fn forward_index_ratio(&self, t: T) -> T;

  /// Annualised zero-coupon breakeven rate $b_{\text{ZC}}(T)$ such that
  /// $(1 + b_{\text{ZC}}(T))^T = I(0,T)/I(0)$; NaN at a non-positive (or sub-epsilon) `t`.
  fn breakeven_rate(&self, t: T) -> T {
    let ratio = self.forward_index_ratio(t);
    if t <= T::machine_epsilon() {
      return T::nan();
    }
    ratio.powf(T::one() / t) - T::one()
  }

  /// Spot index ratio at $t=0$ (always $1$ for a curve calibrated to the
  /// market base).
  fn spot_ratio(&self) -> T {
    T::one()
  }
}

/// Zero-coupon breakeven curve interpolated linearly in the breakeven rate.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ZeroCouponInflationCurve<T: RealExt> {
  pub(crate) pillars: Array1<T>,
  pub(crate) breakevens: Array1<T>,
}

impl<T: RealExt> ZeroCouponInflationCurve<T> {
  /// Panics unless the pillars strictly increase, are nonempty and match the breakeven count.
  pub fn new(pillars: Array1<T>, breakevens: Array1<T>) -> Self {
    assert!(
      pillars.len() == breakevens.len(),
      "breakevens must satisfy `pillars.len() == breakevens.len()`, got pillars.len() = {}, \
       breakevens.len() = {}",
      pillars.len(),
      breakevens.len()
    );
    assert!(
      !pillars.is_empty(),
      "pillars must satisfy `!pillars.is_empty()`, got pillars.len() = 0"
    );
    for w in pillars.windows(2) {
      assert!(
        w[1] > w[0],
        "pillars must satisfy `w[1] > w[0]`, got adjacent pillars = {w:?}"
      );
    }
    Self {
      pillars,
      breakevens,
    }
  }

  checked_inputs! {
    /// Sorted maturities (year fractions, strictly positive).
    pillars: Array1<T> => with_pillars as Array1<T>,
    /// Annualised breakeven rates per pillar.
    breakevens: Array1<T> => with_breakevens as Array1<T>,
  }

  fn interp_breakeven(&self, t: T) -> T {
    let n = self.pillars.len();
    if t <= self.pillars[0] {
      return self.breakevens[0];
    }
    if t >= self.pillars[n - 1] {
      return self.breakevens[n - 1];
    }
    for i in 0..n - 1 {
      let t0 = self.pillars[i];
      let t1 = self.pillars[i + 1];
      if t >= t0 && t <= t1 {
        let w = (t - t0) / (t1 - t0);
        return self.breakevens[i] * (T::one() - w) + self.breakevens[i + 1] * w;
      }
    }
    self.breakevens[n - 1]
  }
}

impl<T: RealExt> InflationCurve<T> for ZeroCouponInflationCurve<T> {
  fn forward_index_ratio(&self, t: T) -> T {
    if t <= T::machine_epsilon() {
      return T::one();
    }
    let b = self.interp_breakeven(t);
    (T::one() + b).powf(t)
  }
}

/// Year-on-year breakeven curve. Stores annualised forward
/// year-on-year breakeven rates for each interval $\[T_{i-1}, T_i\]$.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct YoyInflationCurve<T: RealExt> {
  pub(crate) end_points: Array1<T>,
  pub(crate) yoy_breakevens: Array1<T>,
}

impl<T: RealExt> YoyInflationCurve<T> {
  /// Panics unless the endpoints are nonempty, positive and strictly increasing, with one rate per
  /// endpoint.
  pub fn new(end_points: Array1<T>, yoy_breakevens: Array1<T>) -> Self {
    assert!(
      end_points.len() == yoy_breakevens.len(),
      "yoy_breakevens must satisfy `end_points.len() == yoy_breakevens.len()`, got \
       end_points.len() = {}, yoy_breakevens.len() = {}",
      end_points.len(),
      yoy_breakevens.len()
    );
    assert!(
      !end_points.is_empty(),
      "end_points must satisfy `!end_points.is_empty()`, got end_points.len() = 0"
    );
    for w in end_points.windows(2) {
      assert!(
        w[1] > w[0],
        "end_points must satisfy `w[1] > w[0]`, got adjacent end points = {w:?}"
      );
    }
    assert!(
      end_points[0] > T::zero(),
      "end_points must satisfy `end_points[0] > T::zero()`, got end_points[0] = {:?}",
      end_points[0]
    );
    Self {
      end_points,
      yoy_breakevens,
    }
  }

  checked_inputs! {
    /// Tenor end points in years, positive and strictly increasing: the intervals are $\[0, t_1\]$,
    /// $\[t_1, t_2\]$, and so on.
    end_points: Array1<T> => with_end_points as Array1<T>,
    /// Annualised breakeven rates for each interval.
    yoy_breakevens: Array1<T> => with_yoy_breakevens as Array1<T>,
  }
}

impl<T: RealExt> InflationCurve<T> for YoyInflationCurve<T> {
  fn forward_index_ratio(&self, t: T) -> T {
    let mut ratio = T::one();
    let mut prev = T::zero();
    for (i, &end) in self.end_points.iter().enumerate() {
      if t <= prev {
        break;
      }
      let span = end.min(t) - prev;
      if span <= T::zero() {
        break;
      }
      ratio = ratio * (T::one() + self.yoy_breakevens[i]).powf(span);
      prev = end;
      if t <= end {
        return ratio;
      }
    }
    if t > prev {
      let last = *self.yoy_breakevens.last().unwrap();
      ratio = ratio * (T::one() + last).powf(t - prev);
    }
    ratio
  }
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;

  #[test]
  fn zc_curve_forward_ratio() {
    let c: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 5.0, 10.0], array![0.025, 0.024, 0.023]);
    let ratio_5 = c.forward_index_ratio(5.0);
    let expected = (1.0_f64 + 0.024).powf(5.0);
    assert!((ratio_5 - expected).abs() < 1e-12);
  }

  #[test]
  fn zc_curve_breakeven_inversion() {
    let c: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 5.0, 10.0], array![0.025, 0.024, 0.023]);
    let b = c.breakeven_rate(5.0);
    assert!((b - 0.024).abs() < 1e-12);
  }

  #[test]
  fn zc_curve_clamps_below_first_and_above_last() {
    let c: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0, 5.0], array![0.02, 0.03]);
    assert!((c.forward_index_ratio(0.5) - 1.02_f64.powf(0.5)).abs() < 1e-12);
    assert!((c.forward_index_ratio(10.0) - 1.03_f64.powf(10.0)).abs() < 1e-12);
  }

  #[test]
  fn zc_curve_t0_is_unity() {
    let c: ZeroCouponInflationCurve<f64> =
      ZeroCouponInflationCurve::new(array![1.0], array![0.025]);
    assert!((c.forward_index_ratio(0.0) - 1.0).abs() < 1e-12);
  }

  #[test]
  fn yoy_curve_compounds_correctly() {
    let c: YoyInflationCurve<f64> =
      YoyInflationCurve::new(array![1.0, 2.0, 3.0], array![0.02, 0.025, 0.03]);
    let ratio_3 = c.forward_index_ratio(3.0);
    let expected = 1.02 * 1.025 * 1.03;
    assert!((ratio_3 - expected).abs() < 1e-12);
  }

  #[test]
  fn yoy_curve_intermediate_time_partial_compounding() {
    let c: YoyInflationCurve<f64> = YoyInflationCurve::new(array![1.0, 2.0], array![0.02, 0.04]);
    let ratio_15 = c.forward_index_ratio(1.5);
    let expected = 1.02 * 1.04_f64.powf(0.5);
    assert!((ratio_15 - expected).abs() < 1e-12);
  }
}
