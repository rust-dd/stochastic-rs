//! Discount curve on calibrated `(t, D)` pairs: interpolated `D(t)`, zero rates `−ln D(t)/t`,
//! forwards `−(ln D(t₂) − ln D(t₁))/(t₂ − t₁)` and par rates.
//!
//! Reference: Brigo & Mercurio (2006), 2nd ed., DOI 10.1007/978-3-540-34604-3

use ndarray::Array1;
use ndarray::ArrayView1;

use super::check_pillar_lengths;
use super::interpolation::Interpolator;
use super::types::Compounding;
use super::types::CurvePoint;
use super::types::InterpolationMethod;
use crate::calendar::Frequency;
use crate::traits::RealExt;

/// A calibrated discount curve built from (time, discount_factor) pairs.
///
/// Supports arbitrary interpolation methods and compounding conventions.
#[derive(Debug, Clone)]
pub struct DiscountCurve<T: RealExt> {
  inner: Interpolator<T, Vec<CurvePoint<T>>>,
}

impl<T: RealExt> DiscountCurve<T> {
  /// A curve through `points`, sorted by time, without a `t = 0` pillar (it is 1 there); panics
  /// unless each time is finite, not negative and unique, and each discount factor finite and > 0.
  pub fn new(points: Vec<CurvePoint<T>>, method: InterpolationMethod) -> Self {
    if let Some(p) = points.iter().find(|p| !p.time.is_finite()) {
      panic!(
        "points must satisfy `p.time.is_finite()` for every p, got p.time = {:?}",
        p.time
      );
    }
    if let Some(p) = points.iter().find(|p| p.time < T::zero()) {
      panic!(
        "points must satisfy `p.time >= T::zero()` for every p, got p.time = {:?}",
        p.time
      );
    }
    if let Some(p) = points
      .iter()
      .find(|p| !(p.discount_factor.is_finite() && p.discount_factor > T::zero()))
    {
      panic!(
        "points must satisfy `p.discount_factor.is_finite() && p.discount_factor > T::zero()` for every p, got p.discount_factor = {:?}",
        p.discount_factor
      );
    }
    let mut pts = points;
    pts.sort_by(|a, b| a.time.nan_last(&b.time));
    if let Some(w) = pts.windows(2).find(|w| w[0].time == w[1].time) {
      panic!(
        "points must satisfy `a.time != b.time` for every pair, got time = {:?} twice",
        w[0].time
      );
    }
    pts.retain(|p| p.time > T::zero());
    Self {
      inner: Interpolator::new(pts, method),
    }
  }

  /// Sorts time-factor pairs as [`Self::new`] does. Panics on empty or unequal arrays
  /// or invalid points. Negative rates can give factors above one.
  pub fn from_arrays(
    times: ArrayView1<T>,
    discount_factors: ArrayView1<T>,
    method: InterpolationMethod,
  ) -> Self {
    check_pillar_lengths(times.len(), discount_factors.len(), "discount_factors");
    let points = times
      .iter()
      .zip(discount_factors.iter())
      .map(|(&t, &df)| CurvePoint {
        time: t,
        discount_factor: df,
      })
      .collect();
    Self::new(points, method)
  }

  /// Sorts times with their continuously compounded zero rates. Panics on empty or unequal
  /// arrays or invalid points as in [`Self::new`].
  pub fn from_zero_rates(
    times: ArrayView1<T>,
    rates: ArrayView1<T>,
    method: InterpolationMethod,
  ) -> Self {
    check_pillar_lengths(times.len(), rates.len(), "rates");
    let points = times
      .iter()
      .zip(rates.iter())
      .map(|(&t, &r)| CurvePoint {
        time: t,
        discount_factor: (-r * t).exp(),
      })
      .collect();
    Self::new(points, method)
  }

  /// Number of calibrated points on the curve.
  pub fn len(&self) -> usize {
    self.points().len()
  }

  /// Whether the curve has no points.
  pub fn is_empty(&self) -> bool {
    self.points().is_empty()
  }

  /// Reference to the underlying calibrated points.
  pub fn points(&self) -> &[CurvePoint<T>] {
    self.inner.points()
  }

  /// How the curve interpolates between its pillars.
  pub fn method(&self) -> InterpolationMethod {
    self.inner.method()
  }

  /// Discount factor at `t`: 1 at `t = 0`, NaN before it or at a NaN `t`, and before the first
  /// pillar as the method's function says.
  pub fn discount_factor(&self, t: T) -> T {
    self.inner.discount_factor(t)
  }

  /// Continuously compounded zero rate at `t`; NaN at a non-positive `t`.
  pub fn zero_rate(&self, t: T) -> T {
    if t <= T::zero() {
      return T::nan();
    }
    -self.discount_factor(t).ln() / t
  }

  /// Zero rate at time `t` under a given compounding convention; NaN at a non-positive `t`.
  pub fn zero_rate_with_compounding(&self, t: T, compounding: Compounding) -> T {
    compounding.zero_rate(self.discount_factor(t), t)
  }

  /// Continuously compounded forward rate between `t1` and `t2`; NaN unless `t2 > t1 >= 0`.
  ///
  /// $$
  /// f(t_1, t_2) = -\frac{\ln D(t_2) - \ln D(t_1)}{t_2 - t_1}
  /// $$
  pub fn forward_rate(&self, t1: T, t2: T) -> T {
    if t2 <= t1 {
      return T::nan();
    }
    let d1 = self.discount_factor(t1);
    let d2 = self.discount_factor(t2);
    -(d2.ln() - d1.ln()) / (t2 - t1)
  }

  /// Simple (money-market) forward rate between `t1` and `t2`; NaN unless `t2 > t1 >= 0`.
  ///
  /// $$
  /// F(t_1, t_2) = \frac{1}{t_2 - t_1}\left(\frac{D(t_1)}{D(t_2)} - 1\right)
  /// $$
  pub fn simple_forward_rate(&self, t1: T, t2: T) -> T {
    if t2 <= t1 {
      return T::nan();
    }
    let d1 = self.discount_factor(t1);
    let d2 = self.discount_factor(t2);
    (d1 / d2 - T::one()) / (t2 - t1)
  }

  /// Par swap rate for `maturity` at `frequency`; NaN unless `maturity` is finite and positive.
  ///
  /// $$
  /// S(T) = \frac{1 - D(T)}{\sum_{i=1}^{n} \delta_i\\, D(t_i)}
  /// $$
  pub fn par_rate(&self, maturity: T, frequency: Frequency) -> T {
    let per_year = T::from_f64_fast(frequency.periods_per_year() as f64);
    let periods = (maturity * per_year).ceil();
    if !(periods.is_finite() && periods >= T::one()) {
      return T::nan();
    }
    let n_payments = periods.to_f64().map_or(0, |n| n as usize);

    let delta = T::one() / per_year;
    let mut annuity = T::zero();
    for i in 1..=n_payments {
      let t = T::from_f64_fast(i as f64) * delta;
      annuity += delta * self.discount_factor(t);
    }

    let t_n = T::from_f64_fast(n_payments as f64) * delta;
    (T::one() - self.discount_factor(t_n)) / annuity
  }

  /// [`zero_rate`](Self::zero_rate) at each maturity: NaN at a non-positive one.
  pub fn zero_rates(&self, maturities: ArrayView1<T>) -> Array1<T> {
    Array1::from_vec(maturities.iter().map(|&t| self.zero_rate(t)).collect())
  }

  /// [`discount_factor`](Self::discount_factor) at each maturity: NaN before the origin.
  pub fn discount_factors(&self, maturities: ArrayView1<T>) -> Array1<T> {
    Array1::from_vec(
      maturities
        .iter()
        .map(|&t| self.discount_factor(t))
        .collect(),
    )
  }

  /// Forward rates over consecutive `maturities`, as [`forward_rate`](Self::forward_rate) gives
  /// them; empty for fewer than two.
  pub fn forward_rates(&self, maturities: ArrayView1<T>) -> Array1<T> {
    Array1::from_iter(
      maturities
        .windows(2)
        .into_iter()
        .map(|w| self.forward_rate(w[0], w[1])),
    )
  }
}

#[cfg(test)]
mod tests {
  use super::super::interpolation::interpolate_discount_factor;
  use super::super::types::CurvePoint;
  use super::*;

  #[test]
  fn discount_arrays_must_pair_every_pillar_and_allow_negative_rates() {
    use std::panic::catch_unwind;

    use ndarray::array;

    let method = InterpolationMethod::LogLinearOnDiscountFactors;
    let times = array![1.0_f64, 2.0];
    for values in [array![1.01], array![1.01, 1.02, 1.03]] {
      assert!(
        catch_unwind(|| DiscountCurve::from_arrays(times.view(), values.view(), method)).is_err()
      );
      assert!(
        catch_unwind(|| DiscountCurve::from_zero_rates(times.view(), values.view(), method))
          .is_err()
      );
    }
    let curve = DiscountCurve::from_zero_rates(times.view(), array![-0.01, -0.02].view(), method);
    assert!(curve.discount_factor(2.0) > curve.discount_factor(1.0));
    assert!(curve.discount_factor(1.0) > 1.0);
  }

  fn flat_curve() -> DiscountCurve<f64> {
    let pts = vec![
      CurvePoint {
        time: 0.5,
        discount_factor: (-0.05_f64 * 0.5).exp(),
      },
      CurvePoint {
        time: 1.0,
        discount_factor: (-0.05_f64 * 1.0).exp(),
      },
      CurvePoint {
        time: 2.0,
        discount_factor: (-0.05_f64 * 2.0).exp(),
      },
    ];
    DiscountCurve::new(pts, InterpolationMethod::LogLinearOnDiscountFactors)
  }

  #[test]
  fn a_curve_and_a_trial_with_an_origin_give_the_same_discounts() {
    let points = [
      CurvePoint::new(-0.0, 0.9),
      CurvePoint::new(0.5, 0.99),
      CurvePoint::new(1.0, 0.97),
      CurvePoint::new(2.0, 0.93),
    ];
    for method in [
      InterpolationMethod::LinearOnZeroRates,
      InterpolationMethod::LogLinearOnDiscountFactors,
      InterpolationMethod::CubicSplineOnZeroRates,
      InterpolationMethod::MonotoneConvex,
    ] {
      for n in 0..=points.len() {
        let trial = &points[..n];
        let curve = DiscountCurve::new(trial.iter().rev().copied().collect(), method);
        for t in [f64::NAN, -1.0, -0.0, 0.25, 0.5, 0.75, 1.5, 2.0, 3.0] {
          assert_eq!(
            curve.discount_factor(t).to_bits(),
            interpolate_discount_factor(trial, t, method).to_bits()
          );
        }
      }
    }
  }

  #[test]
  fn discount_factor_below_one_for_positive_rate() {
    let c = flat_curve();
    assert!(c.discount_factor(1.0) < 1.0);
    assert!(c.discount_factor(1.0) > 0.0);
  }

  #[test]
  fn zero_rate_recovers_input_rate_on_log_linear() {
    let c = flat_curve();
    let r = c.zero_rate(1.0);
    assert!((r - 0.05).abs() < 1e-10, "zero rate {r} != 0.05");
  }

  fn with_pillar(discount_factor: f64) -> DiscountCurve<f64> {
    let mut points = flat_curve().points().to_vec();
    points[1].discount_factor = discount_factor;
    DiscountCurve::new(points, InterpolationMethod::LogLinearOnDiscountFactors)
  }

  #[test]
  #[should_panic(
    expected = "points must satisfy `p.discount_factor.is_finite() && p.discount_factor > T::zero()` for every p, got p.discount_factor = NaN"
  )]
  fn a_nan_discount_factor_is_refused() {
    with_pillar(f64::NAN);
  }

  #[test]
  #[should_panic(
    expected = "points must satisfy `p.discount_factor.is_finite() && p.discount_factor > T::zero()` for every p, got p.discount_factor = inf"
  )]
  fn an_infinite_discount_factor_is_refused() {
    with_pillar(f64::INFINITY);
  }

  #[test]
  #[should_panic(
    expected = "points must satisfy `p.discount_factor.is_finite() && p.discount_factor > T::zero()` for every p, got p.discount_factor = 0.0"
  )]
  fn a_zero_discount_factor_is_refused() {
    with_pillar(0.0);
  }

  #[test]
  #[should_panic(
    expected = "points must satisfy `p.discount_factor.is_finite() && p.discount_factor > T::zero()` for every p, got p.discount_factor = -0.5"
  )]
  fn a_negative_discount_factor_is_refused() {
    with_pillar(-0.5);
  }
}
