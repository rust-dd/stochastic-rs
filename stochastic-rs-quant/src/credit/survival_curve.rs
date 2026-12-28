//! Survival curves and piecewise-constant hazard rates: the risk-neutral survival `Q(t)` and the
//! forward hazard `h(t₁, t₂)` between grid times `t₁ < t₂`.
//!
//! $$
//! Q(t)=\mathbb{P}(\tau>t)=\exp\\!\left(-\int_0^t h(s)\\,ds\right),\qquad
//! h(t_1,t_2)=-\frac{\ln Q(t_2)-\ln Q(t_1)}{t_2-t_1}
//! $$
//!
//! Reference: Brigo & Mercurio (2006), 2nd ed., Ch. 22, DOI 10.1007/978-3-540-34604-3
//! Reference: O'Kane & Turnbull (2003), Lehman Brothers Quant. Credit Res. Q.

use std::fmt::Display;

use ndarray::Array1;
use ndarray::ArrayView1;

use crate::curves::check_pillar_lengths;
use crate::traits::RealExt;

/// Interpolation rule for survival probabilities between calibrated nodes.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HazardInterpolation {
  /// Linear interpolation on $\ln Q(t)$. Equivalent to piecewise-constant
  /// forward hazard between grid points and is the ISDA standard choice.
  #[default]
  PiecewiseConstantHazard,
  /// Linear interpolation on the survival probability $Q(t)$ itself.
  LinearSurvival,
}

impl Display for HazardInterpolation {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::PiecewiseConstantHazard => write!(f, "Piecewise-constant hazard"),
      Self::LinearSurvival => write!(f, "Linear survival"),
    }
  }
}

/// Single calibrated node of a survival curve.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct SurvivalPoint<T: RealExt> {
  /// Year fraction from the valuation date.
  pub time: T,
  /// Risk-neutral survival probability $Q(t)$.
  pub survival_probability: T,
}

impl<T: RealExt> SurvivalPoint<T> {
  /// Time is measured in years from the survival curve origin.
  pub const fn new(time: T, survival_probability: T) -> Self {
    Self {
      time,
      survival_probability,
    }
  }
}

#[track_caller]
fn check_time<T: RealExt>(time: T, previous: Option<T>) {
  assert!(
    time.is_finite(),
    "points must satisfy `p.time.is_finite()` for every p, got p.time = {time:?}"
  );
  assert!(
    time >= T::zero() && previous.is_none_or(|t| time > t),
    "times must be non-negative and strictly increasing, got previous = {previous:?}, time = {time:?}"
  );
}

/// Calibrated survival curve $Q(t)=\mathbb{P}(\tau>t)$.
#[derive(Debug, Clone)]
pub struct SurvivalCurve<T: RealExt> {
  /// Never empty: [`Self::new`] inserts the `(0, 1)` anchor if absent, so `points.first()` and
  /// `points.last()` always succeed.
  points: Vec<SurvivalPoint<T>>,
  method: HazardInterpolation,
}

impl<T: RealExt> SurvivalCurve<T> {
  /// Sorts nodes and inserts (0, 1). Panics on non-finite, negative or duplicate times,
  /// a wrong origin, or probabilities outside (0, 1] or increasing with time.
  pub fn new(mut points: Vec<SurvivalPoint<T>>, method: HazardInterpolation) -> Self {
    points.sort_by(|a, b| a.time.nan_last(&b.time));
    if points.is_empty() || points[0].time > T::zero() {
      points.insert(0, SurvivalPoint::new(T::zero(), T::one()));
    }
    let mut previous = None;
    for p in &points {
      check_time(p.time, previous);
      previous = Some(p.time);
    }
    Self::from_ordered(points, method)
  }

  fn from_ordered(points: Vec<SurvivalPoint<T>>, method: HazardInterpolation) -> Self {
    let origin = points[0].survival_probability;
    assert!(
      origin == T::one(),
      "survival at time zero must satisfy `Q(0) == 1`, got Q(0) = {origin:?}"
    );
    for pair in points.windows(2) {
      let (prev, q) = (pair[0].survival_probability, pair[1].survival_probability);
      assert!(
        q > T::zero() && q <= prev,
        "survival probabilities must satisfy `0 < Q(t) <= Q(previous)`, got Q(previous) = {prev:?}, Q(t) = {q:?}"
      );
    }
    Self { points, method }
  }

  fn from_pillars(
    times: ArrayView1<T>,
    values: ArrayView1<T>,
    name: &str,
    method: HazardInterpolation,
    mut survival: impl FnMut(T, T, T) -> T,
  ) -> Self {
    check_pillar_lengths(times.len(), values.len(), name);
    let mut points = Vec::with_capacity(times.len() + 1);
    if times[0] > T::zero() {
      points.push(SurvivalPoint::new(T::zero(), T::one()));
    }
    let mut previous = None;
    for (&t, &value) in times.iter().zip(values.iter()) {
      check_time(t, previous);
      let dt = t - previous.unwrap_or_else(T::zero);
      points.push(SurvivalPoint::new(t, survival(t, dt, value)));
      previous = Some(t);
    }
    Self::from_ordered(points, method)
  }

  /// Panics unless the arrays are nonempty and equally long, times strictly increase
  /// and the nodes satisfy [`Self::new`].
  pub fn from_survival_probs(
    times: ArrayView1<T>,
    survivals: ArrayView1<T>,
    method: HazardInterpolation,
  ) -> Self {
    Self::from_pillars(times, survivals, "survivals", method, |_, _, q| q)
  }

  /// Panics unless cumulative defaults are non-decreasing from zero in [0, 1) and the arrays
  /// satisfy [`Self::from_survival_probs`].
  pub fn from_default_probs(
    times: ArrayView1<T>,
    defaults: ArrayView1<T>,
    method: HazardInterpolation,
  ) -> Self {
    let mut previous = T::zero();
    Self::from_pillars(times, defaults, "defaults", method, |t, _, p| {
      // Subtraction from one can erase a small decrease or a wrong origin.
      assert!(
        p >= previous && p < T::one() && (t > T::zero() || p == T::zero()),
        "defaults must satisfy `P(0) == 0` and `P(previous) <= P(t) < 1`, got P(previous) = {previous:?}, P(t) = {p:?}"
      );
      previous = p;
      T::one() - p
    })
  }

  /// Each hazard applies up to its time. Panics on negative or non-finite rates or
  /// if the resulting pillars violate [`Self::from_survival_probs`].
  pub fn from_hazard_rates(
    times: ArrayView1<T>,
    hazards: ArrayView1<T>,
    method: HazardInterpolation,
  ) -> Self {
    let mut cum_log = T::zero();
    Self::from_pillars(times, hazards, "hazards", method, |_, dt, h| {
      assert!(
        h.is_finite() && h >= T::zero(),
        "hazards must satisfy `h.is_finite() && h >= T::zero()`, got h = {h:?}"
      );
      cum_log -= h * dt;
      cum_log.exp()
    })
  }

  pub(super) fn extend_flat(&mut self, time: T) {
    let last = self.points.last().unwrap();
    debug_assert!(time >= last.time && time.is_finite());
    self
      .points
      .push(SurvivalPoint::new(time, last.survival_probability));
  }

  pub(super) fn set_last_survival(&mut self, probability: T) {
    self.points.last_mut().unwrap().survival_probability = probability;
  }

  /// Number of calibrated points (including the anchor at `t=0`).
  pub fn len(&self) -> usize {
    self.points.len()
  }

  /// Whether the curve has no user-supplied nodes.
  pub fn is_empty(&self) -> bool {
    self.points.len() <= 1
  }

  /// Reference to the calibrated nodes.
  pub fn points(&self) -> &[SurvivalPoint<T>] {
    &self.points
  }

  /// Interpolation rule.
  pub fn method(&self) -> HazardInterpolation {
    self.method
  }

  /// Interpolated survival probability $Q(t)$.
  pub fn survival_probability(&self, t: T) -> T {
    if t <= T::zero() {
      return T::one();
    }

    // `new`'s `(0, 1)` anchor makes `last()` `Some`; `T::one()` only guards a broken invariant.
    let Some(last) = self.points.last() else {
      return T::one();
    };
    if t >= last.time {
      return extrapolate_flat_hazard(last.time, last.survival_probability, t);
    }

    let idx = self
      .points
      .partition_point(|p| p.time < t)
      .saturating_sub(1);
    let p0 = &self.points[idx];
    let p1 = &self.points[idx + 1];

    match self.method {
      HazardInterpolation::PiecewiseConstantHazard => {
        let ln0 = p0.survival_probability.ln();
        let ln1 = p1.survival_probability.ln();
        let w = (t - p0.time) / (p1.time - p0.time);
        (ln0 * (T::one() - w) + ln1 * w).exp()
      }
      HazardInterpolation::LinearSurvival => {
        let w = (t - p0.time) / (p1.time - p0.time);
        p0.survival_probability * (T::one() - w) + p1.survival_probability * w
      }
    }
  }

  /// Cumulative default probability $1-Q(t)$.
  pub fn default_probability(&self, t: T) -> T {
    T::one() - self.survival_probability(t)
  }

  /// Conditional default probability over $(t_1, t_2\]$.
  ///
  /// $$\mathbb{P}(t_1<\tau\le t_2\mid\tau>t_1)=1-\frac{Q(t_2)}{Q(t_1)}.$$
  pub fn conditional_default_probability(&self, t1: T, t2: T) -> T {
    if t2 <= t1 {
      return T::zero();
    }
    let q1 = self.survival_probability(t1);
    if q1 <= T::min_positive_val() {
      return T::zero();
    }
    T::one() - self.survival_probability(t2) / q1
  }

  /// Piecewise-constant forward hazard rate between `t1` and `t2`.
  pub fn forward_hazard(&self, t1: T, t2: T) -> T {
    if t2 <= t1 {
      return T::zero();
    }
    let q1 = self.survival_probability(t1);
    let q2 = self.survival_probability(t2);
    if q1 <= T::min_positive_val() || q2 <= T::min_positive_val() {
      return T::zero();
    }
    -(q2.ln() - q1.ln()) / (t2 - t1)
  }

  /// Flat-equivalent continuous hazard $-\ln Q(t)/t$.
  pub fn average_hazard(&self, t: T) -> T {
    if t <= T::zero() {
      return T::zero();
    }
    let q = self.survival_probability(t);
    if q <= T::min_positive_val() {
      return T::zero();
    }
    -q.ln() / t
  }

  /// Survival probabilities at the requested maturities.
  pub fn survival_probabilities(&self, maturities: ArrayView1<T>) -> Array1<T> {
    Array1::from_iter(maturities.iter().map(|&t| self.survival_probability(t)))
  }

  /// Default probabilities at the requested maturities.
  pub fn default_probabilities(&self, maturities: ArrayView1<T>) -> Array1<T> {
    Array1::from_iter(maturities.iter().map(|&t| self.default_probability(t)))
  }
}

/// Hazard rate curve is a thin view on a [`SurvivalCurve`] that exposes only
/// the forward/average hazard surface.
#[derive(Debug, Clone)]
pub struct HazardRateCurve<T: RealExt> {
  inner: SurvivalCurve<T>,
}

impl<T: RealExt> HazardRateCurve<T> {
  /// Wrap an existing survival curve.
  pub fn new(survival: SurvivalCurve<T>) -> Self {
    Self { inner: survival }
  }

  /// Build from parallel arrays of times and piecewise-constant hazards; panics as
  /// [`SurvivalCurve::from_hazard_rates`] does.
  pub fn from_hazard_rates(
    times: ArrayView1<T>,
    hazards: ArrayView1<T>,
    method: HazardInterpolation,
  ) -> Self {
    Self::new(SurvivalCurve::from_hazard_rates(times, hazards, method))
  }

  /// Underlying survival curve.
  pub fn survival_curve(&self) -> &SurvivalCurve<T> {
    &self.inner
  }

  /// Piecewise-constant forward hazard between `t1` and `t2`.
  pub fn forward_hazard(&self, t1: T, t2: T) -> T {
    self.inner.forward_hazard(t1, t2)
  }

  /// Flat-equivalent hazard $-\ln Q(t)/t$.
  pub fn average_hazard(&self, t: T) -> T {
    self.inner.average_hazard(t)
  }

  /// Survival probability at time `t`.
  pub fn survival_probability(&self, t: T) -> T {
    self.inner.survival_probability(t)
  }
}

/// Flat-hazard extrapolation beyond the last calibrated node.
fn extrapolate_flat_hazard<T: RealExt>(last_time: T, last_survival: T, t: T) -> T {
  if last_time <= T::zero() {
    return last_survival;
  }
  let h = -last_survival.ln() / last_time;
  (-h * t).exp()
}

#[cfg(test)]
mod tests {
  use std::panic::catch_unwind;

  use ndarray::array;

  use super::*;

  const METHOD: HazardInterpolation = HazardInterpolation::PiecewiseConstantHazard;

  #[test]
  fn survival_arrays_reject_invalid_grids_before_pairing_or_integrating() {
    for times in [
      array![],
      array![1.0],
      array![1.0, 2.0, 3.0],
      array![2.0, 1.0],
      array![1.0, 1.0],
      array![-1.0, 1.0],
      array![1.0, f64::NAN],
      array![1.0, f64::INFINITY],
    ] {
      let hazards = array![0.01, 0.10];
      let probs = array![0.99, 0.90];
      assert!(
        catch_unwind(|| SurvivalCurve::from_hazard_rates(times.view(), hazards.view(), METHOD))
          .is_err()
      );
      assert!(
        catch_unwind(|| SurvivalCurve::from_default_probs(times.view(), hazards.view(), METHOD))
          .is_err()
      );
      assert!(
        catch_unwind(|| SurvivalCurve::from_survival_probs(times.view(), probs.view(), METHOD))
          .is_err()
      );
    }
  }

  #[test]
  fn survival_nodes_start_at_one_and_never_rise() {
    for (time, q) in [
      (0.0, 0.8),
      (-1.0, 1.0),
      (1.0, 0.0),
      (1.0, 1.01),
      (1.0, f64::NAN),
    ] {
      assert!(
        catch_unwind(|| SurvivalCurve::new(vec![SurvivalPoint::new(time, q)], METHOD)).is_err()
      );
    }
    let times = array![1.0, 2.0];
    let probs = array![0.8, 0.9];
    assert!(
      catch_unwind(|| SurvivalCurve::from_survival_probs(times.view(), probs.view(), METHOD))
        .is_err()
    );
    for bad in [array![0.2, 0.1], array![-1e-20, 0.2], array![0.1, 1.0]] {
      assert!(
        catch_unwind(|| SurvivalCurve::from_default_probs(times.view(), bad.view(), METHOD))
          .is_err()
      );
    }
    for bad in [-1e-20, f64::NAN, f64::INFINITY] {
      assert!(
        catch_unwind(|| SurvivalCurve::from_hazard_rates(
          times.view(),
          array![bad, 0.1].view(),
          METHOD
        ))
        .is_err()
      );
    }
    let flat = SurvivalCurve::from_default_probs(times.view(), array![0.2, 0.2].view(), METHOD);
    assert_eq!(flat.points()[0].survival_probability, 1.0);
    assert_eq!(flat.conditional_default_probability(1.0, 2.0), 0.0);
  }
}
