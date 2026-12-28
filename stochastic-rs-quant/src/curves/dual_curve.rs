//! A tenor's pseudo-discount curve `P_x` bootstrapped against an exogenous OIS curve `D`: `P_x`
//! projects forwards, `D` discounts. The swap pillar is a root on the curve holding it.
//!
//! $$
//! F_x(t_{i-1}, t_i) = \frac{1}{\delta_i}\left(\frac{P_x(t_{i-1})}{P_x(t_i)} - 1\right),\qquad
//! S \sum_j \delta_j D(t_j) = \sum_i D(t_i)\left(\frac{P_x(t_{i-1})}{P_x(t_i)} - 1\right)
//! $$
//!
//! Reference: Ametrano & Bianchetti (2013), SSRN 2219548, §4–5
//! Reference: Bianchetti (2010), "Two Curves, One Price", Risk 23(8), 66–72

use ndarray::Array1;

use super::bootstrap::Place;
use super::bootstrap::trial_node;
use super::discount_curve::DiscountCurve;
use super::interpolation::Trial;
use super::types::CurvePoint;
use super::types::InterpolationMethod;
use crate::QuantError;
use crate::traits::RealExt;

/// The pseudo-discount factor at the swap's maturity that sets its value on `discount` to zero, at
/// `place`, or that value for `Place::Miss`; `Optimizer` when no root is found.
pub(super) fn swap_node<T: RealExt>(
  place: Place<'_, T>,
  rate: T,
  (fixed_times, fixed_accruals): (&[T], &[T]),
  (start, float_times): (T, &[T]),
  discount: &DiscountCurve<T>,
  method: InterpolationMethod,
  index: usize,
) -> Result<T, QuantError> {
  let maturity = fixed_times.last().copied().unwrap_or_else(T::nan);
  let swap = DiscountedSwap::new(
    rate,
    (fixed_times, fixed_accruals),
    (start, float_times),
    discount,
  );
  let miss = |curve: &Trial<'_, T>| swap.residual(curve);
  let (mut trial, slot, guess) = match place {
    Place::Next(points) => {
      let (time, previous) = points
        .last()
        .map_or((T::zero(), T::one()), |p| (p.time, p.discount_factor));
      // The forecast curve's forward over the gap taken as the discount curve's.
      let carried = previous * discount.discount_factor(maturity) / discount.discount_factor(time);
      let guess = if carried.is_finite() && carried > T::zero() {
        carried
      } else {
        previous
      };
      let node = CurvePoint {
        time: maturity,
        discount_factor: guess,
      };
      let trial = points.iter().copied().chain([node]).collect::<Vec<_>>();
      (trial, points.len(), guess)
    }
    Place::At(curve, slot) => (curve.to_vec(), slot, curve[slot].discount_factor),
    Place::Miss(curve, _) => return Ok(miss(curve)),
  };
  let residual = |p: T| {
    trial[slot].discount_factor = p;
    (miss(&Trial::new(&trial, method)), None)
  };
  trial_node(guess, residual).ok_or_else(|| QuantError::Optimizer {
    what: "bootstrap",
    reason: format!(
      "no pseudo-discount factor brackets swap quote {index}: it is inconsistent with the earlier pillars"
    ),
  })
}

/// The discount curve is fixed throughout a forecast-curve solve, including Newton bumps.
pub(super) struct DiscountedSwap<'a, T> {
  start: T,
  float_times: &'a [T],
  discounts: Array1<T>,
  fixed_pv: T,
}

impl<'a, T: RealExt> DiscountedSwap<'a, T> {
  pub(super) fn new(
    rate: T,
    (fixed_times, fixed_accruals): (&[T], &[T]),
    (start, float_times): (T, &'a [T]),
    discount: &DiscountCurve<T>,
  ) -> Self {
    let annuity = fixed_times
      .iter()
      .zip(fixed_accruals)
      .fold(T::zero(), |sum, (&t, &accrual)| {
        sum + accrual * discount.discount_factor(t)
      });
    let discounts = Array1::from_iter(float_times.iter().map(|&t| discount.discount_factor(t)));
    Self {
      start,
      float_times,
      discounts,
      fixed_pv: rate * annuity,
    }
  }

  pub(super) fn residual(&self, curve: &Trial<'_, T>) -> T {
    let mut pv = T::zero();
    let mut prev_p = curve.discount_factor(self.start);
    for (&t, &d) in self.float_times.iter().zip(&self.discounts) {
      let p = curve.discount_factor(t);
      pv += d * (prev_p / p - T::one());
      prev_p = p;
    }
    pv - self.fixed_pv
  }
}

#[cfg(test)]
mod tests;
