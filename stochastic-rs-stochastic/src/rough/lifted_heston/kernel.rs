//! Geometric quadrature of the fractional kernel and its implicit Euler factors.
//! Reference: Abi Jaber (2019), eqs. (2.6), (3.3), (C.4), DOI 10.1080/14697688.2019.1615113

use ndarray::Array1;
use stochastic_rs_distributions::special::gamma;

use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;

/// Masses and mean reversions for the lifted Heston kernel. At H = ½ the kernel is constant.
/// Panics unless 0 < H ≤ ½, the factor count is positive and the finite ratio exceeds one.
pub fn geometric_factors<T: FloatExt>(
  hurst: T,
  factors: usize,
  ratio: T,
) -> (Array1<T>, Array1<T>) {
  require!(hurst > T::zero() && hurst <= T::from_f64_fast(0.5), hurst);
  require!(factors >= 1, factors);
  require!(ratio.is_finite() && ratio > T::one(), ratio);
  let h = hurst.to_f64().unwrap();
  if h == 0.5 {
    return (Array1::ones(1), Array1::zeros(1));
  }

  let ratio = ratio.to_f64().unwrap();
  let alpha = h + 0.5;
  let half = 0.5 * factors as f64;
  // Close to ½, adding ½ first rounds away significant bits of the exponent.
  let beta = if 1.0 - alpha < f64::EPSILON.sqrt() {
    0.5 - h
  } else {
    1.0 - alpha
  };
  // Thin cells lose their mass when the power rounds to one.
  let increment = |p: f64| {
    let log = p * ratio.ln();
    if log < f64::EPSILON.sqrt() {
      log.exp_m1()
    } else {
      ratio.powf(p) - 1.0
    }
  };
  let step = increment(beta);
  let norm = gamma(alpha) * gamma(2.0 - alpha);
  let weight = step * ratio.powf(-beta * (1.0 + half)) / norm;
  let prefactor = beta / (2.0 - alpha);
  let numerator = increment(2.0 - alpha);
  let rate = if numerator.is_finite() {
    prefactor * numerator / step
  } else {
    // r^(1+β) − 1 = r (r^β − 1) + (r − 1), even when the left side overflows.
    prefactor * ratio + prefactor * (ratio - 1.0) / step
  };
  let weights = Array1::from_shape_fn(factors, |i| {
    let mass = weight * ratio.powf(beta * (i + 1) as f64);
    T::from_f64_fast(if mass.is_finite() && mass > 0.0 {
      mass
    } else {
      step * ratio.powf(beta * (i as f64 - half)) / norm
    })
  });
  let rates = Array1::from_shape_fn(factors, |i| {
    T::from_f64_fast(rate * ratio.powf(i as f64 - half))
  });
  (weights, rates)
}

#[derive(Debug, Clone)]
pub(super) struct Grid<T> {
  pub(super) params: (T, usize, T, usize, Option<T>),
  pub(super) dt: T,
  pub(super) weights: Array1<T>,
  pub(super) decay: Array1<T>,
  pub(super) history: Array1<T>,
  pub(super) drift: Array1<T>,
  pub(super) integral: Array1<T>,
}

impl<T: FloatExt> Grid<T> {
  pub(super) fn new(hurst: T, factors: usize, ratio: T, n: usize, t: Option<T>) -> Self {
    check_n(n);
    check_t(t);
    let dt = t.unwrap_or(T::one()) / T::from_usize_(n - 1);
    require!(dt > T::zero(), dt);
    let (weights, rates) = geometric_factors(hurst, factors, ratio);
    require!(
      weights.iter().all(|w| w.is_finite() && *w > T::zero()),
      weights
    );
    require!(
      rates.iter().all(|x| x.is_finite() && *x >= T::zero()),
      rates
    );
    let decay = rates.mapv(|x| (T::one() + x * dt).recip());
    let history = &weights * &decay;
    let drift = decay.mapv(|d| d * dt);
    // The deterministic input integrates the exact exponentials, independently of the Euler decay.
    let integral = Array1::from_shape_fn(n, |i| {
      let time = T::from_usize_(i) * dt;
      weights
        .iter()
        .zip(&rates)
        .map(|(&w, &x)| {
          if x == T::zero() {
            w * time
          } else {
            w * -(-x * time).exp_m1() / x
          }
        })
        .sum()
    });
    Self {
      params: (hurst, factors, ratio, n, t),
      dt,
      weights,
      decay,
      history,
      drift,
      integral,
    }
  }
}
