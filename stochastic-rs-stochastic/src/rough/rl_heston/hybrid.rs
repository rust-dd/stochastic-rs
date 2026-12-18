//! Hybrid rough Heston lift matching the newest cell’s joint moments and averaging older cells.
//! Reference: Bennedsen et al. (2017), §3.1, DOI 10.1007/s00780-017-0335-5
//! Reference: Bayer & Breneis (2023), §2.1, DOI 10.1080/14697688.2022.2139193

use gauss_quad::GaussLegendre;
use ndarray::Array1;
use stochastic_rs_distributions::special::gamma;
use stochastic_rs_distributions::special::ln_norm_cdf;

use crate::rough::RlKernel;
use crate::traits::FloatExt;

#[derive(Clone, Debug)]
pub(super) struct HybridLift<T: FloatExt> {
  pub(super) grid: (T, usize, Option<T>, Option<usize>),
  pub(super) dt: T,
  pub(super) mean: T,
  pub(super) bridge: T,
  pub(super) correlation: T,
  pub(super) decay: Array1<T>,
  pub(super) weight: Array1<T>,
}

impl<T: FloatExt> HybridLift<T> {
  pub(super) fn new(hurst: T, n: usize, t: Option<T>, degree: Option<usize>) -> Self {
    crate::precondition::check_n(n);
    crate::precondition::check_t(t);
    require!(hurst > T::zero() && hurst < T::from_f64_fast(0.5), hurst);
    let grid = (hurst, n, t, degree);
    let degree = degree.unwrap_or_else(|| RlKernel::<T>::default_degree(n));
    require!(
      degree > 0 && degree <= RlKernel::<T>::MAX_STABLE_DEGREE,
      degree
    );
    let steps = n - 1;
    let dt = t.unwrap_or(T::one()) / T::from_usize_(steps);
    let h = hurst.to_f64().unwrap();
    let alpha = h + 0.5;
    let beta = 0.5 - h;
    let scale = dt.to_f64().unwrap().powf(-beta);
    let mean = scale / gamma(alpha + 1.0);
    let mut decay = Array1::zeros(degree);
    let mut weight = Array1::zeros(degree);
    let density = scale * (std::f64::consts::PI * beta).sin() / std::f64::consts::PI;
    // In z = x Δt the first history cell spans ages [1,2], with mean e⁻ᶻ(1−e⁻ᶻ)/z.
    let factor = |z: f64, mass| {
      let e = (-z).exp();
      (e, density * mass * e * -(-z).exp_m1() / z)
    };

    // Lump the slow rates at their z^(β−1) barycentre. A one-factor rule has no slow pole.
    let lo = if degree == 2 { 1.0 } else { 0.01 } / steps as f64;
    let (slow, mass) = if degree > 1 {
      let (e, w) = factor(lo * beta / (1.0 + beta), lo.powf(beta) / beta);
      decay[0] = T::from_f64_fast(e);
      weight[0] = T::from_f64_fast(w);
      (e, w)
    } else {
      (0.0, 0.0)
    };
    if degree <= 2 {
      // One remaining exponential can match the first two history cells exactly.
      let first = mean * (2.0_f64.powf(alpha) - 1.0) - mass;
      let second = mean * (3.0_f64.powf(alpha) - 2.0_f64.powf(alpha)) - slow * mass;
      if first > 0.0 {
        decay[degree - 1] = T::from_f64_fast((second / first).clamp(0.0, 1.0));
        weight[degree - 1] = T::from_f64_fast(first);
      }
    } else {
      // Gauss–Legendre in log z resolves all lags. Beyond 24 the decay is below 4e−11.
      let half = 0.5 * (24.0 / lo).ln();
      let rule = GaussLegendre::new((degree - 1).try_into().unwrap());
      for (i, &(node, w)) in rule.iter().enumerate() {
        let z = lo * ((node + 1.0) * half).exp();
        let (e, weight_i) = factor(z, w * half * z.powf(beta));
        decay[i + 1] = T::from_f64_fast(e);
        weight[i + 1] = T::from_f64_fast(weight_i);
      }
    }
    Self {
      grid,
      dt,
      mean: T::from_f64_fast(mean),
      // The normalized cell projects on ΔW with correlation √(2H)/α and on a bridge with β/α.
      bridge: T::from_f64_fast(beta / alpha),
      correlation: T::from_f64_fast((2.0 * h).sqrt() / alpha),
      decay,
      weight,
    }
  }

  pub(super) fn state(&self) -> Array1<T> {
    Array1::zeros(self.weight.len())
  }

  #[inline]
  pub(super) fn history(&self, state: &mut [T], increment: T) -> T {
    let mut sum = T::zero();
    let weights = self.weight.as_slice().expect("contiguous");
    let decays = self.decay.as_slice().expect("contiguous");
    for ((value, &weight), &decay) in state.iter_mut().zip(weights).zip(decays) {
      *value = decay * *value + increment;
      sum += weight * *value;
    }
    sum
  }
}

/// A nonnegative draw matching both moments and the change to its standardized innovation.
/// Reference: Andersen (2008), §3.2, DOI 10.21314/JCF.2008.189
#[inline]
pub(super) fn qe<T: FloatExt>(mean: T, sd: T, z: T) -> (T, T) {
  if mean <= T::zero() || sd == T::zero() {
    return (mean.max_or_nan(T::zero()), T::zero());
  }
  let one = T::one();
  let two = one + one;
  let ratio = sd / mean;
  let psi = ratio * ratio;
  if psi <= T::from_f64_fast(1.5) {
    // The standardized square is bZ + a(Z²−1). Rationalizing a avoids cancellation as ν → 0.
    let a = ratio / (two * (one + (one - psi / two).sqrt()));
    let b = (one - two * a * a).sqrt();
    let delta = a * (z * z - one) + (b - one) * z;
    ((mean + sd * (z + delta)).max_or_nan(T::zero()), delta)
  } else {
    let mass = two / (one + psi);
    let log_tail = T::from_f64_fast(ln_norm_cdf(-z.to_f64().unwrap()));
    let log_mass = mass.ln();
    let v = if log_tail < log_mass {
      mean / mass * (log_mass - log_tail)
    } else {
      T::zero()
    };
    (v, (v - mean) / sd - z)
  }
}
