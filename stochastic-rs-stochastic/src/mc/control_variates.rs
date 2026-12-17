//! Control variates: a payoff corrected by a control of known mean on the same normal draws.
//!
//! $$
//! W = Y + c^\*\bigl(V - \mathbb{E}\[V\]\bigr),\quad
//! c^\* = -\frac{\operatorname{Cov}(Y,V)}{\operatorname{Var}(V)}
//! $$
//!
//! Reference: Glasserman (2003), Springer, §4.1, DOI 10.1007/978-0-387-21617-1

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::McEstimate;
use super::estimate_from_samples;
use crate::linalg::kernels;
use crate::traits::FloatExt;

/// `payoff` corrected by a `control` of known mean `control_mean` on the same normals from `seed`;
/// `c*` comes from the same sample, an `O(1/n)` bias.
pub fn estimate<T, F, G, S>(
  n_paths: usize,
  dim: usize,
  payoff: F,
  control: G,
  control_mean: T,
  seed: &S,
) -> McEstimate<T>
where
  T: FloatExt,
  F: Fn(&Array1<T>) -> T,
  G: Fn(&Array1<T>) -> T,
  S: SeedExt,
{
  let mut ys = Array1::<T>::zeros(n_paths);
  let mut vs = Array1::<T>::zeros(n_paths);

  let mut normal = SimdNormal::<T>::new(T::zero(), T::one()).seeded(seed);
  let mut z = Array1::<T>::zeros(dim);
  for i in 0..n_paths {
    normal.fill_slice(z.as_slice_mut().expect("contiguous"));
    ys[i] = payoff(&z);
    vs[i] = control(&z);
  }

  let n = T::from_usize_(n_paths);
  let ys = ys.as_slice().expect("contiguous payoffs");
  let vs = vs.as_slice().expect("contiguous controls");
  // A rounded mean can give a constant control a spurious variance above the cutoff.
  if control_mean.is_finite()
    && vs
      .first()
      .is_some_and(|&first| first.is_finite() && vs[1..].iter().all(|&v| v == first))
  {
    return estimate_from_samples(ys.iter().copied());
  }
  let y_mean = kernels::sum(ys) / n;
  let v_mean = kernels::sum(vs) / n;

  // c* = −Cov(Y,V) / Var(V)
  let mut cov = T::zero();
  let mut var_v = T::zero();
  for i in 0..n_paths {
    let dy = ys[i] - y_mean;
    let dv = vs[i] - v_mean;
    cov += dy * dv;
    var_v += dv * dv;
  }
  cov = cov / n;
  var_v = var_v / n;

  let c_star = if var_v > T::from_f64_fast(1e-15) {
    -cov / var_v
  } else {
    T::zero()
  };

  estimate_from_samples(
    ys.iter()
      .zip(vs)
      .map(|(&y, &v)| y + c_star * (v - control_mean)),
  )
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  /// Use Z² (known mean = 1) as control variate for E[exp(Z)] = e^{1/2}.
  #[test]
  fn control_variate_reduces_variance() {
    let n = 50_000;
    let dim = 1;
    let payoff = |z: &Array1<f64>| z[0].exp();
    let control = |z: &Array1<f64>| z[0] * z[0];
    let control_mean = 1.0;

    let cv = estimate(
      n,
      dim,
      payoff,
      control,
      control_mean,
      &Deterministic::new(3),
    );
    let expected = (0.5_f64).exp();

    assert!(
      (cv.mean - expected).abs() < 3.0 * cv.std_err + 0.02,
      "CV mean {:.4} far from expected {expected:.4}",
      cv.mean
    );
  }

  fn check_control<T: FloatExt>() {
    let f = T::from_f64_fast;
    for scale in [0.0, 1e-9, 1e-6, 0.7] {
      let center = f(0.25);
      let a = Deterministic::new(87);
      let b = a.clone();
      let payoff = |z: &Array1<T>| z[0].max(T::zero()) + z[2];
      let control = |z: &Array1<T>| center + f(scale) * z[0];
      let n = 1031;
      let actual = estimate(n, 3, payoff, control, center, &a);
      let mut normal = SimdNormal::new(T::zero(), T::one()).seeded(&b);
      let mut ys = Array1::zeros(n);
      let mut vs = Array1::zeros(n);
      for (y, v) in ys.iter_mut().zip(&mut vs) {
        let z = normal.sample_n(3);
        *y = payoff(&z);
        *v = control(&z);
      }
      let count = T::from_usize_(n);
      let my = ys.sum() / count;
      let mv = vs.sum() / count;
      let mut cov = T::zero();
      let mut var = T::zero();
      for (&y, &v) in ys.iter().zip(&vs) {
        cov += (y - my) * (v - mv);
        var += (v - mv) * (v - mv);
      }
      let c = if var / count > f(1e-15) {
        -(cov / count) / (var / count)
      } else {
        T::zero()
      };
      vs.mapv_inplace(|v| v - center);
      kernels::axpy(c, vs.as_slice().unwrap(), ys.as_slice_mut().unwrap());
      assert_eq!(actual, estimate_from_samples(ys));
      assert_eq!(a.next_seed(), b.next_seed());
    }
  }

  #[test]
  fn adjusted_estimates_match_stored_samples_near_the_variance_cutoff() {
    check_control::<f32>();
    check_control::<f64>();
  }

  #[test]
  fn a_constant_sample_disables_the_control_even_when_the_rounded_mean_drifts() {
    let n = 16_387;
    let seed = Deterministic::new(73);
    let mut normal = SimdNormal::new(0.0_f32, 1.0).seeded(&seed.clone());
    let plain = estimate_from_samples((0..n).map(|_| normal.sample_n(1)[0].max(0.0)));
    // A rare event may be absent from the sample even though its control has a different mean.
    let actual = estimate(n, 1, |z: &Array1<f32>| z[0].max(0.0), |_| 0.1, 0.2, &seed);
    assert_eq!(actual, plain);
  }
}
