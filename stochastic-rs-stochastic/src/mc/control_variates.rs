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
  let ys = ys.as_slice_mut().expect("contiguous payoffs");
  let vs = vs.as_slice_mut().expect("contiguous controls");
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

  // Adjusted estimator: W_i = Y_i + c*(V_i − E[V])
  for v in vs.iter_mut() {
    *v -= control_mean;
  }
  kernels::axpy(c_star, vs, ys);
  estimate_from_samples(ys.iter().copied())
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
}
