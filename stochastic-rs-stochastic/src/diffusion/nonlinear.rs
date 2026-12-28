//! Euler–Maruyama stepping for short-rate models with the same nonlinear drift.
//!
//! Reference: Aït-Sahalia (1996), Rev. Financ. Stud. 9(2), 385–426, DOI 10.1093/rfs/9.2.385

use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;

pub(super) fn validate<T: FloatExt>(
  [am1, a0, a1, a2]: [T; 4],
  [b0, b1, b2, b3]: [T; 4],
  n: usize,
  x0: Option<T>,
  t: Option<T>,
) {
  require!(am1.is_finite(), am1);
  require!(a0.is_finite(), a0);
  require!(a1.is_finite(), a1);
  require!(a2.is_finite(), a2);
  require!(b0.is_finite(), b0);
  require!(b1.is_finite(), b1);
  require!(b2.is_finite(), b2);
  require!(b3.is_finite(), b3);
  check_n(n);
  require!(x0.is_none_or(|v| v.is_finite()), x0);
  check_t(t);
}

#[derive(Debug)]
pub(super) struct NonlinearPath<T: FloatExt> {
  pub(super) n: usize,
  x0: T,
  dt: T,
  drift: [T; 4],
  diffusion: [T; 4],
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> NonlinearPath<T> {
  pub(super) fn new(
    drift: [T; 4],
    diffusion: [T; 4],
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: &impl SeedExt,
  ) -> Self {
    let dt = t.unwrap_or(T::one()) / T::from_usize_(n.saturating_sub(1).max(1));
    Self {
      n,
      x0: x0.unwrap_or(T::zero()),
      dt,
      drift,
      diffusion,
      normal: SimdNormal::new(T::zero(), dt.sqrt()).seeded(seed),
    }
  }

  pub(super) fn fill_path(&mut self, out: &mut [T], transform: impl Fn(T) -> T) {
    let Some((first, tail)) = out.split_first_mut() else {
      return;
    };
    *first = self.x0;
    if tail.is_empty() {
      return;
    }
    let [am1, a0, a1, a2] = self.drift;
    let [b0, b1, b2, b3] = self.diffusion;
    self.normal.fill_slice(tail);
    let mut prev = self.x0;
    for z in tail {
      let safe_prev = if prev.abs() < T::from_f64_fast(1e-12) {
        T::from_f64_fast(1e-12)
      } else {
        prev
      };
      let drift = am1 / safe_prev + a0 + a1 * prev + a2 * prev * prev;
      let diff = transform(b0 + b1 * prev + b2 * prev.abs().powf(b3));
      prev = prev + drift * self.dt + diff * *z;
      *z = prev;
    }
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use crate::diffusion::ait_sahalia::AitSahalia;
  use crate::diffusion::nonlinear_sde::NonlinearSde;
  use crate::traits::PathSampler;
  use crate::traits::ProcessExt;

  #[test]
  fn signed_diffusion_and_square_root_use_the_same_noise() {
    let seed = || Deterministic::new(37);
    let rate = AitSahalia::<f64, _>::new(0., 0., 0., 0., -4., 0., 0., 1., 17, None, None, seed());
    let signed =
      NonlinearSde::<f64, _>::new(0., 0., 0., 0., -4., 0., 0., 1., 17, None, None, seed());
    let (mut rate, mut signed) = (rate.sampler(), signed.sampler());
    for _ in 0..2 {
      let path = rate.sample();
      assert!(path.iter().any(|&v| v != 0.));
      assert_eq!(signed.sample(), path * -2.);
    }
  }
}
