//! What a device launch of [`Svcgmy`] takes: family 115's constants and its two-slot state.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;

use super::Svcgmy;
use super::clock_constant;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for Svcgmy<T, S, B>
{
  /// The host's constants folded once: the arrival bound's rate at unit
  /// variance, the drift per unit variance, and the CIR step's `2c` and decay.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let two = T::from_usize_(2);
    let ek = (-self.kappa * self.dt()).exp();
    let c = clock_constant(self.kappa, self.zeta, self.dt());
    crate::euler::EulerSpec::StochasticVolatilityCgmy {
      rate0: self.unit_rate(),
      inv_alpha: T::one() / self.alpha,
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
      bcoef: self.compensator(),
      twoc: two * c,
      ek,
      rho: self.rho,
    }
  }

  /// The jump part starts at `x0 − ρ v0`, so the reported log-price starts
  /// at `x0`; the variance at `v0`.
  fn initial_state(&self) -> [T; 4] {
    [
      self.x0.unwrap_or(T::zero()) - self.rho * self.v0,
      self.v0,
      T::zero(),
      T::zero(),
    ]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t_max()
  }

  fn time_step(&self) -> T {
    self.dt()
  }

  /// The central χ²(df − 1) of the exact CIR step, a gamma of shape `(df − 1) / 2` and scale two;
  /// none at exactly one degree of freedom, where the step is the shifted normal's square alone.
  fn gamma_draws(&self) -> Option<crate::euler::GammaDraws<T>> {
    let df = self.degrees_of_freedom();
    (df > T::one()).then(|| crate::euler::GammaDraws {
      first: (
        (df - T::one()) / T::from_usize_(2),
        T::from_usize_(2),
        T::zero(),
      ),
      second: None,
    })
  }

  /// One term per series index, as many as the host draws.
  fn series_terms(&self) -> Option<u32> {
    Some(self.j as u32)
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}
