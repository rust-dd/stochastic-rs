//! A logistic-type drift with a 3/2-power diffusion, in the three parameters `theta1..theta3`.
//!
//! $$
//! dX_t=X_t(\theta_1 - X_t(\theta_3^3 - \theta_1\theta_2))\\,dt+\theta_3 X_t^{3/2}\\,dW_t
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Logistic drift with diffusion proportional to the state raised to 3/2.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FellerRoot<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Coefficient θ₁ setting the linear part of the drift
  /// `X_t(θ_1 − X_t(θ_3³ − θ_1θ_2))`.
  pub theta1: T,
  /// Coefficient θ₂, entering the drift's quadratic term only through the
  /// combination `θ_3³ − θ_1θ_2`.
  pub theta2: T,
  /// Coefficient θ₃: sets the diffusion scale (`θ_3 X_t^{3/2}`) and,
  /// via `θ_3³`, also contributes to the drift's quadratic term.
  pub theta3: T,
  /// Number of points sampled along the Feller-root path.
  pub n: usize,
  /// Initial value; `None` starts at zero.
  pub x0: Option<T>,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// Seed strategy (compile-time: `Unseeded` or `Deterministic`).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> FellerRoot<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(
    theta1: T,
    theta2: T,
    theta3: T,
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    assert!(
      theta1.is_finite(),
      "theta1 must satisfy `theta1.is_finite()`, got theta1 = {theta1:?}"
    );
    assert!(
      theta2.is_finite(),
      "theta2 must satisfy `theta2.is_finite()`, got theta2 = {theta2:?}"
    );
    assert!(
      theta3.is_finite(),
      "theta3 must satisfy `theta3.is_finite()`, got theta3 = {theta3:?}"
    );
    assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");
    assert!(
      x0.is_none_or(|v| v.is_finite()),
      "x0 must satisfy `x0.is_none_or(|v| v.is_finite())`, got x0 = {x0:?}"
    );
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    Self {
      backend: Cpu,
      theta1,
      theta2,
      theta3,
      n,
      x0,
      t,
      seed,
    }
  }
}

/// The Euler engine's view. The drift's constant `θ₃³ − θ₁θ₂` depends on no state, so it is
/// folded here and travels as one parameter.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for FellerRoot<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::FellerRoot {
      theta1: self.theta1,
      decay: self.theta3.powi(3) - self.theta1 * self.theta2,
      theta3: self.theta3,
    }
  }

  fn initial_value(&self) -> T {
    self.x0.unwrap_or(T::zero())
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> Array1<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] FellerRoot<T, S> { theta1, theta2, theta3, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for FellerRoot<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for FellerRoot<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = FellerRootSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> FellerRootSampler<T> {
    let n_increments = self.n.saturating_sub(1).max(1);
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(n_increments);
    FellerRootSampler {
      n: self.n,
      x0: self.x0.unwrap_or(T::zero()),
      dt,
      theta1: self.theta1,
      theta2: self.theta2,
      theta3: self.theta3,
      normal: SimdNormal::<T>::new(T::zero(), dt.sqrt()).seeded(&self.seed),
    }
  }

  /// Through the Euler engine: a device runs the recursion in its kernel, the host runs this
  /// process's own sampler, chunked as `ProcessExt` chunks.
  fn sample(&self) -> Array1<T> {
    self.backend.euler_sample(self)
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array1<T>) -> R + Sync) -> Vec<R> {
    self.backend.euler_paths_map(self, m, f)
  }

  fn sample_map_view<R: Send>(
    &self,
    m: usize,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Vec<R> {
    self.backend.euler_paths_map_view(self, m, f)
  }

  fn sample_par(&self, m: usize) -> Vec<Array1<T>> {
    self.backend.euler_paths(self, m)
  }

  fn try_sample(&self) -> Result<Array1<T>, crate::device::DeviceError> {
    self.backend.try_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array1<T>>, crate::device::DeviceError> {
    self.backend.try_euler_paths(self, m)
  }
}

/// Reusable [`FellerRoot`] sampling state.
#[doc(hidden)]
#[derive(Debug)]
pub struct FellerRootSampler<T: FloatExt> {
  n: usize,
  x0: T,
  dt: T,
  theta1: T,
  theta2: T,
  theta3: T,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> FellerRootSampler<T> {
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    out[0] = self.x0;
    if out.len() == 1 {
      return;
    }
    let tail = &mut out[1..];
    self.normal.fill_slice(tail);
    let mut prev = self.x0;
    for z in tail.iter_mut() {
      let drift = prev * (self.theta1 - prev * (self.theta3.powi(3) - self.theta1 * self.theta2));
      let next = prev + drift * self.dt + self.theta3 * prev.abs().powf(T::from_f64_fast(1.5)) * *z;
      *z = next;
      prev = next;
    }
  }
}

impl<T: FloatExt> crate::traits::Sealed for FellerRootSampler<T> {}

impl<T: FloatExt> PathSampler<T> for FellerRootSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("FellerRoot output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyFellerRoot, FellerRoot, "FellerRoot",
  sig: (theta1, theta2, theta3, n, x0=None, t=None, seed=None, dtype=None),
  params: (theta1: f64, theta2: f64, theta3: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);
