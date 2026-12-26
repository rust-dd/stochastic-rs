//! Chan–Karolyi–Longstaff–Sanders: a linear drift and a free diffusion exponent `theta4`.
//!
//! $$
//! dX_t=(\theta_1+\theta_2 X_t)\\,dt+\theta_3 X_t^{\theta_4}\\,dW_t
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

/// Mean-reverting short rate with a free diffusion exponent.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Ckls<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Drift intercept parameter.
  pub theta1: T,
  /// Drift slope parameter.
  pub theta2: T,
  /// Diffusion scale parameter.
  pub theta3: T,
  /// Diffusion elasticity parameter.
  pub theta4: T,
  /// Number of points sampled along the CKLS path.
  pub n: usize,
  /// Initial value; `None` starts at zero.
  pub x0: Option<T>,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> Ckls<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(
    theta1: T,
    theta2: T,
    theta3: T,
    theta4: T,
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
    assert!(
      theta4.is_finite(),
      "theta4 must satisfy `theta4.is_finite()`, got theta4 = {theta4:?}"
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
      theta4,
      n,
      x0,
      t,
      seed,
    }
  }
}

/// The Euler engine's view of CKLS: four parameters, one declaration, and
/// every backend serves it.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Ckls<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::Ckls {
      theta1: self.theta1,
      theta2: self.theta2,
      theta3: self.theta3,
      theta4: self.theta4,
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

backend_switch!([T: FloatExt, S: SeedExt] Ckls<T, S> { theta1, theta2, theta3, theta4, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Ckls<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Ckls<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = CklsSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> CklsSampler<T> {
    let n_increments = self.n.saturating_sub(1).max(1);
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(n_increments);
    CklsSampler {
      n: self.n,
      x0: self.x0.unwrap_or(T::zero()),
      dt,
      theta1: self.theta1,
      theta2: self.theta2,
      theta3: self.theta3,
      theta4: self.theta4,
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

/// Reusable [`Ckls`] sampling state.
#[doc(hidden)]
#[derive(Debug)]
pub struct CklsSampler<T: FloatExt> {
  n: usize,
  x0: T,
  dt: T,
  theta1: T,
  theta2: T,
  theta3: T,
  theta4: T,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> CklsSampler<T> {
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
      let next = prev
        + (self.theta1 + self.theta2 * prev) * self.dt
        + self.theta3 * prev.abs().powf(self.theta4) * *z;
      *z = next;
      prev = next;
    }
  }
}

impl<T: FloatExt> crate::traits::Sealed for CklsSampler<T> {}

impl<T: FloatExt> PathSampler<T> for CklsSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out.as_slice_mut().expect("Ckls output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyCkls, Ckls, "Ckls",
  sig: (theta1, theta2, theta3, theta4, n, x0=None, t=None, seed=None, dtype=None),
  params: (theta1: f64, theta2: f64, theta3: f64, theta4: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);
