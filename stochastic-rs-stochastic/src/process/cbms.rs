//! Two Brownian motions correlated by `rho`: the running sums of a correlated Gaussian pair.
//!
//! $$
//! dX_t=L\\,dW_t,\quad LL^\top=\Sigma
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::noise::cgns::Cgns;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Pair of Brownian paths built from correlated Gaussian increments.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Cbms<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  rho: T,
  n: usize,
  t: Option<T>,
  seed: S,
  cgns: Cgns<T>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> Cbms<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, `-1 <= rho <= 1`, and `rho` is
  /// finite.
  pub fn new(rho: T, n: usize, t: Option<T>, seed: S) -> Self {
    Self::check_rho(rho);
    check_n(n);
    check_t(t);

    Self {
      backend: Cpu,
      rho,
      n,
      t,
      seed,
      cgns: Cgns::new(rho, n - 1, t, Unseeded),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Cbms<T, S, B> {
  parameter_getters! {
    /// Instantaneous correlation between the two Brownian components.
    rho: T,

    /// Number of discrete time points in each path.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  fn check_rho(rho: T) {
    require!(rho.is_finite(), rho);
  }

  /// Rebuilds the paired noise. Panics unless `rho` is finite and in `[-1, 1]`.
  #[must_use]
  pub fn with_rho(mut self, rho: T) -> Self {
    Self::check_rho(rho);
    self.cgns = Cgns::new(rho, self.n - 1, self.t, Unseeded);
    self.rho = rho;
    self
  }

  /// Sets the number of grid points. Panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.cgns = Cgns::new(self.rho, self.n - 1, self.t, Unseeded);
    self
  }

  /// Sets the horizon. Panics if a supplied value is nonpositive or non-finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.cgns = Cgns::new(self.rho, self.n - 1, self.t, Unseeded);
    self
  }

  /// Replaces the sampling seed.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

/// The Euler engine's view: the shocks are drawn independently and correlated in the step, as
/// the correlated-noise source does on the host.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for Cbms<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::CorrelatedBrownian { rho: self.rho }
  }

  fn initial_state(&self) -> [T; 4] {
    [T::zero(); 4]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The correlated-noise source divides the horizon by the number of points,
  /// not by the number of steps, so the device steps by that same amount.
  fn time_step(&self) -> T {
    self.cgns.dt()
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

backend_switch!([T: FloatExt, S: SeedExt] Cbms<T, S> { rho, n, t, seed, cgns } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Cbms<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Cbms<T, S, B> {
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = CbmsSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> CbmsSampler<T, S> {
    CbmsSampler {
      n: self.n,
      cgns: self.cgns,
      seed: self.seed.derive(),
    }
  }

  /// Through the Euler engine: a device steps every component in its kernel, the host runs this
  /// process's own sampler, chunked as `ProcessExt` chunks.
  fn sample(&self) -> [Array1<T>; 2] {
    self.backend.system_sample(self)
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&[Array1<T>; 2]) -> R + Sync) -> Vec<R> {
    self.backend.system_paths_map(self, m, f)
  }

  fn sample_par(&self, m: usize) -> Vec<[Array1<T>; 2]> {
    self.backend.system_paths(self, m)
  }

  fn try_sample(&self) -> Result<[Array1<T>; 2], crate::device::DeviceError> {
    self.backend.try_system_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<[Array1<T>; 2]>, crate::device::DeviceError> {
    self.backend.try_system_paths(self, m)
  }
}

/// Reusable [`Cbms`] sampling state: owns the correlated-Gaussian generator and
/// the seed source so a Monte-Carlo loop reuses both output buffers.
#[doc(hidden)]
#[derive(Debug)]
pub struct CbmsSampler<T: FloatExt, S: SeedExt> {
  n: usize,
  cgns: Cgns<T>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> CbmsSampler<T, S> {
  fn fill_paths(&mut self, bm1: &mut [T], bm2: &mut [T]) {
    if self.n == 0 {
      return;
    }
    let [cgn1, cgn2] = &self.cgns.sample_impl(&self.seed);
    bm1[0] = T::zero();
    bm2[0] = T::zero();
    for i in 1..self.n {
      bm1[i] = bm1[i - 1] + cgn1[i - 1];
      bm2[i] = bm2[i - 1] + cgn2[i - 1];
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for CbmsSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for CbmsSampler<T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [bm1, bm2] = out;
    self.fill_paths(
      bm1.as_slice_mut().expect("Cbms output must be contiguous"),
      bm2.as_slice_mut().expect("Cbms output must be contiguous"),
    );
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    let mut bm1 = Array1::<T>::zeros(self.n);
    let mut bm2 = Array1::<T>::zeros(self.n);
    self.fill_paths(
      bm1.as_slice_mut().expect("contiguous"),
      bm2.as_slice_mut().expect("contiguous"),
    );
    [bm1, bm2]
  }
}

py_process_2x1d!(PyCbms, Cbms, "Cbms",
  sig: (rho, n, t=None, seed=None, dtype=None),
  params: (rho: f64, n: usize, t: Option<f64>),
  device
);
