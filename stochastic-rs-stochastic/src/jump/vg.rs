//! Variance gamma: a Brownian motion on a gamma clock, `mu` its drift per unit of that clock.
//!
//! $$
//! X_t=\theta G_t+\sigma W_{G_t},\quad G_t\sim\Gamma(\nu^{-1}t,\nu)
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::gamma::SimdGamma;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Brownian motion with drift evaluated on a gamma clock.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Vg<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Drift θ in subordinated time (the module display's θ, multiplying the gamma increment
  /// `G_t`): a skewness parameter, not a mean-reversion level, which a Lévy process lacks.
  pub mu: T,
  /// Diffusion scale σ of `√(G_t) W_{G_t}`, the Brownian component riding the gamma time change.
  pub sigma: T,
  /// Variance rate ν of the gamma subordinator `G_t ~ Gamma(t/ν, ν)`: the kurtosis of the
  /// increments, not a vol-of-vol, since there is no separate volatility process.
  pub nu: T,
  /// Number of points sampled along the VG path.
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

/// No cache: `sampler()` builds its gamma subordinator and Gaussian source from `self` each call.
impl<T: FloatExt, S: SeedExt> Vg<T, S> {
  /// Panics unless `nu > 0`, `n >= 2`, a given `t` is positive and finite, and every parameter is
  /// finite.
  pub fn new(mu: T, sigma: T, nu: T, n: usize, x0: Option<T>, t: Option<T>, seed: S) -> Self {
    Self::check_mu(mu);
    Self::check_sigma(sigma);
    Self::check_nu(nu);
    check_n(n);
    Self::check_x0(x0);
    check_t(t);
    Self {
      backend: Cpu,
      mu,
      sigma,
      nu,
      n,
      x0,
      t,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Vg<T, S, B> {
  fn check_mu(mu: T) {
    require!(mu.is_finite(), mu);
  }

  fn check_sigma(sigma: T) {
    require!(sigma.is_finite(), sigma);
  }

  fn check_nu(nu: T) {
    require!(nu.is_finite(), nu);
    require!(nu > T::zero(), nu);
  }

  fn check_x0(x0: Option<T>) {
    require!(x0.is_none_or(|v| v.is_finite()), x0);
  }

  /// Replace `mu`; panics unless `mu` is finite.
  pub fn with_mu(mut self, mu: T) -> Self {
    Self::check_mu(mu);
    self.mu = mu;
    self
  }

  /// Replace `sigma`; panics unless `sigma` is finite.
  pub fn with_sigma(mut self, sigma: T) -> Self {
    Self::check_sigma(sigma);
    self.sigma = sigma;
    self
  }

  /// Replace `nu`; panics unless `nu > 0` and `nu` is finite.
  pub fn with_nu(mut self, nu: T) -> Self {
    Self::check_nu(nu);
    self.nu = nu;
    self
  }

  /// Replace `x0`; panics unless `x0` is finite.
  pub fn with_x0(mut self, x0: Option<T>) -> Self {
    Self::check_x0(x0);
    self.x0 = x0;
    self
  }

  /// Replace `n`, the grid points along the path; panics unless `n >= 2`.
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self
  }

  /// Replace the simulation horizon `t`; panics unless `t`, when given, is positive and finite.
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self
  }

  /// Seed both the gamma clock and the Brownian increments for subsequent paths.
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

/// μ=0.0, σ=0.2, ν=0.15, x₀=0, t=1, n=252 — a textbook Vg parameterization.
impl<T: FloatExt> Default for Vg<T, Unseeded> {
  fn default() -> Self {
    Self::new(
      T::zero(),
      T::from_f64_fast(0.2),
      T::from_f64_fast(0.15),
      252,
      Some(T::zero()),
      Some(T::one()),
      Unseeded,
    )
  }
}

impl<T: FloatExt, S: SeedExt, B> Vg<T, S, B> {
  #[inline]
  fn dt(&self) -> T {
    self.t.unwrap_or(T::one()) / T::from_usize_(self.n.saturating_sub(1).max(1))
  }
}

/// The Euler engine's view of the variance gamma process.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Vg<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::VarianceGamma {
      mu: self.mu,
      sigma: self.sigma,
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

  fn time_step(&self) -> T {
    self.dt()
  }

  /// The gamma clock: shape `dt/ν` at scale `ν`.
  fn gamma_draws(&self) -> Option<crate::euler::GammaDraws<T>> {
    let dt = self.dt();
    Some(crate::euler::GammaDraws {
      first: (dt / self.nu, self.nu, T::zero()),
      second: None,
    })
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

backend_switch!([T: FloatExt, S: SeedExt] Vg<T, S> { mu, sigma, nu, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Vg<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Vg<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = VgSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> VgSampler<T> {
    // The gamma subordinator, then the normal source are derived from `self.seed`, an order the
    // pinned streams depend on; reuse advances both for independent paths.
    let dt = self.dt();
    VgSampler {
      n: self.n,
      mu: self.mu,
      sigma: self.sigma,
      x0: self.x0.unwrap_or(T::zero()),
      gammas: Array1::zeros(0),
      gamma: SimdGamma::<T>::new(dt / self.nu, self.nu).seeded(&self.seed),
      normal: SimdNormal::<T>::new(T::zero(), T::one()).seeded(&self.seed),
    }
  }

  /// Through the Euler engine: a device draws the increment in its kernel, the host runs this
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

/// Reusable [`Vg`] sampling state: owns the gamma subordinator and the
/// Gaussian source so a Monte-Carlo loop pays their setup once.
#[doc(hidden)]
#[derive(Debug)]
pub struct VgSampler<T: FloatExt> {
  n: usize,
  mu: T,
  sigma: T,
  x0: T,
  gammas: Array1<T>,
  gamma: Seeded<SimdGamma<T>>,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> VgSampler<T> {
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    out[0] = self.x0;
    if out.len() == 1 {
      return;
    }

    if self.gammas.len() != out.len() - 1 {
      self.gammas = Array1::zeros(out.len() - 1);
    }
    let gammas = self.gammas.as_slice_mut().unwrap();
    self.gamma.fill_slice(gammas);
    self.normal.fill_slice(&mut out[1..]);

    let mut prev = self.x0;
    for (x, &g) in out[1..].iter_mut().zip(gammas.iter()) {
      *x = prev + self.mu * g + self.sigma * g.sqrt() * *x;
      prev = *x;
    }
  }
}

impl<T: FloatExt> crate::traits::Sealed for VgSampler<T> {}

impl<T: FloatExt> PathSampler<T> for VgSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    self.fill_path(out.as_slice_mut().expect("Vg output must be contiguous"));
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyVg, Vg, "Vg",
  sig: (mu, sigma, nu, n, x0=None, t=None, seed=None, dtype=None),
  params: (mu: f64, sigma: f64, nu: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  #[test]
  fn repeated_increments_use_the_same_two_bulk_streams() {
    let seed = Deterministic::new(33);
    let model = Vg::new(-0.2_f64, 0.4, 0.125, 18, Some(1.5), None, seed.clone());
    let mut sampler = model.sampler();
    let mut gamma = SimdGamma::new(model.dt() / model.nu, model.nu).seeded(&seed);
    let mut normal = SimdNormal::new(0.0, 1.0).seeded(&seed);
    let mut out = Array1::zeros(18);
    for _ in 0..5 {
      let clock = gamma.sample_n(17);
      let z = normal.sample_n(17);
      sampler.sample_into(&mut out);
      assert_eq!(out[0], 1.5);
      for i in 0..17 {
        assert_eq!(
          out[i + 1],
          out[i] + model.mu * clock[i] + model.sigma * clock[i].sqrt() * z[i]
        );
      }
    }
  }
}
