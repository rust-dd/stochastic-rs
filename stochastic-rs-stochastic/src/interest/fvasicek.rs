//! Fractional Vasicek: the fractional OU with the short rate as its state.
//!
//! $$
//! dr_t=a(b-r_t)dt+\sigma dB_t^H
//! $$
//!
//! Holds a [`Fou`] (`a` = `theta`, `b` = `mu`) and samples through it, on a child seed of its own.
//!
//! Reference: Vasicek (1977), J. Financ. Econ. 5(2), 177–188, DOI 10.1016/0304-405X(77)90016-2
//! Reference: Cheridito, Kawaguchi & Maejima (2003), EJP 8, paper 3, 1–14, DOI 10.1214/EJP.v8-125
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::diffusion::fou::Fou;
use crate::diffusion::fou::FouSampler;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Short rate driven by fractional Gaussian increments.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Fvasicek<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  seed: S,
  fou: Fou<T, S>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> Fvasicek<T, S> {
  /// Panics unless `0 <= hurst <= 1`, `n >= 2`, a given `t` is positive and finite, and every
  /// parameter is finite.
  pub fn new(
    hurst: T,
    theta: T,
    mu: T,
    sigma: T,
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    Self {
      backend: Cpu,
      fou: Fou::new(hurst, theta, mu, sigma, n, x0, t, seed.derive()),
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Fvasicek<T, S, B> {
  /// Hurst exponent of the fractional Gaussian increments.
  pub fn hurst(&self) -> T {
    self.fou.hurst()
  }

  /// Mean-reversion speed `a` of the short rate.
  pub fn theta(&self) -> T {
    self.fou.theta()
  }

  /// Long-run mean `b` of the short rate.
  pub fn mu(&self) -> T {
    self.fou.mu()
  }

  /// Diffusion scale of the fractional noise.
  pub fn sigma(&self) -> T {
    self.fou.sigma()
  }

  /// Number of points in the rate path.
  pub fn n(&self) -> usize {
    self.fou.n()
  }

  /// Initial short rate, with `None` starting at zero.
  pub fn x0(&self) -> Option<T> {
    self.fou.x0()
  }

  /// Simulation horizon, with `None` denoting one time unit.
  pub fn t(&self) -> Option<T> {
    self.fou.t()
  }

  /// The parent stream for device launches. To restart its host child in [`Self::fou`] too,
  /// use [`Self::with_seed`].
  pub fn seed(&self) -> &S {
    &self.seed
  }

  /// The fractional OU process that owns the increment spectrum and the host stream.
  pub fn fou(&self) -> &Fou<T, S> {
    &self.fou
  }

  /// Rebuilds the noise spectrum for the new exponent. Panics unless `0 <= hurst <= 1`.
  #[must_use]
  pub fn with_hurst(mut self, hurst: T) -> Self {
    self.fou = self.fou.with_hurst(hurst);
    self
  }

  /// Sets the mean-reversion speed. Panics unless finite.
  #[must_use]
  pub fn with_theta(mut self, theta: T) -> Self {
    self.fou = self.fou.with_theta(theta);
    self
  }

  /// Sets the long-run mean. Panics unless finite.
  #[must_use]
  pub fn with_mu(mut self, mu: T) -> Self {
    self.fou = self.fou.with_mu(mu);
    self
  }

  /// Sets the diffusion scale. Panics unless finite.
  #[must_use]
  pub fn with_sigma(mut self, sigma: T) -> Self {
    self.fou = self.fou.with_sigma(sigma);
    self
  }

  /// Rebuilds the noise spectrum for `n` grid points. Panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    self.fou = self.fou.with_points(n);
    self
  }

  /// Sets the initial rate. Panics if a supplied rate is non-finite.
  #[must_use]
  pub fn with_x0(mut self, x0: Option<T>) -> Self {
    self.fou = self.fou.with_x0(x0);
    self
  }

  /// Rebuilds the noise spectrum for the horizon. Panics unless a supplied `t` is finite and positive.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    self.fou = self.fou.with_horizon(t);
    self
  }

  /// Replaces the parent seed and derives the host stream once, as in [`Self::new`].
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.fou = self.fou.with_seed(seed.derive());
    self.seed = seed;
    self
  }
}

/// The Euler engine's view: the wrapped [`Fou`] under short-rate names, so the family, the state,
/// the grid and the increment pipeline all come from that process.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Fvasicek<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerCoefficients::euler_spec(&self.fou)
  }

  fn initial_value(&self) -> T {
    crate::euler::EulerCoefficients::initial_value(&self.fou)
  }

  fn grid_points(&self) -> usize {
    crate::euler::EulerCoefficients::grid_points(&self.fou)
  }

  fn horizon(&self) -> T {
    crate::euler::EulerCoefficients::horizon(&self.fou)
  }

  /// Not taken from the embedded `Fou`, whose seed is a child of this one: reading it here would
  /// give an `Fvasicek` the stream of the `Fou` it holds.
  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> Array1<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }

  /// The wrapped process owns the increment pipeline, so this defers to it
  /// rather than restating the spectrum, the offset and the horizon.
  fn fgn_spec(&self) -> Option<crate::euler::FgnSpec<'_, T>> {
    crate::euler::EulerCoefficients::fgn_spec(&self.fou)
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Fvasicek<T, S> { seed, fou } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Fvasicek<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for Fvasicek<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = FvasicekSampler<'s, T, S>
  where
    Self: 's;

  /// Owns the wrapped [`Fou`]'s sampler, built once; [`Fou::sample`] would derive a new basis on
  /// every path. Chunks are built in sequence, so each owns a distinct `FouSampler` basis.
  fn sampler(&self) -> FvasicekSampler<'_, T, S> {
    FvasicekSampler {
      fou: self.fou.sampler(),
    }
  }

  /// Through the Euler engine: a device runs the fractional increments and the recursion in one
  /// launch, the host runs the wrapped process's own sampler.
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

/// Reusable [`Fvasicek`] sampling state: owns the wrapped [`Fou`]'s sampler
/// (borrowed FFT plan, owned per-chunk seed), built once.
#[doc(hidden)]
#[derive(Debug)]
pub struct FvasicekSampler<'a, T: FloatExt, S: SeedExt> {
  fou: FouSampler<'a, T, S, Cpu>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for FvasicekSampler<'_, T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for FvasicekSampler<'_, T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    self.fou.sample_into(out);
  }

  fn sample(&mut self) -> Array1<T> {
    self.fou.sample()
  }
}

py_process_1d!(PyFVasicek, Fvasicek, "Fvasicek",
  sig: (hurst, theta, mu, sigma, n, x0=None, t=None, seed=None, dtype=None),
  params: (hurst: f64, theta: f64, mu: f64, sigma: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn sample_length_matches_n() {
    let v = Fvasicek::<f64>::new(0.7, 0.5, 0.04, 0.01, 64, Some(0.05), Some(1.0), Unseeded);
    let path = v.sample();
    assert_eq!(path.len(), 64);
  }
}
