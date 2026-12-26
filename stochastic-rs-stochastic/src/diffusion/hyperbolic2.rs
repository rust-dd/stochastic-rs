//! The hyperbolic diffusion: constant volatility, a bounded pull to `mu` and a skew `beta`.
//!
//! $$
//! dX_t=\frac{\sigma^2}{2}
//! \left(\beta-\frac{\gamma(X_t-\mu)}{\sqrt{\delta^2+(X_t-\mu)^2}}\right)dt+\sigma\\,dW_t
//! $$
//!
//! For `γ > |β|` and `δ > 0` its invariant law is hyperbolic, `∝ exp(−γ√(δ² + (x−μ)²) + β(x−μ))`.
//!
//! Reference: Bibby & Sørensen (2003), DOI 10.1016/B978-044450896-6.50008-X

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

/// Hyperbolic diffusion with an adjustable center and skew.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Hyperbolic2<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Skew β, the constant term inside the bracket `β − γ(X_t−μ)/√(δ²+(X_t−μ)²)`.
  pub beta: T,
  /// Steepness γ of the restoring term inside the same bracket, the source's `α`.
  pub gamma: T,
  /// Curvature parameter δ > 0 of the hyperbolic restoring term near
  /// `X_t = μ`.
  pub delta: T,
  /// Location μ, where the restoring term vanishes — not a drift rate.
  pub mu: T,
  /// Diffusion scale σ multiplying `dW_t` (also rescales the drift bracket
  /// by `σ²/2`).
  pub sigma: T,
  /// Number of points sampled along the generalized-hyperbolic path.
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

impl<T: FloatExt, S: SeedExt> Hyperbolic2<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, `delta > 0`, `delta * delta > 0`,
  /// `gamma > |beta|`, and every parameter is finite.
  pub fn new(
    beta: T,
    gamma: T,
    delta: T,
    mu: T,
    sigma: T,
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    assert!(
      beta.is_finite(),
      "beta must satisfy `beta.is_finite()`, got beta = {beta:?}"
    );
    assert!(
      gamma.is_finite(),
      "gamma must satisfy `gamma.is_finite()`, got gamma = {gamma:?}"
    );
    assert!(
      delta.is_finite(),
      "delta must satisfy `delta.is_finite()`, got delta = {delta:?}"
    );
    assert!(
      mu.is_finite(),
      "mu must satisfy `mu.is_finite()`, got mu = {mu:?}"
    );
    assert!(
      sigma.is_finite(),
      "sigma must satisfy `sigma.is_finite()`, got sigma = {sigma:?}"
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
    assert!(
      delta > T::zero(),
      "delta must satisfy `delta > T::zero()`, got delta = {delta:?}"
    );
    assert!(
      delta * delta > T::zero(),
      "delta must satisfy `delta * delta > T::zero()`, got delta = {delta:?}"
    );
    assert!(
      gamma > beta.abs(),
      "gamma must satisfy `gamma > beta.abs()`, got gamma = {gamma:?}, beta = {beta:?}"
    );
    Self {
      backend: Cpu,
      beta,
      gamma,
      delta,
      mu,
      sigma,
      n,
      x0,
      t,
      seed,
    }
  }
}

/// The Euler engine's view of the hyperbolic diffusion. The drift's leading
/// `½σ²` is folded here rather than recomputed on every step.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Hyperbolic2<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::HyperbolicDiffusion {
      beta: self.beta,
      gamma: self.gamma,
      delta: self.delta,
      mu: self.mu,
      sigma: self.sigma,
      half_var: T::from_f64_fast(0.5) * self.sigma * self.sigma,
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

backend_switch!([T: FloatExt, S: SeedExt] Hyperbolic2<T, S> { beta, gamma, delta, mu, sigma, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Hyperbolic2<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for Hyperbolic2<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = Hyperbolic2Sampler<T>
  where
    Self: 's;

  fn sampler(&self) -> Hyperbolic2Sampler<T> {
    let n_increments = self.n.saturating_sub(1).max(1);
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(n_increments);
    Hyperbolic2Sampler {
      n: self.n,
      x0: self.x0.unwrap_or(T::zero()),
      dt,
      beta: self.beta,
      gamma: self.gamma,
      delta: self.delta,
      mu: self.mu,
      sigma: self.sigma,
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

/// Reusable [`Hyperbolic2`] sampling state.
#[doc(hidden)]
#[derive(Debug)]
pub struct Hyperbolic2Sampler<T: FloatExt> {
  n: usize,
  x0: T,
  dt: T,
  beta: T,
  gamma: T,
  delta: T,
  mu: T,
  sigma: T,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> Hyperbolic2Sampler<T> {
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
      let r = (self.delta * self.delta + (prev - self.mu) * (prev - self.mu)).sqrt();
      let half = T::from_f64_fast(0.5);
      let drift = half * self.sigma * self.sigma * (self.beta - self.gamma * (prev - self.mu) / r);
      let next = prev + drift * self.dt + self.sigma * *z;
      *z = next;
      prev = next;
    }
  }
}

impl<T: FloatExt> crate::traits::Sealed for Hyperbolic2Sampler<T> {}

impl<T: FloatExt> PathSampler<T> for Hyperbolic2Sampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("Hyperbolic2 output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyHyperbolic2, Hyperbolic2, "Hyperbolic2",
  sig: (beta, gamma, delta, mu, sigma, n, x0=None, t=None, seed=None, dtype=None),
  params: (beta: f64, gamma: f64, delta: f64, mu: f64, sigma: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  /// Bibby & Sørensen's MaPhySto report, eq. (4.5): the restoring term `γ(X − μ)/√(δ² + (X − μ)²)`
  /// is zero at `X = μ`, so with `β = 0` the first step from `μ` is the noise alone for any `γ`.
  #[test]
  fn the_restoring_term_vanishes_at_mu() {
    let first = |gamma: f64| {
      Hyperbolic2::new(
        0.0,
        gamma,
        1.0,
        2.0,
        0.5,
        9,
        Some(2.0),
        None,
        Deterministic::new(3),
      )
      .sample()[1]
    };
    assert_eq!(first(0.5), first(5.0));
  }

  /// With `δ = 0` the restoring term is `0/0` at `x = μ`, where a path from `x0 = mu` starts.
  #[test]
  #[should_panic(expected = "delta must satisfy `delta > T::zero()`, got delta = 0.0")]
  fn new_refuses_a_zero_delta() {
    let _ = Hyperbolic2::<f64>::new(0.0, 1.0, 0.0, 0.0, 0.2, 24, Some(0.0), None, Unseeded);
  }

  /// A positive `δ` whose square underflows to zero leaves the restoring term `0/0` at `x = μ`.
  #[test]
  #[should_panic(expected = "delta must satisfy `delta * delta > T::zero()`, got delta = 1e-200")]
  fn new_refuses_a_delta_whose_square_underflows() {
    let _ = Hyperbolic2::<f64>::new(0.0, 1.0, 1e-200, 0.0, 0.2, 24, Some(0.0), None, Unseeded);
  }

  /// The hyperbolic law's density is integrable only for `γ > |β|`; here `γ = |β|`, `β < 0`.
  #[test]
  #[should_panic(
    expected = "gamma must satisfy `gamma > beta.abs()`, got gamma = 0.5, beta = -0.5"
  )]
  fn new_refuses_a_gamma_at_most_the_skew() {
    let _ = Hyperbolic2::<f64>::new(-0.5, 0.5, 1.0, 0.0, 0.2, 24, None, None, Unseeded);
  }

  /// With `β = 0` the invariant hyperbolic law is symmetric about `μ`, the long-run mean.
  #[test]
  fn the_symmetric_law_is_centred_on_mu() {
    let path = Hyperbolic2::new(
      0.0,
      2.0,
      1.0,
      2.0,
      1.0,
      200_001,
      Some(2.0),
      Some(2000.0),
      Deterministic::new(5),
    )
    .sample();
    let mean = path.sum() / path.len() as f64;
    assert!((mean - 2.0).abs() < 0.25, "long-run mean {mean}");
  }
}
