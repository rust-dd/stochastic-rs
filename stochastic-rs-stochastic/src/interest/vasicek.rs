//! Vasicek: the Ornstein–Uhlenbeck process with the short rate as its state.
//!
//! $$
//! dr_t=a(b-r_t)dt+\sigma dW_t
//! $$
//!
//! Holds an [`Ou`] (`a` = `theta`, `b` = `mu`) and samples through it, on a child seed of its own.
//!
//! Reference: Vasicek (1977), J. Financ. Econ. 5(2), 177–188, DOI 10.1016/0304-405X(77)90016-2
//! Reference: Uhlenbeck & Ornstein (1930), Phys. Rev. 36(5), 823–841, DOI 10.1103/PhysRev.36.823
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::diffusion::ou::Ou;
use crate::diffusion::ou::OuSampler;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Vasicek short rate on an [`Ou`]: [`theta`](Self::theta) is `a` and [`mu`](Self::mu) is `b`.
/// The constructor and setters keep the embedded [`Ou`] in sync with the short-rate inputs.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Vasicek<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  theta: T,
  mu: T,
  sigma: T,
  n: usize,
  x0: Option<T>,
  t: Option<T>,
  seed: S,
  ou: Ou<T, S>,
  backend: B,
}

/// Every field has a matching `with_*` builder setter, e.g.
/// `Vasicek::default().with_theta(1.0).with_sigma(0.05)`.
impl<T: FloatExt, S: SeedExt> Vasicek<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(theta: T, mu: T, sigma: T, n: usize, x0: Option<T>, t: Option<T>, seed: S) -> Self {
    Self::check_theta(theta);
    Self::check_mu(mu);
    Self::check_sigma(sigma);
    Self::check_x0(x0);
    check_t(t);
    Self {
      backend: Cpu,
      mu,
      sigma,
      theta,
      n,
      x0,
      t,
      ou: Ou::new(theta, mu, sigma, n, x0, t, seed.derive()),
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Vasicek<T, S, B> {
  parameter_getters! {
    /// Mean-reversion speed (`a` in the SDE). Controls how fast `r` is pulled
    /// back toward [`mu`](Self::mu).
    theta: T,

    /// Long-run mean level (`b` in the SDE). The value `r` reverts to as
    /// `t → ∞`.
    mu: T,

    /// Diffusion scale σ multiplying `dW_t` (`σ` in the SDE).
    sigma: T,

    /// Number of points sampled along the Vasicek path.
    n: usize,

    /// Initial value; `None` starts at zero.
    x0: Option<T>,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// The parent seed. Use [`Self::with_seed`] to restart it and the embedded OU stream.
    seed: &S,
  }

  fn check_theta(theta: T) {
    require!(theta.is_finite(), theta);
  }

  fn check_mu(mu: T) {
    require!(mu.is_finite(), mu);
  }

  fn check_sigma(sigma: T) {
    require!(sigma.is_finite(), sigma);
  }

  fn check_x0(x0: Option<T>) {
    require!(x0.is_none_or(|v| v.is_finite()), x0);
  }

  /// Rebuilds the embedded [`Ou`] from the mirrored fields and keeps its child seed: a second
  /// derive would make `new(a, ..).with_mu(b)` and `new(a, b, ..)` draw different paths.
  fn resync(mut self) -> Self {
    let ou_seed = self.ou.seed.clone();
    self.ou = Ou::new(
      self.theta, self.mu, self.sigma, self.n, self.x0, self.t, ou_seed,
    );
    self
  }

  /// Replace `theta`; panics unless `theta` is finite.
  pub fn with_theta(mut self, theta: T) -> Self {
    Self::check_theta(theta);
    self.theta = theta;
    self.resync()
  }

  /// Replace `mu`; panics unless `mu` is finite.
  pub fn with_mu(mut self, mu: T) -> Self {
    Self::check_mu(mu);
    self.mu = mu;
    self.resync()
  }

  /// Replace `sigma`; panics unless `sigma` is finite.
  pub fn with_sigma(mut self, sigma: T) -> Self {
    Self::check_sigma(sigma);
    self.sigma = sigma;
    self.resync()
  }

  /// Replace `x0`; panics unless `x0` is finite.
  pub fn with_x0(mut self, x0: Option<T>) -> Self {
    Self::check_x0(x0);
    self.x0 = x0;
    self.resync()
  }

  /// Replace `n`, the grid points along the path; panics unless `n >= 2`.
  pub fn with_points(mut self, n: usize) -> Self {
    self.n = n;
    self.resync()
  }

  /// Replace the simulation horizon `t`; panics unless `t`, when given, is positive and finite.
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.resync()
  }

  /// Replace the seed; re-derives the embedded `Ou`'s seed from the new one, in `new()`'s own
  /// order: derive first, then move `seed` into `self.seed`.
  pub fn with_seed(mut self, seed: S) -> Self {
    self.ou = Ou::new(
      self.theta,
      self.mu,
      self.sigma,
      self.n,
      self.x0,
      self.t,
      seed.derive(),
    );
    self.seed = seed;
    self
  }
}

/// a=3.0, b=0.03, σ=0.02, r₀=0.03, a textbook Vasicek; t=1, 252 points, a trading year of daily
/// closes.
impl<T: FloatExt> Default for Vasicek<T, Unseeded> {
  fn default() -> Self {
    Self::new(
      T::from_f64_fast(3.0),
      T::from_f64_fast(0.03),
      T::from_f64_fast(0.02),
      252,
      Some(T::from_f64_fast(0.03)),
      Some(T::one()),
      Unseeded,
    )
  }
}

/// Vasicek reaches every device through the family a Gaussian [`Ou`] declares: the embedded
/// process answers for the family, the state and the grid, so host and device describe one model.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Vasicek<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerCoefficients::euler_spec(&self.ou)
  }

  fn initial_value(&self) -> T {
    crate::euler::EulerCoefficients::initial_value(&self.ou)
  }

  fn grid_points(&self) -> usize {
    crate::euler::EulerCoefficients::grid_points(&self.ou)
  }

  fn horizon(&self) -> T {
    crate::euler::EulerCoefficients::horizon(&self.ou)
  }

  /// Not taken from the embedded `Ou`, whose seed is a child of this one: reading it here would
  /// give a `Vasicek` the stream of the `Ou` it holds.
  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> Array1<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Vasicek<T, S> { theta, mu, sigma, n, x0, t, seed, ou } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Vasicek<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Vasicek<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = VasicekSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> VasicekSampler<T> {
    self.ou.sampler()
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

/// Reusable [`Vasicek`] sampling state, which is [`OuSampler`] itself: the Vasicek path is the OU
/// path, so there is one recursion and no forwarding shell.
#[doc(hidden)]
pub type VasicekSampler<T> = OuSampler<T>;

py_process_1d!(PyVasicek, Vasicek, "Vasicek",
  sig: (theta, mu, sigma, n, x0=None, t=None, seed=None, dtype=None),
  params: (theta: f64, mu: f64, sigma: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  /// Both names run one recursion. The paths differ by the child seed, so the check inverts the
  /// Euler step: `(x[i] − x[i−1] − θ(μ − x[i−1])Δ) / (σ√Δ)` is standard normal only if all fit.
  #[test]
  fn both_names_run_the_same_recursion() {
    for (theta, mu, sigma, x0) in [
      (0.5_f64, 0.04, 0.01, 0.05),
      (2.0, 0.0, 0.3, -1.0),
      (0.1, 1.5, 0.02, 1.5),
    ] {
      const N: usize = 512;
      const M: usize = 64;
      let vasicek = Vasicek::<f64, _>::new(
        theta,
        mu,
        sigma,
        N,
        Some(x0),
        Some(1.0),
        Deterministic::new(7),
      );
      let ou = crate::diffusion::ou::Ou::<f64, _>::new(
        theta,
        mu,
        sigma,
        N,
        Some(x0),
        Some(1.0),
        Deterministic::new(7),
      );
      for (name, paths) in [("Vasicek", vasicek.sample_par(M)), ("Ou", ou.sample_par(M))] {
        let dt = 1.0 / (N - 1) as f64;
        let mut residuals = Vec::with_capacity(M * (N - 1));
        for path in &paths {
          assert_eq!(path[0], x0, "{name}: the path does not start at x0");
          for i in 1..path.len() {
            let drift = theta * (mu - path[i - 1]) * dt;
            residuals.push((path[i] - path[i - 1] - drift) / (sigma * dt.sqrt()));
          }
        }
        let n = residuals.len() as f64;
        let mean = residuals.iter().sum::<f64>() / n;
        let var = residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
        // Five standard errors of each estimate: 1/sqrt(n) for the mean of a
        // standard normal, sqrt(2/n) for its variance.
        assert!(
          mean.abs() < 5.0 / n.sqrt(),
          "{name} theta = {theta}, mu = {mu}: residual mean {mean}, not 0 — \
           the drift is not theta * (mu - x) * dt"
        );
        assert!(
          (var - 1.0).abs() < 5.0 * (2.0 / n).sqrt(),
          "{name} theta = {theta}, mu = {mu}: residual variance {var}, not 1 — \
           the diffusion is not sigma * sqrt(dt)"
        );
      }
    }
  }

  #[test]
  fn sample_length_matches_n() {
    let v = Vasicek::<f64>::new(0.5, 0.04, 0.01, 100, Some(0.05), Some(1.0), Unseeded);
    let path = v.sample();
    assert_eq!(path.len(), 100);
  }

  #[test]
  fn sample_starts_at_x0() {
    let x0 = 0.05;
    let v = Vasicek::<f64>::new(0.5, 0.04, 0.01, 100, Some(x0), Some(1.0), Unseeded);
    let path = v.sample();
    assert!((path[0] - x0).abs() < 1e-12);
  }
}
