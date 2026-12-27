//! Ornstein–Uhlenbeck: `theta` is the reversion speed, `mu` the level and `sigma` the noise scale.
//!
//! $$
//! dX_t=\theta(\mu-X_t)\\,dt+\sigma\\,dW_t
//! $$
//!
//! `interest::vasicek::Vasicek` holds an `Ou` (`a` = `theta`, `b` = `mu`): one recursion for both.
//!
//! Reference: Uhlenbeck & Ornstein (1930), Phys. Rev. 36(5), 823–841, DOI 10.1103/PhysRev.36.823

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::device::DeviceError;
use crate::euler::EulerBackend;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;
use crate::traits::process::TerminalSampler;
use crate::traits::process::batched_terminals;
use crate::traits::process::normal_terminals;
use crate::traits::process::terminal_estimate;
use crate::traits::process::terminal_tail;

/// Ornstein–Uhlenbeck process reverting to μ at speed θ.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Ou<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Mean-reversion speed θ in `dX = θ(μ − X) dt + σ dW`, which
  /// [`Vasicek::theta`](crate::interest::vasicek::Vasicek::theta) calls `a`.
  pub theta: T,
  /// Long-run level μ that `X` reverts to, which
  /// [`Vasicek::mu`](crate::interest::vasicek::Vasicek::mu) calls `b`.
  pub mu: T,
  /// Diffusion scale σ multiplying `dW_t` (σ in the SDE).
  pub sigma: T,
  /// Number of points sampled along the OU path.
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

/// Every field has a `with_*` setter (`Ou::default().with_theta(3.0).with_sigma(0.3)`); nothing
/// is cached, since `sampler()` builds its Gaussian stream from `self` on every call.
impl<T: FloatExt, S: SeedExt> Ou<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(theta: T, mu: T, sigma: T, n: usize, x0: Option<T>, t: Option<T>, seed: S) -> Self {
    Self::check_theta(theta);
    Self::check_mu(mu);
    Self::check_sigma(sigma);
    check_n(n);
    Self::check_x0(x0);
    check_t(t);
    Self {
      theta,
      mu,
      sigma,
      n,
      x0,
      t,
      seed,
      backend: Cpu,
    }
  }

  /// Terminal Euler values of `m` paths in `sample_map` order, on the same grid and seed stream.
  pub fn sample_terminal(&self, m: usize) -> Array1<T> {
    batched_terminals(self, m, |path| path[self.n - 1])
  }

  /// Mean and standard error of `payoff` on [`sample_terminal`](Self::sample_terminal) draws.
  pub fn estimate_terminal(
    &self,
    m: usize,
    payoff: impl Fn(T) -> T + Sync,
  ) -> crate::mc::McEstimate<T> {
    terminal_estimate(self, m, payoff)
  }
}

impl<T: FloatExt, S: SeedExt, B> Ou<T, S, B> {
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

  /// Replace `theta`; panics unless `theta` is finite.
  pub fn with_theta(mut self, theta: T) -> Self {
    Self::check_theta(theta);
    self.theta = theta;
    self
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

  /// Replace the seed strategy's value.
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

/// θ=2.0, μ=0.0, σ=0.2, x₀=0, a textbook Ou; t=1, 252 points, a trading year of daily closes.
impl<T: FloatExt> Default for Ou<T, Unseeded> {
  fn default() -> Self {
    Self::new(
      T::from_f64_fast(2.0),
      T::zero(),
      T::from_f64_fast(0.2),
      252,
      Some(T::zero()),
      Some(T::one()),
      Unseeded,
    )
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Ou<T, S> { theta, mu, sigma, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: EulerBackend<T>> crate::traits::Sealed for Ou<T, S, B> {}

impl<T: FloatExt, S: SeedExt, B: EulerBackend<T>> ProcessExt<T> for Ou<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = OuSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> OuSampler<T> {
    let n_increments = self.n.saturating_sub(1).max(1);
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(n_increments);
    OuSampler {
      n: self.n,
      x0: self.x0.unwrap_or(T::zero()),
      mu: self.mu,
      drift_scale: self.theta * dt,
      diff_scale: self.sigma,
      normal: SimdNormal::<T>::new(T::zero(), dt.sqrt()).seeded(&self.seed),
    }
  }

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

  fn try_sample(&self) -> Result<Array1<T>, DeviceError> {
    self.backend.try_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array1<T>>, DeviceError> {
    self.backend.try_euler_paths(self, m)
  }
}

/// Reusable [`Ou`] sampling state: the mean-reversion scales and the owned Gaussian source. Also
/// all of [`Vasicek`](crate::interest::vasicek::Vasicek)'s sampler, an alias for this type.
#[doc(hidden)]
#[derive(Debug)]
pub struct OuSampler<T: FloatExt> {
  n: usize,
  x0: T,
  mu: T,
  drift_scale: T,
  diff_scale: T,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> OuSampler<T> {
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
      let next = prev + self.drift_scale * (self.mu - prev) + self.diff_scale * *z;
      *z = next;
      prev = next;
    }
  }
}

impl<T: FloatExt> TerminalSampler<T> for OuSampler<T> {
  fn visit_terminals(&mut self, len: usize, mut emit: impl FnMut(T)) {
    let drift = T::splat(self.drift_scale);
    let mu = T::splat(self.mu);
    let sigma = T::splat(self.diff_scale);
    let tail = normal_terminals(
      &mut self.normal,
      self.n - 1,
      len,
      self.x0,
      |x, z| x + drift * (mu - x) + sigma * z,
      &mut emit,
    );
    terminal_tail(self, tail, emit, |path| *path.last().unwrap());
  }
}

impl<T: FloatExt> crate::traits::Sealed for OuSampler<T> {}

impl<T: FloatExt> PathSampler<T> for OuSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out.as_slice_mut().expect("Ou output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyOu, Ou, "Ou",
  sig: (theta, mu, sigma, n, x0=None, t=None, seed=None, dtype=None),
  params: (theta: f64, mu: f64, sigma: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device, sample_terminal
);
