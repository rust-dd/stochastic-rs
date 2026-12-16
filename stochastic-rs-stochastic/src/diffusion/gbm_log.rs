//! GBM stepped by its exact log-increment, which keeps `S_t > 0`.
//!
//! $$
//! \ln(S_{t+dt}/S_t) = (\mu - \tfrac12\sigma^2)\\,dt + \sigma\sqrt{dt}\\,Z,
//! \quad Z\sim\mathcal{N}(0,1)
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
use crate::params::Drift;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;
use crate::traits::process::TerminalSampler;
use crate::traits::process::terminal_chunks;
use crate::traits::process::terminal_estimate;

/// Geometric Brownian motion stepped in log space to preserve positivity.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GbmLog<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// The price's drift: `μ`, a cost of carry, or the rate pair.
  pub drift: Drift<T>,
  /// Volatility
  pub sigma: T,
  /// Number of points sampled along the log-Euler GBM path.
  pub n: usize,
  /// Initial spot.
  pub s0: T,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> GbmLog<T, S> {
  /// Panics unless a given `t` is positive and finite, `n >= 2`, `sigma >= 0`, `s0 > 0`, and every
  /// parameter is finite.
  pub fn new(drift: Drift<T>, sigma: T, n: usize, s0: T, t: Option<T>, seed: S) -> Self {
    drift.assert_finite();
    assert!(
      sigma.is_finite(),
      "sigma must satisfy `sigma.is_finite()`, got sigma = {sigma:?}"
    );
    assert!(
      s0.is_finite(),
      "s0 must satisfy `s0.is_finite()`, got s0 = {s0:?}"
    );
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");
    assert!(
      sigma >= T::zero(),
      "sigma must satisfy `sigma >= T::zero()`, got sigma = {sigma:?}"
    );
    assert!(
      s0 > T::zero(),
      "s0 must satisfy `s0 > T::zero()`, got s0 = {s0:?}"
    );
    Self {
      backend: Cpu,
      drift,
      sigma,
      n,
      s0,
      t,
      seed,
    }
  }

  /// Stepwise terminals in `sample_map` order, including its rounding and normal stream.
  pub fn sample_terminal(&self, m: usize) -> Array1<T> {
    terminal_chunks(self, m)
  }

  /// Mean and standard error of a payoff on the stepwise terminals.
  pub fn estimate_terminal(
    &self,
    m: usize,
    payoff: impl Fn(T) -> T + Sync,
  ) -> crate::mc::McEstimate<T> {
    terminal_estimate(self, m, payoff)
  }

  /// Exact lognormal terminals from one bulk stream, one normal per path. This ignores the grid
  /// and consumes a different stream from [`sample_terminal`](Self::sample_terminal).
  pub fn sample_terminal_exact(&self, m: usize) -> Array1<T> {
    if m == 0 {
      return Array1::zeros(0);
    }
    let t = self.t.unwrap_or(T::one());
    let drift = (self.drift.rate() - T::from_f64_fast(0.5) * self.sigma * self.sigma) * t;
    let mut normal = SimdNormal::new(T::zero(), t.sqrt()).seeded(&self.seed);
    array1_from_fill(m, |out| {
      normal.fill_slice(out);
      for z in out {
        *z = self.s0 * (drift + self.sigma * *z).exp();
      }
    })
  }
}

impl<T: FloatExt, S: SeedExt, B> GbmLog<T, S, B> {
  /// Replace `drift`; panics unless its rate is finite.
  pub fn with_drift(mut self, drift: Drift<T>) -> Self {
    drift.assert_finite();
    self.drift = drift;
    self
  }

  #[inline]
  fn dt(&self) -> T {
    self.t.unwrap_or(T::one()) / T::from_usize_(self.n - 1)
  }
}

/// The Euler engine's view of log-stepped GBM: the log drift per step is
/// formed here, so the kernel multiplies by one exponential and no literal.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for GbmLog<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let n_increments = self.n.saturating_sub(1).max(1);
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(n_increments);
    let half = T::from_f64_fast(0.5);
    crate::euler::EulerSpec::LogGeometric {
      drift_ln: (self.drift.rate() - half * self.sigma * self.sigma) * dt,
      sigma: self.sigma,
    }
  }

  fn initial_value(&self) -> T {
    self.s0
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

backend_switch!([T: FloatExt, S: SeedExt] GbmLog<T, S> { drift, sigma, n, s0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for GbmLog<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for GbmLog<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = GbmLogSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> GbmLogSampler<T> {
    let dt = self.dt();
    let drift = self.drift.rate();
    let half = T::from_f64_fast(0.5);
    let drift_ln = (drift - half * self.sigma * self.sigma) * dt;
    GbmLogSampler {
      n: self.n,
      s0: self.s0,
      sigma: self.sigma,
      drift_ln,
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

/// Reusable [`GbmLog`] sampling state: precomputed log-drift and the owned
/// Gaussian source.
#[doc(hidden)]
#[derive(Debug)]
pub struct GbmLogSampler<T: FloatExt> {
  n: usize,
  s0: T,
  sigma: T,
  drift_ln: T,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt> GbmLogSampler<T> {
  /// Fill a contiguous path, including a row borrowed from a pricing matrix.
  #[doc(hidden)]
  pub fn fill_path(&mut self, out: &mut [T]) {
    assert_eq!(out.len(), self.n, "output must have n points");
    if out.is_empty() {
      return;
    }
    assert!(
      self.s0 > T::zero(),
      "s0 must satisfy `s0 > T::zero()`, got s0 = {:?}",
      self.s0
    );
    out[0] = self.s0;
    if out.len() == 1 {
      return;
    }
    let tail = &mut out[1..];
    self.normal.fill_slice(tail);
    let mut prev = self.s0;
    for z in tail.iter_mut() {
      let log_inc = self.drift_ln + self.sigma * *z;
      let next = prev * log_inc.exp();
      *z = next;
      prev = next;
    }
  }
}

impl<T: FloatExt> TerminalSampler<T> for GbmLogSampler<T> {
  fn visit_terminals(&mut self, len: usize, mut emit: impl FnMut(T)) {
    let mut draws = Array1::zeros(self.n - 1);
    let z = draws.as_slice_mut().unwrap();
    for _ in 0..len {
      self.normal.fill_slice(z);
      let mut s = self.s0;
      for &dw in z.iter() {
        s = s * (self.drift_ln + self.sigma * dw).exp();
      }
      emit(s);
    }
  }
}

impl<T: FloatExt> crate::traits::Sealed for GbmLogSampler<T> {}

impl<T: FloatExt> PathSampler<T> for GbmLogSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("GbmLog output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  #[test]
  fn exact_and_stepwise_streams_price_the_same_european_call() {
    use crate::mc::Welford;

    let model = |n| {
      GbmLog::new(
        Drift::Mu(0.05_f64),
        0.2,
        n,
        100.0,
        None,
        Deterministic::new(73),
      )
    };
    let m = 65_536;
    let exact = model(65).sample_terminal_exact(m);
    let stepwise = model(65).sample_terminal(m);
    assert_eq!(exact, model(2).sample_terminal_exact(m));
    assert_ne!(exact, stepwise);
    // Black–Scholes at S = K = 100, r = 5%, σ = 20%, T = 1.
    for draws in [exact, stepwise] {
      let mut call = Welford::default();
      call.extend(
        draws
          .into_iter()
          .map(|s| (-0.05_f64).exp() * (s - 100.0).max(0.0)),
      );
      assert!((call.mean() - 10.450583572185565).abs() < 5.0 * call.std_err());
    }
    let empty = model(65);
    assert!(empty.sample_terminal_exact(0).is_empty());
    assert_eq!(empty.sample(), model(65).sample());
  }

  #[test]
  fn the_three_drift_forms_agree_on_the_rate() {
    let rate = |d: Drift<f64>| {
      GbmLog::<f64, Deterministic>::new(d, 0.2, 64, 1.0, Some(1.0), Deterministic::new(1)).sample()
        [63]
    };
    assert_eq!(rate(Drift::Mu(0.5)), rate(Drift::CostOfCarry(0.5)));
    assert_eq!(
      rate(Drift::Mu(0.5)),
      rate(Drift::Rates { r: 0.75, r_f: 0.25 })
    );
    assert_ne!(rate(Drift::Mu(0.5)), rate(Drift::Mu(0.25)));
  }

  #[test]
  fn price_stays_positive() {
    let p = GbmLog::new(Drift::Mu(0.05_f64), 0.2, 1000, 100.0, Some(1.0), Unseeded);
    let s = p.sample();
    assert!(s.iter().all(|x| *x > 0.0));
  }
}

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
#[doc(hidden)]
pub use python::PyGbmLog;
