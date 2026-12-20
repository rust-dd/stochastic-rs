//! Lifted Heston paths driven by one variance innovation shared across all factors.
//!
//! $$
//! V_t=g_0(t)+\sum_i c_i U^i_t,\quad
//! g_0(t)=v_0+\kappa\theta\sum_i c_i\int_0^t e^{-x_i s}\\,ds
//! $$
//! $$
//! U^i_{k+1}=\frac{U^i_k-\kappa V_k\Delta t+\nu\sqrt{V_k^+}\Delta W_k}{1+x_i\Delta t}
//! $$
//!
//! Reference: Abi Jaber (2019), eqs. (2.6), (C.3)–(C.4), DOI 10.1080/14697688.2019.1615113

use std::borrow::Cow;

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use self::kernel::Grid;
pub use self::kernel::geometric_factors;
use crate::device::Cpu;
use crate::euler::EulerBackend;
use crate::euler::EulerSpec;
use crate::euler::EulerSystem;
use crate::euler::LiftSpec;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;
use crate::traits::Sealed;

mod kernel;

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
#[doc(hidden)]
pub use python::PyLiftedHeston;

/// Log-Euler spot and signed variance. A negative step has zero diffusion and retains its drift.
#[derive(Clone, Debug)]
pub struct LiftedHeston<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// At H = ½ a single constant kernel recovers the classical Heston variance equation.
  pub hurst: T,
  /// Initial spot, strictly positive.
  pub s0: T,
  /// Initial variance.
  pub v0: T,
  /// Mean-reversion speed.
  pub kappa: T,
  /// Long-run variance level.
  pub theta: T,
  /// Volatility of volatility.
  pub nu: T,
  /// Spot and variance shock correlation.
  pub rho: T,
  /// Annual spot drift, typically the short rate less the dividend yield.
  pub mu: T,
  /// Grid size including both endpoints.
  pub n: usize,
  /// Horizon in years, defaulting to one.
  pub t: Option<T>,
  /// Number of cells in the geometric partition of the kernel measure.
  pub factors: usize,
  /// Ratio between adjacent cell boundaries.
  pub ratio: T,
  /// Source of the common variance shock and its independent orthogonal complement.
  pub seed: S,
  /// Host by default, or a device selected with [`on`](Self::on).
  pub backend: B,
  grid: Grid<T>,
}

impl<T: FloatExt, S: SeedExt> LiftedHeston<T, S> {
  /// Panics unless finite, 0 < H ≤ ½, s₀ > 0, v₀, κ, θ, ν ≥ 0, |ρ| ≤ 1 and n ≥ 2. The horizon
  /// must be positive, the ratio above one and the geometric grid nonempty and representable.
  #[must_use]
  pub fn new(
    hurst: T,
    s0: T,
    v0: T,
    kappa: T,
    theta: T,
    nu: T,
    rho: T,
    mu: T,
    n: usize,
    t: Option<T>,
    factors: usize,
    ratio: T,
    seed: S,
  ) -> Self {
    Self::check_s0(s0);
    Self::check_v0(v0);
    Self::check_kappa(kappa);
    Self::check_theta(theta);
    Self::check_nu(nu);
    Self::check_rho(rho);
    Self::check_mu(mu);
    let grid = Grid::new(hurst, factors, ratio, n, t);
    Self {
      hurst,
      s0,
      v0,
      kappa,
      theta,
      nu,
      rho,
      mu,
      n,
      t,
      factors,
      ratio,
      seed,
      backend: Cpu,
      grid,
    }
  }
}

impl<T: FloatExt> Default for LiftedHeston<T> {
  fn default() -> Self {
    let v = T::from_f64_fast(0.04);
    Self::new(
      T::from_f64_fast(0.1),
      T::from_f64_fast(100.0),
      v,
      T::one(),
      v,
      T::from_f64_fast(0.3),
      T::from_f64_fast(-0.7),
      T::zero(),
      252,
      None,
      20,
      T::from_f64_fast(2.5),
      Unseeded,
    )
  }
}

impl<T: FloatExt, S: SeedExt, B> LiftedHeston<T, S, B> {
  fn current(&self) -> bool {
    self.grid.params == (self.hurst, self.factors, self.ratio, self.n, self.t)
  }

  fn build_grid(&self) -> Grid<T> {
    Grid::new(self.hurst, self.factors, self.ratio, self.n, self.t)
  }

  fn check_s0(s0: T) {
    require!(s0.is_finite(), s0);
    require!(s0 > T::zero(), s0);
  }

  /// Panics unless `s0` is finite and positive.
  #[must_use]
  pub fn with_s0(mut self, s0: T) -> Self {
    Self::check_s0(s0);
    self.s0 = s0;
    self
  }

  fn check_v0(v0: T) {
    require!(v0.is_finite(), v0);
    require!(v0 >= T::zero(), v0);
  }

  /// Panics unless `v0` is finite and nonnegative.
  #[must_use]
  pub fn with_v0(mut self, v0: T) -> Self {
    Self::check_v0(v0);
    self.v0 = v0;
    self
  }

  fn check_kappa(kappa: T) {
    require!(kappa.is_finite(), kappa);
    require!(kappa >= T::zero(), kappa);
  }

  /// Panics unless `kappa` is finite and nonnegative.
  #[must_use]
  pub fn with_kappa(mut self, kappa: T) -> Self {
    Self::check_kappa(kappa);
    self.kappa = kappa;
    self
  }

  fn check_theta(theta: T) {
    require!(theta.is_finite(), theta);
    require!(theta >= T::zero(), theta);
  }

  /// Panics unless `theta` is finite and nonnegative.
  #[must_use]
  pub fn with_theta(mut self, theta: T) -> Self {
    Self::check_theta(theta);
    self.theta = theta;
    self
  }

  fn check_nu(nu: T) {
    require!(nu.is_finite(), nu);
    require!(nu >= T::zero(), nu);
  }

  /// Panics unless `nu` is finite and nonnegative.
  #[must_use]
  pub fn with_nu(mut self, nu: T) -> Self {
    Self::check_nu(nu);
    self.nu = nu;
    self
  }

  fn check_rho(rho: T) {
    require!(rho.is_finite(), rho);
    require!(rho.abs() <= T::one(), rho);
  }

  /// Panics unless the correlation is finite and in [−1, 1].
  #[must_use]
  pub fn with_rho(mut self, rho: T) -> Self {
    Self::check_rho(rho);
    self.rho = rho;
    self
  }

  fn check_mu(mu: T) {
    require!(mu.is_finite(), mu);
  }

  /// Panics unless `mu` is finite.
  #[must_use]
  pub fn with_mu(mut self, mu: T) -> Self {
    Self::check_mu(mu);
    self.mu = mu;
    self
  }

  /// Panics unless 0 < H ≤ ½ and the grid is representable.
  #[must_use]
  pub fn with_hurst(mut self, hurst: T) -> Self {
    self.hurst = hurst;
    self.grid = self.build_grid();
    self
  }

  /// Panics unless n ≥ 2 and the grid is representable.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    self.n = n;
    self.grid = self.build_grid();
    self
  }

  /// Panics unless the specified horizon is finite and positive and the grid is representable.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    self.t = t;
    self.grid = self.build_grid();
    self
  }

  /// Panics unless the count is positive and the grid is representable.
  #[must_use]
  pub fn with_factors(mut self, factors: usize) -> Self {
    self.factors = factors;
    self.grid = self.build_grid();
    self
  }

  /// Panics unless the ratio is finite and above one and the grid is representable.
  #[must_use]
  pub fn with_ratio(mut self, ratio: T) -> Self {
    self.ratio = ratio;
    self.grid = self.build_grid();
    self
  }

  /// Replace the stream without rebuilding the factor table.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

backend_switch!([T: FloatExt, S: SeedExt] LiftedHeston<T, S> {
  hurst, s0, v0, kappa, theta, nu, rho, mu, n, t, factors, ratio, seed, grid
} via euler);

impl<T: FloatExt, S: SeedExt, B: EulerBackend<T>> EulerSystem<T, 2> for LiftedHeston<T, S, B> {
  fn euler_spec(&self) -> EulerSpec<T> {
    EulerSpec::LiftedHeston {
      mu: self.mu,
      kappa: self.kappa,
      nu: self.nu,
      rho: self.rho,
    }
  }

  fn initial_state(&self) -> [T; 4] {
    [self.s0, self.v0, T::zero(), T::zero()]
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

  fn curve(&self) -> Option<Vec<T>> {
    let level = self.kappa * self.theta;
    Some(
      self
        .grid
        .integral
        .iter()
        .map(|&g| self.v0 + level * g)
        .collect(),
    )
  }

  fn lift_spec(&self) -> Option<LiftSpec<'_, T>> {
    let grid = &self.grid;
    let mass = grid.history.sum();
    Some(LiftSpec {
      decay: grid.decay.as_slice().expect("contiguous"),
      weight: grid.history.as_slice().expect("contiguous"),
      drift_scale: grid.drift.as_slice().expect("contiguous"),
      drift_boundary: mass * grid.dt,
      diffusion_boundary: mass,
      x0: T::zero(),
    })
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = self.sampler().sample();
    self.advance_chunk_seed();
    out
  }
}

impl<T: FloatExt, S: SeedExt, B: EulerBackend<T>> Sealed for LiftedHeston<T, S, B> {}

impl<T: FloatExt, S: SeedExt, B: EulerBackend<T>> ProcessExt<T> for LiftedHeston<T, S, B> {
  type Output = [Array1<T>; 2];
  type Sampler<'a>
    = LiftedHestonSampler<'a, T, S>
  where
    Self: 'a;

  fn sampler(&self) -> Self::Sampler<'_> {
    let grid = if self.current() {
      Cow::Borrowed(&self.grid)
    } else {
      Cow::Owned(self.build_grid())
    };
    LiftedHestonSampler {
      s0: self.s0,
      v0: self.v0,
      kappa: self.kappa,
      level: self.kappa * self.theta,
      nu: self.nu,
      rho: self.rho,
      mu: self.mu,
      state: Array1::zeros(grid.decay.len()),
      grid,
      seed: self.seed.derive(),
    }
  }

  fn sample(&self) -> Self::Output {
    self.backend.system_sample(self)
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Self::Output) -> R + Sync) -> Vec<R> {
    self.backend.system_paths_map(self, m, f)
  }

  fn sample_par(&self, m: usize) -> Vec<Self::Output> {
    self.backend.system_paths(self, m)
  }

  fn try_sample(&self) -> Result<Self::Output, crate::device::DeviceError> {
    self.backend.try_system_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Self::Output>, crate::device::DeviceError> {
    self.backend.try_system_paths(self, m)
  }

  fn device_fallback(&self) -> Option<&'static str> {
    if !self.current() {
      Some("the lifted Heston grid changed after construction")
    } else if self.grid.decay.len() > crate::euler::LIFT_SLOTS {
      Some("the lifted Heston kernel exceeds the device factor table")
    } else {
      None
    }
  }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct LiftedHestonSampler<'a, T: FloatExt, S: SeedExt> {
  s0: T,
  v0: T,
  kappa: T,
  level: T,
  nu: T,
  rho: T,
  mu: T,
  grid: Cow<'a, Grid<T>>,
  state: Array1<T>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> LiftedHestonSampler<'_, T, S> {
  /// The output buffers hold independent Brownian increments until their step consumes them.
  fn evolve(&mut self, spot: &mut [T], variance: &mut [T]) {
    let grid = &self.grid;
    let dt = grid.dt;
    let half = T::from_f64_fast(0.5);
    let orthogonal = (T::one() - self.rho * self.rho).sqrt();
    let state = self.state.as_slice_mut().expect("contiguous");
    let weights = grid.weights.as_slice().expect("contiguous");
    let decay = grid.decay.as_slice().expect("contiguous");
    state.fill(T::zero());
    spot[0] = self.s0;
    variance[0] = self.v0;
    for i in 1..grid.integral.len() {
      let dw = spot[i];
      let db = self.rho * dw + orthogonal * variance[i];
      let v = variance[i - 1];
      let positive = v.max_or_nan(T::zero());
      let root = positive.sqrt();
      spot[i] = spot[i - 1] * ((self.mu - half * positive) * dt + root * db).exp();
      let shock = -self.kappa * v * dt + self.nu * root * dw;
      let mut sum = T::zero();
      for ((u, &d), &c) in state.iter_mut().zip(decay).zip(weights) {
        *u = (*u + shock) * d;
        sum += c * *u;
      }
      variance[i] = self.v0 + self.level * grid.integral[i] + sum;
    }
  }
}

impl<T: FloatExt, S: SeedExt> Sealed for LiftedHestonSampler<'_, T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for LiftedHestonSampler<'_, T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut Self::Output) {
    let [spot, variance] = out;
    let spot = spot.as_slice_mut().expect("contiguous spot");
    let variance = variance.as_slice_mut().expect("contiguous variance");
    let law = SimdNormal::new(T::zero(), self.grid.dt.sqrt());
    law.seeded(&self.seed).fill_slice(&mut spot[1..]);
    law.seeded(&self.seed).fill_slice(&mut variance[1..]);
    self.evolve(spot, variance);
  }

  fn sample(&mut self) -> Self::Output {
    let mut out = std::array::from_fn(|_| Array1::zeros(self.grid.integral.len()));
    self.sample_into(&mut out);
    out
  }
}

#[cfg(test)]
mod tests;
