//! Double Heston: a spot driven by two square-root variance factors, returned as three paths.
//!
//! $$
//! \begin{aligned}
//! dS_t &= \mu S_t\\,dt + \sqrt{v_{1,t}}\\,S_t\\,dW_{1,t}^S + \sqrt{v_{2,t}}\\,S_t\\,dW_{2,t}^S \\\\
//! dv_{1,t} &= \kappa_1(\theta_1 - v_{1,t})\\,dt + \sigma_1\sqrt{v_{1,t}}\\,dW_{1,t}^v \\\\
//! dv_{2,t} &= \kappa_2(\theta_2 - v_{2,t})\\,dt + \sigma_2\sqrt{v_{2,t}}\\,dW_{2,t}^v \\\\
//! d\langle W_1^S,W_1^v\rangle_t &= \rho_1\\,dt,\quad d\langle W_2^S,W_2^v\rangle_t=\rho_2\\,dt
//! \end{aligned}
//! $$
//!
//! Two independent Cox-Ingersoll-Ross variance factors; every other Brownian pair is independent.
//!
//! Reference: Christoffersen, Heston & Jacobs (2009), DOI 10.1287/mnsc.1090.1065
//! Reference: Mehrdoust, Noorani & Hamdi (2021), DOI 10.1016/j.cam.2021.113422

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::noise::cgns::Cgns;
use crate::params::TimeGrid;
use crate::params::VarianceBoundary;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

mod parameters;

pub use parameters::DoubleHestonFactor;

/// Double Heston stochastic volatility: the two variance factors are independent, and each
/// correlates with its own stock shock only ($\rho_1$, $\rho_2$).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DoubleHeston<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  s0: T,
  v1_0: T,
  v2_0: T,
  kappa1: T,
  theta1: T,
  sigma1: T,
  rho1: T,
  kappa2: T,
  theta2: T,
  sigma2: T,
  rho2: T,
  mu: T,
  n: usize,
  t: Option<T>,
  boundary: VarianceBoundary,
  seed: S,
  /// First factor's correlated Gaussian noise source: $(W_1^S, W_1^v)$.
  cgns1: Cgns<T>,
  /// Second factor's correlated Gaussian noise source: $(W_2^S, W_2^v)$.
  cgns2: Cgns<T>,
  backend: B,
}

/// Spot and the two variance factors.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DoubleHestonPaths<T> {
  /// Underlying price along the simulated path.
  pub s: Array1<T>,
  /// Variance path of the first factor.
  pub v1: Array1<T>,
  /// Variance path of the second factor.
  pub v2: Array1<T>,
}

impl<T> From<[Array1<T>; 3]> for DoubleHestonPaths<T> {
  fn from([s, v1, v2]: [Array1<T>; 3]) -> Self {
    Self { s, v1, v2 }
  }
}

impl<T: FloatExt, S: SeedExt> DoubleHeston<T, S> {
  /// Panics unless every parameter is finite, each `v*_0`, `kappa*`, `theta*`, `sigma*` is
  /// non-negative, each `-1 <= rho* <= 1`, `n >= 2` and a given `t` is positive and finite.
  pub fn new(
    s0: T,
    v1_0: T,
    v2_0: T,
    kappa1: T,
    theta1: T,
    sigma1: T,
    rho1: T,
    kappa2: T,
    theta2: T,
    sigma2: T,
    rho2: T,
    mu: T,
    n: usize,
    t: Option<T>,
    boundary: VarianceBoundary,
    seed: S,
  ) -> Self {
    Self::from_factors(
      s0,
      DoubleHestonFactor {
        v0: v1_0,
        kappa: kappa1,
        theta: theta1,
        sigma: sigma1,
        rho: rho1,
      },
      DoubleHestonFactor {
        v0: v2_0,
        kappa: kappa2,
        theta: theta2,
        sigma: sigma2,
        rho: rho2,
      },
      mu,
      TimeGrid {
        points: n,
        horizon: t,
      },
      boundary,
      seed,
    )
  }

  /// Groups the independent variance factors in the order of the returned variance paths.
  /// Panics under the same conditions as [`Self::new`].
  ///
  /// ```
  /// use stochastic_rs_core::simd_rng::Unseeded;
  /// use stochastic_rs_stochastic::params::{TimeGrid, VarianceBoundary};
  /// use stochastic_rs_stochastic::volatility::double_heston::{DoubleHeston, DoubleHestonFactor};
  ///
  /// let fast = DoubleHestonFactor { v0: 0.03, kappa: 3.0, theta: 0.02, sigma: 0.4, rho: -0.6 };
  /// let slow = DoubleHestonFactor { v0: 0.01, kappa: 0.5, theta: 0.04, sigma: 0.2, rho: -0.3 };
  /// let model = DoubleHeston::from_factors(
  ///     100.0, fast, slow, 0.05, TimeGrid::new(64, None), VarianceBoundary::Reflect, Unseeded,
  /// );
  /// assert_eq!(model.kappa1(), fast.kappa);
  /// ```
  pub fn from_factors(
    s0: T,
    first: DoubleHestonFactor<T>,
    second: DoubleHestonFactor<T>,
    mu: T,
    grid: TimeGrid<T>,
    boundary: VarianceBoundary,
    seed: S,
  ) -> Self {
    let DoubleHestonFactor {
      v0: v1_0,
      kappa: kappa1,
      theta: theta1,
      sigma: sigma1,
      rho: rho1,
    } = first;
    let DoubleHestonFactor {
      v0: v2_0,
      kappa: kappa2,
      theta: theta2,
      sigma: sigma2,
      rho: rho2,
    } = second;
    let TimeGrid {
      points: n,
      horizon: t,
    } = grid;
    Self::check_s0(s0);
    Self::check_v1_0(v1_0);
    Self::check_v2_0(v2_0);
    Self::check_kappa1(kappa1);
    Self::check_theta1(theta1);
    Self::check_sigma1(sigma1);
    Self::check_rho1(rho1);
    Self::check_kappa2(kappa2);
    Self::check_theta2(theta2);
    Self::check_sigma2(sigma2);
    Self::check_rho2(rho2);
    Self::check_mu(mu);
    check_n(n);
    check_t(t);

    Self {
      backend: Cpu,
      s0,
      v1_0,
      v2_0,
      kappa1,
      theta1,
      sigma1,
      rho1,
      kappa2,
      theta2,
      sigma2,
      rho2,
      mu,
      n,
      t,
      boundary,
      seed,
      cgns1: Cgns::new(rho1, n - 1, t, Unseeded),
      cgns2: Cgns::new(rho2, n - 1, t, Unseeded),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> DoubleHeston<T, S, B> {
  fn check_s0(s0: T) {
    require!(s0.is_finite(), s0);
  }

  fn check_v1_0(v1_0: T) {
    require!(v1_0.is_finite(), v1_0);
    require!(v1_0 >= T::zero(), v1_0);
  }

  fn check_v2_0(v2_0: T) {
    require!(v2_0.is_finite(), v2_0);
    require!(v2_0 >= T::zero(), v2_0);
  }

  fn check_kappa1(kappa1: T) {
    require!(kappa1.is_finite(), kappa1);
    require!(kappa1 >= T::zero(), kappa1);
  }

  fn check_theta1(theta1: T) {
    require!(theta1.is_finite(), theta1);
    require!(theta1 >= T::zero(), theta1);
  }

  fn check_sigma1(sigma1: T) {
    require!(sigma1.is_finite(), sigma1);
    require!(sigma1 >= T::zero(), sigma1);
  }

  fn check_rho1(rho1: T) {
    require!(rho1.is_finite(), rho1);
  }

  fn check_kappa2(kappa2: T) {
    require!(kappa2.is_finite(), kappa2);
    require!(kappa2 >= T::zero(), kappa2);
  }

  fn check_theta2(theta2: T) {
    require!(theta2.is_finite(), theta2);
    require!(theta2 >= T::zero(), theta2);
  }

  fn check_sigma2(sigma2: T) {
    require!(sigma2.is_finite(), sigma2);
    require!(sigma2 >= T::zero(), sigma2);
  }

  fn check_rho2(rho2: T) {
    require!(rho2.is_finite(), rho2);
  }

  fn check_mu(mu: T) {
    require!(mu.is_finite(), mu);
  }

  /// Replace `s0`; panics unless `s0` is finite.
  pub fn with_s0(mut self, s0: T) -> Self {
    Self::check_s0(s0);
    self.s0 = s0;
    self
  }

  /// Replace `v1_0`; panics unless `v1_0 >= 0` and `v1_0` is finite.
  pub fn with_v1_0(mut self, v1_0: T) -> Self {
    Self::check_v1_0(v1_0);
    self.v1_0 = v1_0;
    self
  }

  /// Replace `v2_0`; panics unless `v2_0 >= 0` and `v2_0` is finite.
  pub fn with_v2_0(mut self, v2_0: T) -> Self {
    Self::check_v2_0(v2_0);
    self.v2_0 = v2_0;
    self
  }

  /// Replace `kappa1`; panics unless `kappa1 >= 0` and `kappa1` is finite.
  pub fn with_kappa1(mut self, kappa1: T) -> Self {
    Self::check_kappa1(kappa1);
    self.kappa1 = kappa1;
    self
  }

  /// Replace `theta1`; panics unless `theta1 >= 0` and `theta1` is finite.
  pub fn with_theta1(mut self, theta1: T) -> Self {
    Self::check_theta1(theta1);
    self.theta1 = theta1;
    self
  }

  /// Replace `sigma1`; panics unless `sigma1 >= 0` and `sigma1` is finite.
  pub fn with_sigma1(mut self, sigma1: T) -> Self {
    Self::check_sigma1(sigma1);
    self.sigma1 = sigma1;
    self
  }

  /// Replace `rho1` and rebuild the first factor's cached generator `cgns1`, which the sampler
  /// reads; panics unless `-1 <= rho1 <= 1`.
  pub fn with_rho1(mut self, rho1: T) -> Self {
    Self::check_rho1(rho1);
    self.rho1 = rho1;
    self.cgns1 = Cgns::new(rho1, self.n - 1, self.t, Unseeded);
    self
  }

  /// Replace `kappa2`; panics unless `kappa2 >= 0` and `kappa2` is finite.
  pub fn with_kappa2(mut self, kappa2: T) -> Self {
    Self::check_kappa2(kappa2);
    self.kappa2 = kappa2;
    self
  }

  /// Replace `theta2`; panics unless `theta2 >= 0` and `theta2` is finite.
  pub fn with_theta2(mut self, theta2: T) -> Self {
    Self::check_theta2(theta2);
    self.theta2 = theta2;
    self
  }

  /// Replace `sigma2`; panics unless `sigma2 >= 0` and `sigma2` is finite.
  pub fn with_sigma2(mut self, sigma2: T) -> Self {
    Self::check_sigma2(sigma2);
    self.sigma2 = sigma2;
    self
  }

  /// Replace `rho2` and rebuild the second factor's cached generator `cgns2`, which the sampler
  /// reads; panics unless `-1 <= rho2 <= 1`.
  pub fn with_rho2(mut self, rho2: T) -> Self {
    Self::check_rho2(rho2);
    self.rho2 = rho2;
    self.cgns2 = Cgns::new(rho2, self.n - 1, self.t, Unseeded);
    self
  }

  /// Replace `mu`; panics unless `mu` is finite.
  pub fn with_mu(mut self, mu: T) -> Self {
    Self::check_mu(mu);
    self.mu = mu;
    self
  }

  /// Replace `n`, the grid points along the path; rebuilds both cached correlated-Gaussian
  /// generators, whose lengths and step sizes derive from `n`; panics unless `n >= 2`.
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.cgns1 = Cgns::new(self.rho1, n - 1, self.t, Unseeded);
    self.cgns2 = Cgns::new(self.rho2, n - 1, self.t, Unseeded);
    self
  }

  /// Replace the simulation horizon `t`; rebuilds both cached correlated-Gaussian generators' step
  /// sizes, which derive from `t`; panics unless `t`, when given, is positive and finite.
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.cgns1 = Cgns::new(self.rho1, self.n - 1, t, Unseeded);
    self.cgns2 = Cgns::new(self.rho2, self.n - 1, t, Unseeded);
    self
  }

  /// Both variance factors use the same rule for negative Euler steps.
  pub fn with_boundary(mut self, boundary: VarianceBoundary) -> Self {
    self.boundary = boundary;
    self
  }

  /// Seed the draws for both variance factors and their correlated spot shocks.
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

/// The Euler engine's view: one spot driven by two independent variance factors, each
/// correlated with its own share of the spot's shock.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 3>
  for DoubleHeston<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::HestonSpec::double_heston(
      self.boundary,
      [
        self.mu,
        self.kappa1,
        self.theta1,
        self.sigma1,
        self.rho1,
        self.kappa2,
        self.theta2,
        self.sigma2,
        self.rho2,
      ],
    )
    .into()
  }

  fn initial_state(&self) -> [T; 4] {
    [
      self.s0,
      self.v1_0.max(T::zero()),
      self.v2_0.max(T::zero()),
      T::zero(),
    ]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The correlated-noise sources divide the horizon by the number of points,
  /// not by the number of steps, so the device steps by that same amount.
  fn time_step(&self) -> T {
    self.cgns1.dt()
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> DoubleHestonPaths<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] DoubleHeston<T, S> { s0, v1_0, v2_0, kappa1, theta1, sigma1, rho1, kappa2, theta2, sigma2, rho2, mu, n, t, boundary, seed, cgns1, cgns2 } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for DoubleHeston<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for DoubleHeston<T, S, B>
{
  type Output = DoubleHestonPaths<T>;
  type Sampler<'s>
    = DoubleHestonSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> DoubleHestonSampler<T, S> {
    DoubleHestonSampler {
      n: self.n,
      s0: self.s0,
      v1_0: self.v1_0.max(T::zero()),
      v2_0: self.v2_0.max(T::zero()),
      kappa1: self.kappa1,
      theta1: self.theta1,
      sigma1: self.sigma1,
      kappa2: self.kappa2,
      theta2: self.theta2,
      sigma2: self.sigma2,
      mu: self.mu,
      dt: self.cgns1.dt(),
      boundary: self.boundary,
      cgns1: self.cgns1,
      cgns2: self.cgns2,
      second_spot: Array1::zeros(self.n - 1),
      seed: self.seed.derive(),
    }
  }

  routed_sampling!(system direct);
}

/// Reusable [`DoubleHeston`] sampling state: both correlated-Gaussian generators and the seed
/// source.
#[doc(hidden)]
#[derive(Debug)]
pub struct DoubleHestonSampler<T: FloatExt, S: SeedExt> {
  n: usize,
  s0: T,
  v1_0: T,
  v2_0: T,
  kappa1: T,
  theta1: T,
  sigma1: T,
  kappa2: T,
  theta2: T,
  sigma2: T,
  mu: T,
  dt: T,
  boundary: VarianceBoundary,
  cgns1: Cgns<T>,
  cgns2: Cgns<T>,
  second_spot: Array1<T>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> DoubleHestonSampler<T, S> {
  fn fill_paths(&mut self, s: &mut [T], v1: &mut [T], v2: &mut [T]) {
    if self.n == 0 {
      return;
    }
    let dt = self.dt;
    self
      .cgns1
      .fill_increments(&self.seed, &mut s[1..], &mut v1[1..]);
    let ds2 = self.second_spot.as_slice_mut().unwrap();
    self.cgns2.fill_increments(&self.seed, ds2, &mut v2[1..]);

    s[0] = self.s0;
    v1[0] = self.v1_0;
    v2[0] = self.v2_0;

    let (mut carried1, mut carried2) = (v1[0], v2[0]);
    for i in 1..self.n {
      let v1_prev = self.boundary.observed(carried1);
      let v2_prev = self.boundary.observed(carried2);

      // Stock increment receives two independent (across factors) variance shocks.
      let ds = self.mu * s[i - 1] * dt
        + s[i - 1] * v1_prev.sqrt() * s[i]
        + s[i - 1] * v2_prev.sqrt() * ds2[i - 1];
      s[i] = s[i - 1] + ds;

      let b = self.boundary;
      carried1 = b.square_root_step(carried1, self.kappa1, self.theta1, self.sigma1, dt, v1[i]);
      carried2 = b.square_root_step(carried2, self.kappa2, self.theta2, self.sigma2, dt, v2[i]);
      v1[i] = b.observed(carried1);
      v2[i] = b.observed(carried2);
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for DoubleHestonSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for DoubleHestonSampler<T, S> {
  type Output = DoubleHestonPaths<T>;

  fn sample_into(&mut self, out: &mut DoubleHestonPaths<T>) {
    let DoubleHestonPaths { s, v1, v2 } = out;
    self.fill_paths(
      s.as_slice_mut()
        .expect("DoubleHeston output must be contiguous"),
      v1.as_slice_mut()
        .expect("DoubleHeston output must be contiguous"),
      v2.as_slice_mut()
        .expect("DoubleHeston output must be contiguous"),
    );
  }

  fn sample(&mut self) -> DoubleHestonPaths<T> {
    let mut s = Array1::<T>::zeros(self.n);
    let mut v1 = Array1::<T>::zeros(self.n);
    let mut v2 = Array1::<T>::zeros(self.n);
    self.fill_paths(
      s.as_slice_mut().expect("contiguous"),
      v1.as_slice_mut().expect("contiguous"),
      v2.as_slice_mut().expect("contiguous"),
    );
    DoubleHestonPaths { s, v1, v2 }
  }
}

#[cfg(feature = "python")]
py_process!(triple, PyDoubleHeston, DoubleHeston, "DoubleHeston",
  sig: (s0, v1_0, v2_0, kappa1, theta1, sigma1, rho1, kappa2, theta2, sigma2, rho2, mu, n, t=None, boundary=None, seed=None, dtype=None),
  params: (s0: f64, v1_0: f64, v2_0: f64, kappa1: f64, theta1: f64, sigma1: f64, rho1: f64, kappa2: f64, theta2: f64, sigma2: f64, rho2: f64, mu: f64, n: usize, t: Option<f64>, boundary: Option<crate::python_params::PyVarianceBoundary> => crate::python_params::boundary),
  device
);

#[cfg(test)]
mod tests;
