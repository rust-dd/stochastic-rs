//! `k` GBMs on the correlated Brownian motion of [`crate::noise::mcgns::Mcgns`]; output `k × n`.
//!
//! $$
//! dS^{(i)}\_t = \mu\_i S^{(i)}\_t\\,dt + \sigma\_i S^{(i)}\_t\\,dW^{(i)}\_t,\qquad
//! d\langle W^{(i)}, W^{(j)}\rangle\_t = \rho\_{ij}\\,dt,
//! $$
//!
//! Stepped by log-Euler, which is exact in law on the grid.
//!
//! $$
//! S^{(i)}_{t+\Delta t} = S^{(i)}_t\exp\bigl((\mu_i - \tfrac12\sigma_i^2)\Delta t +
//! \sigma_i\\,\Delta W^{(i)}_t\bigr)
//! $$
//!
//! Reference: Glasserman (2003), Springer, §3.2.3, DOI 10.1007/978-0-387-21617-1

use ndarray::Array1;
use ndarray::Array2;
use ndarray::s;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::noise::mcgns::Mcgns;
use crate::precondition::assert_entries;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Geometric Brownian motions driven by correlated Gaussian increments.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MultiGbm<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  mu: Array1<T>,
  sigma: Array1<T>,
  rho: Array2<T>,
  n: usize,
  x0: Array1<T>,
  t: Option<T>,
  seed: S,
  driver: Mcgns<T, S>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> MultiGbm<T, S> {
  /// Panics unless `n >= 2`, `rho` is a finite `k × k` positive-definite correlation matrix, `mu`,
  /// `sigma >= 0` and `x0` are finite of length `k >= 1`, and a given `t` is positive and finite.
  pub fn new(
    mu: Array1<T>,
    sigma: Array1<T>,
    rho: Array2<T>,
    n: usize,
    x0: Array1<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    check_t(t);
    Self::check_mu(&mu);
    Self::check_sigma(&sigma);
    Self::check_rho(&rho);
    Self::check_x0(&x0);
    Self::check_dimensions(&mu, &sigma, &rho, &x0);
    check_n(n);
    Self::check_nonnegative(&sigma);
    let driver = Mcgns::new(rho.clone(), n.saturating_sub(1), t, seed.clone());
    Self {
      backend: Cpu,
      mu,
      sigma,
      rho,
      n,
      x0,
      t,
      seed,
      driver,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> MultiGbm<T, S, B> {
  parameter_getters! {
    /// Drifts $\mu_i$, one per asset.
    mu: &Array1<T>,

    /// Volatilities $\sigma_i$, one per asset.
    sigma: &Array1<T>,

    /// Instantaneous correlation matrix ρ of the driving Brownian motions.
    rho: &Array2<T>,

    /// Number of grid points per path, the first being `x0`.
    n: usize,

    /// Initial levels $S^{(i)}_0$, one per asset.
    x0: &Array1<T>,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  fn check_mu(mu: &Array1<T>) {
    assert_entries("mu", "mu[i].is_finite()", mu, |v| v.is_finite());
  }

  fn check_sigma(sigma: &Array1<T>) {
    assert_entries("sigma", "sigma[i].is_finite()", sigma, |v| v.is_finite());
  }

  fn check_rho(rho: &Array2<T>) {
    assert_entries("rho", "rho[(i, j)].is_finite()", rho, |v| v.is_finite());
  }

  fn check_x0(x0: &Array1<T>) {
    assert_entries("x0", "x0[i].is_finite()", x0, |v| v.is_finite());
  }

  fn check_nonnegative(sigma: &Array1<T>) {
    assert_entries("sigma", "sigma[i] >= T::zero()", sigma, |s| s >= T::zero());
  }

  fn check_dimensions(mu: &Array1<T>, sigma: &Array1<T>, rho: &Array2<T>, x0: &Array1<T>) {
    assert!(
      rho.nrows() >= 1,
      "rho.nrows() must satisfy `rho.nrows() >= 1`, got rho.nrows() = {:?}",
      rho.nrows()
    );
    assert!(
      mu.len() == rho.nrows(),
      "mu.len() must satisfy `mu.len() == rho.nrows()`, got mu.len() = {:?}",
      mu.len()
    );
    assert!(
      sigma.len() == rho.nrows(),
      "sigma.len() must satisfy `sigma.len() == rho.nrows()`, got sigma.len() = {:?}",
      sigma.len()
    );
    assert!(
      x0.len() == rho.nrows(),
      "x0.len() must satisfy `x0.len() == rho.nrows()`, got x0.len() = {:?}",
      x0.len()
    );
  }

  /// Replaces all asset inputs together, allowing a different basket size. The same
  /// dimension, finiteness and correlation checks as [`Self::new`] apply.
  #[must_use]
  pub fn with_assets(self, mu: Array1<T>, sigma: Array1<T>, rho: Array2<T>, x0: Array1<T>) -> Self
  where
    B: crate::euler::EulerBackend<T>,
  {
    MultiGbm::new(mu, sigma, rho, self.n, x0, self.t, self.seed).with_backend(self.backend)
  }

  /// Sets one finite drift per asset. Panics on invalid values or length.
  #[must_use]
  pub fn with_mu(mut self, mu: Array1<T>) -> Self {
    Self::check_mu(&mu);
    Self::check_dimensions(&mu, &self.sigma, &self.rho, &self.x0);
    self.mu = mu;
    self
  }

  /// Sets one finite nonnegative volatility per asset. Panics on invalid values or length.
  #[must_use]
  pub fn with_sigma(mut self, sigma: Array1<T>) -> Self {
    Self::check_sigma(&sigma);
    Self::check_dimensions(&self.mu, &sigma, &self.rho, &self.x0);
    Self::check_nonnegative(&sigma);
    self.sigma = sigma;
    self
  }

  /// Rebuilds the driver. Panics unless the supplied correlation matrix fits the basket
  /// and satisfies [`Mcgns::new`].
  #[must_use]
  pub fn with_rho(mut self, rho: Array2<T>) -> Self {
    Self::check_rho(&rho);
    Self::check_dimensions(&self.mu, &self.sigma, &rho, &self.x0);
    self.driver = self.driver.with_rho(rho.clone());
    self.rho = rho;
    self
  }

  /// Sets one finite initial value per asset. Panics on invalid values or length.
  #[must_use]
  pub fn with_x0(mut self, x0: Array1<T>) -> Self {
    Self::check_x0(&x0);
    Self::check_dimensions(&self.mu, &self.sigma, &self.rho, &x0);
    self.x0 = x0;
    self
  }

  /// Sets the number of grid points. Panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.driver = self.driver.with_increments(n - 1);
    self
  }

  /// Sets the horizon. Panics if a supplied value is nonpositive or non-finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.driver = self.driver.with_horizon(t);
    self
  }

  /// Replaces the sampling seed.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.driver = self.driver.with_seed(seed.clone());
    self.seed = seed;
    self
  }

  /// Number of assets `k`.
  pub fn assets(&self) -> usize {
    self.rho.nrows()
  }

  fn fill_paths<S2: SeedExt>(&self, seed: &S2, out: &mut Array2<T>, white: &mut Array2<T>) {
    let k = self.assets();
    assert_eq!(out.dim(), (k, self.n), "output must be k × n");
    for i in 0..k {
      out[(i, 0)] = self.x0[i];
    }
    if self.n == 1 {
      return;
    }
    let steps = self.n - 1;
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(steps);
    // The increment at j is dead as soon as the price at j has been written.
    self
      .driver
      .fill_increments(seed, out.slice_mut(s![.., 1..]), white);
    for (i, mut row) in out.rows_mut().into_iter().enumerate() {
      let sigma = self.sigma[i];
      let drift = (self.mu[i] - sigma * sigma / T::from_f64_fast(2.0)) * dt;
      let mut price = self.x0[i];
      for value in row.iter_mut().skip(1) {
        price = price * (drift + sigma * *value).exp();
        *value = price;
      }
    }
  }
}

/// The basket in the engine's four slots, which carries a launch when `k <= 4`: the assets fill
/// the first `k`, the rest are constant zero. It borrows, so it advances the process's seed.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MultiGbmLaunch<'a, T: FloatExt, S: SeedExt, B>(&'a MultiGbm<T, S, B>);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for MultiGbmLaunch<'_, T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultiGbmLaunch<'_, T, S, B>
{
  type Output = [Array1<T>; 4];
  type Sampler<'s>
    = MultiGbmLaunchSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> MultiGbmLaunchSampler<T, S> {
    MultiGbmLaunchSampler {
      inner: <MultiGbm<T, S, B> as ProcessExt<T>>::sampler(self.0),
    }
  }
}

/// [`MultiGbmLaunch`]'s sampler: the matrix sampler, its rows lifted into
/// the four slots.
#[doc(hidden)]
#[derive(Debug)]
pub struct MultiGbmLaunchSampler<T: FloatExt, S: SeedExt> {
  inner: MultiGbmSampler<T, S>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for MultiGbmLaunchSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for MultiGbmLaunchSampler<T, S> {
  type Output = [Array1<T>; 4];

  fn sample_into(&mut self, out: &mut [Array1<T>; 4]) {
    *out = self.sample();
  }

  fn sample(&mut self) -> [Array1<T>; 4] {
    let matrix = self.inner.sample();
    let n = matrix.ncols();
    std::array::from_fn(|i| {
      if i < matrix.nrows() {
        matrix.row(i).to_owned()
      } else {
        Array1::zeros(n)
      }
    })
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 4>
  for MultiGbmLaunch<'_, T, S, B>
{
  /// Padded into the four slots. [`ProcessExt::sample`] keeps a wider basket on the host, so a
  /// launch that asks here bypassed that guard.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let p = self.0;
    let k = p.assets();
    assert!(
      k <= crate::euler::CORRELATED_STREAMS,
      "MultiGbm: a launch carries at most {} assets; sample through `ProcessExt`, which keeps a \
       wider basket on the host",
      crate::euler::CORRELATED_STREAMS
    );
    let padded = |v: &Array1<T>| std::array::from_fn(|i| if i < k { v[i] } else { T::zero() });
    crate::euler::EulerSpec::CorrelatedGeometric4 {
      mu: padded(&p.mu),
      sigma: padded(&p.sigma),
      l: crate::euler::pack_cholesky(p.driver.cholesky()),
    }
  }

  fn initial_state(&self) -> [T; 4] {
    let p = self.0;
    std::array::from_fn(|i| if i < p.assets() { p.x0[i] } else { T::zero() })
  }

  fn grid_points(&self) -> usize {
    self.0.n
  }

  fn horizon(&self) -> T {
    self.0.t.unwrap_or(T::one())
  }

  fn time_step(&self) -> T {
    let p = self.0;
    if p.n > 1 {
      p.t.unwrap_or(T::one()) / T::from_usize_(p.n - 1)
    } else {
      T::zero()
    }
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.0.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 4] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] MultiGbm<T, S> { mu, sigma, rho, n, x0, t, seed, driver } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for MultiGbm<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultiGbm<T, S, B>
{
  type Output = Array2<T>;
  type Sampler<'s>
    = MultiGbmSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> MultiGbmSampler<T, S> {
    let seed = self.seed.derive();
    MultiGbmSampler {
      white: Array2::zeros((self.assets(), self.n - 1)),
      process: MultiGbm::new(
        self.mu.clone(),
        self.sigma.clone(),
        self.rho.clone(),
        self.n,
        self.x0.clone(),
        self.t,
        seed,
      ),
    }
  }

  /// Through the Euler engine for up to four assets, stepped in one kernel under their Cholesky
  /// factor; a larger basket needs more shocks than a launch has and stays on the host sampler.
  fn sample(&self) -> Array2<T> {
    if self.device_ready() {
      slots_to_matrix(
        self.backend.system_sample(&MultiGbmLaunch(self)),
        self.assets(),
      )
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array2<T>) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      let k = self.assets();
      self
        .backend
        .system_paths_map(&MultiGbmLaunch(self), m, |slots| {
          f(&slots_to_matrix(slots.clone(), k))
        })
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn sample_par(&self, m: usize) -> Vec<Array2<T>> {
    if self.device_ready() {
      let k = self.assets();
      self
        .backend
        .system_paths(&MultiGbmLaunch(self), m)
        .into_iter()
        .map(|slots| slots_to_matrix(slots, k))
        .collect()
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<Array2<T>, crate::device::DeviceError> {
    if self.device_ready() {
      let slots = self.backend.try_system_sample(&MultiGbmLaunch(self))?;
      Ok(slots_to_matrix(slots, self.assets()))
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array2<T>>, crate::device::DeviceError> {
    if self.device_ready() {
      let k = self.assets();
      Ok(
        self
          .backend
          .try_system_paths(&MultiGbmLaunch(self), m)?
          .into_iter()
          .map(|slots| slots_to_matrix(slots, k))
          .collect(),
      )
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs here: at most as many assets as a
  /// launch has state slots and shocks; a wider basket stays on the host.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.assets() <= crate::euler::CORRELATED_STREAMS))
      .then_some("more assets than a launch has state slots and shocks")
  }
}

/// The first `k` of the engine's four slots as the `k × n` matrix the process
/// reports; the padded slots are dropped.
fn slots_to_matrix<T: FloatExt>(slots: [Array1<T>; 4], k: usize) -> Array2<T> {
  let n = slots[0].len();
  let mut out = Array2::<T>::zeros((k, n));
  for (i, row) in slots.iter().take(k).enumerate() {
    out.row_mut(i).assign(row);
  }
  out
}

/// Reusable [`MultiGbm`] sampling state with a derived seed, so parallel
/// chunks draw independent paths.
#[doc(hidden)]
#[derive(Debug)]
pub struct MultiGbmSampler<T: FloatExt, S: SeedExt> {
  process: MultiGbm<T, S>,
  white: Array2<T>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for MultiGbmSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for MultiGbmSampler<T, S> {
  type Output = Array2<T>;

  fn sample_into(&mut self, out: &mut Array2<T>) {
    // Same by-reference seed as `McgnsSampler`: the derived seed advances
    // on every call, so the paths of one chunk are independent.
    self
      .process
      .fill_paths(&self.process.seed, out, &mut self.white);
  }

  fn sample(&mut self) -> Array2<T> {
    let mut out = Array2::<T>::zeros((self.process.assets(), self.process.n));
    self.sample_into(&mut out);
    out
  }
}

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
#[doc(hidden)]
pub use python::PyMultiGbm;

#[cfg(test)]
mod tests;
