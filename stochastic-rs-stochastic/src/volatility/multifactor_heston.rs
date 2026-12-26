//! Multifactor Heston: one CIR factor cannot fit both skews and the ATM term structure (CHJ, 2009).
//!
//! $$
//! \begin{aligned}
//! \frac{dS\_t}{S\_t} &= \mu\\,dt + \sum\_{k=1}^{K} \sqrt{V\_{k,t}}\\,dW^{S}\_{k,t}, \\\\
//! dV\_{k,t} &= \kappa\_k(\theta\_k - V\_{k,t})\\,dt + \sigma\_k\\,\sqrt{V\_{k,t}}\\,dW^{V}\_{k,t},\\\\
//! d\langle W^S\_k, W^V\_k\rangle\_t &= \rho\_k\\,dt,\\\\
//! d\langle W^S\_j, W^S\_k\rangle\_t &= 0,\ j \ne k,\\\\
//! d\langle W^V\_j, W^V\_k\rangle\_t &= 0,\ j \ne k.
//! \end{aligned}
//! $$
//!
//! The asset steps by Euler. All factors use the same boundary, full truncation by default.
//!
//! Reference: Christoffersen et al. (2009), Manag. Sci. 55, 1914-1932, DOI 10.1287/mnsc.1090.1065

use ndarray::Array1;
use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::noise::cgns::Cgns;
use crate::params::VarianceBoundary;
use crate::precondition::assert_entries;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

mod parameters;

/// Multifactor Heston model with `K` independent variance factors driving
/// a single stock. See module docs for the SDE form and reference.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MultifactorHeston<T: FloatExt, const K: usize, S: SeedExt = Unseeded, B = Cpu> {
  s0: T,
  v0: [T; K],
  kappa: [T; K],
  theta: [T; K],
  sigma: [T; K],
  rho: [T; K],
  mu: T,
  n: usize,
  t: Option<T>,
  boundary: VarianceBoundary,
  seed: S,
  /// One `Cgns` per factor for $(\Delta W^S_k, \Delta W^V_k)$ with
  /// correlation $\rho_k$.
  cgns: Vec<Cgns<T>>,
  backend: B,
}

/// Spot and the `K` variance factors.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MultifactorHestonPaths<T, const K: usize> {
  /// Underlying price along the simulated path.
  pub s: Array1<T>,
  /// Instantaneous variance along the simulated path.
  pub v: [Array1<T>; K],
}

impl<T, const K: usize> From<(Array1<T>, [Array1<T>; K])> for MultifactorHestonPaths<T, K> {
  fn from((s, v): (Array1<T>, [Array1<T>; K])) -> Self {
    Self { s, v }
  }
}

impl<T: FloatExt, const K: usize, S: SeedExt> MultifactorHeston<T, K, S> {
  /// Panics unless every parameter is finite, `K >= 1`, each `v0`, `kappa`, `theta`, `sigma` entry
  /// is non-negative, each `|rho| < 1`, `n >= 2` and a given `t` is positive and finite.
  pub fn new(
    s0: T,
    v0: [T; K],
    kappa: [T; K],
    theta: [T; K],
    sigma: [T; K],
    rho: [T; K],
    mu: T,
    n: usize,
    t: Option<T>,
    seed: S,
  ) -> Self {
    validate_params(s0, &v0, &kappa, &theta, &sigma, &rho, mu, n, t);
    let cgns = factor_drivers(&rho, n, t);
    Self {
      backend: Cpu,
      s0,
      v0,
      kappa,
      theta,
      sigma,
      rho,
      mu,
      n,
      t,
      boundary: VarianceBoundary::default(),
      seed,
      cgns,
    }
  }
}

fn validate_params<T: FloatExt>(
  s0: T,
  v0: &[T],
  kappa: &[T],
  theta: &[T],
  sigma: &[T],
  rho: &[T],
  mu: T,
  n: usize,
  t: Option<T>,
) {
  assert!(
    s0.is_finite(),
    "s0 must satisfy `s0.is_finite()`, got s0 = {s0:?}"
  );
  assert!(
    mu.is_finite(),
    "mu must satisfy `mu.is_finite()`, got mu = {mu:?}"
  );
  assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");
  assert!(
    t.is_none_or(|t| t > T::zero() && t.is_finite()),
    "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
  );
  assert!(!v0.is_empty(), "K must satisfy `K >= 1`, got K = 0");
  assert_entries("v0", "v0[k].is_finite()", &ArrayView1::from(v0), |v| {
    v.is_finite()
  });
  assert_entries(
    "kappa",
    "kappa[k].is_finite()",
    &ArrayView1::from(kappa),
    |v| v.is_finite(),
  );
  assert_entries(
    "theta",
    "theta[k].is_finite()",
    &ArrayView1::from(theta),
    |v| v.is_finite(),
  );
  assert_entries(
    "sigma",
    "sigma[k].is_finite()",
    &ArrayView1::from(sigma),
    |v| v.is_finite(),
  );
  assert_entries("rho", "rho[k].is_finite()", &ArrayView1::from(rho), |v| {
    v.is_finite()
  });
  for k in 0..v0.len() {
    assert!(
      kappa[k] >= T::zero(),
      "kappa[{k}] must satisfy `kappa[k] >= T::zero()`, got kappa[{k}] = {:?}",
      kappa[k]
    );
    assert!(
      theta[k] >= T::zero(),
      "theta[{k}] must satisfy `theta[k] >= T::zero()`, got theta[{k}] = {:?}",
      theta[k]
    );
    assert!(
      sigma[k] >= T::zero(),
      "sigma[{k}] must satisfy `sigma[k] >= T::zero()`, got sigma[{k}] = {:?}",
      sigma[k]
    );
    assert!(
      v0[k] >= T::zero(),
      "v0[{k}] must satisfy `v0[k] >= T::zero()`, got v0[{k}] = {:?}",
      v0[k]
    );
    let r = rho[k].to_f64().unwrap();
    assert!(
      r.abs() < 1.0,
      "rho[{k}] must satisfy `rho[k].abs() < 1.0`, got rho[{k}] = {r:?}"
    );
  }
}

fn factor_drivers<T: FloatExt>(rho: &[T], n: usize, t: Option<T>) -> Vec<Cgns<T>> {
  rho
    .iter()
    .map(|&r| Cgns::new(r, n - 1, t, Unseeded))
    .collect()
}

/// How many variance factors a launch carries: the double-Heston family has two, and a
/// one-factor model rides it with the second zeroed; more factors stay on the host sampler.
const DEVICE_FACTORS: usize = 2;
const FACTOR_LIMIT: &str = "a device launch supports at most two variance factors";

/// The model in the double-Heston family's three slots (spot and two variances), a launch for
/// `K <= 2`; one factor pads the second variance with zeros. It borrows the process's own seed.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MultifactorHestonLaunch<'a, T: FloatExt, const K: usize, S: SeedExt, B>(
  &'a MultifactorHeston<T, K, S, B>,
);

impl<T: FloatExt, const K: usize, S: SeedExt, B: crate::euler::EulerBackend<T>>
  crate::traits::Sealed for MultifactorHestonLaunch<'_, T, K, S, B>
{
}

impl<T: FloatExt, const K: usize, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultifactorHestonLaunch<'_, T, K, S, B>
{
  type Output = [Array1<T>; 3];
  type Sampler<'s>
    = MultifactorHestonLaunchSampler<T, K, S>
  where
    Self: 's;

  fn sampler(&self) -> MultifactorHestonLaunchSampler<T, K, S> {
    MultifactorHestonLaunchSampler {
      inner: <MultifactorHeston<T, K, S, B> as ProcessExt<T>>::sampler(self.0),
    }
  }
}

/// [`MultifactorHestonLaunch`]'s sampler: the model's own sampler, its spot
/// and factors lifted into the three slots.
#[doc(hidden)]
#[derive(Debug)]
pub struct MultifactorHestonLaunchSampler<T: FloatExt, const K: usize, S: SeedExt> {
  inner: MultifactorHestonSampler<T, K, S>,
}

impl<T: FloatExt, const K: usize, S: SeedExt> crate::traits::Sealed
  for MultifactorHestonLaunchSampler<T, K, S>
{
}

impl<T: FloatExt, const K: usize, S: SeedExt> PathSampler<T>
  for MultifactorHestonLaunchSampler<T, K, S>
{
  type Output = [Array1<T>; 3];

  fn sample_into(&mut self, out: &mut [Array1<T>; 3]) {
    *out = self.sample();
  }

  fn sample(&mut self) -> [Array1<T>; 3] {
    let MultifactorHestonPaths { s, v } = self.inner.sample();
    let n = s.len();
    let factor = |k: usize| v.get(k).cloned().unwrap_or_else(|| Array1::zeros(n));
    [s, factor(0), factor(1)]
  }
}

impl<T: FloatExt, const K: usize, S: SeedExt, B: crate::euler::EulerBackend<T>>
  crate::euler::EulerSystem<T, 3> for MultifactorHestonLaunch<'_, T, K, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let p = self.0;
    let at = |arr: &[T; K], k: usize| if k < K { arr[k] } else { T::zero() };
    crate::euler::HestonSpec::double_heston(
      p.boundary,
      [
        p.mu,
        at(&p.kappa, 0),
        at(&p.theta, 0),
        at(&p.sigma, 0),
        at(&p.rho, 0),
        at(&p.kappa, 1),
        at(&p.theta, 1),
        at(&p.sigma, 1),
        at(&p.rho, 1),
      ],
    )
    .into()
  }

  /// Apply the same initial projection as the host before taking any variance step.
  fn initial_state(&self) -> [T; 4] {
    let p = self.0;
    let v0 = |k: usize| {
      if k < K {
        p.boundary.observed(p.v0[k])
      } else {
        T::zero()
      }
    };
    [p.s0, v0(0), v0(1), T::zero()]
  }

  fn grid_points(&self) -> usize {
    self.0.n
  }

  fn horizon(&self) -> T {
    self.0.t.unwrap_or(T::one())
  }

  fn time_step(&self) -> T {
    self.0.cgns[0].dt()
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.0.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 3] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

/// The three slots as the spot and `K` variances the model reports; a padded slot is dropped.
fn slots_to_output<T: FloatExt, const K: usize>(
  slots: [Array1<T>; 3],
) -> MultifactorHestonPaths<T, K> {
  let [s, v1, v2] = slots;
  let mut factors = [v1, v2].into_iter();
  MultifactorHestonPaths {
    s,
    v: std::array::from_fn(|_| factors.next().expect("at most two device factors")),
  }
}

backend_switch!([T: FloatExt, const K: usize, S: SeedExt] MultifactorHeston<T, K, S> { s0, v0, kappa, theta, sigma, rho, mu, n, t, boundary, seed, cgns } via euler);

impl<T: FloatExt, const K: usize, S: SeedExt, B: crate::euler::EulerBackend<T>>
  crate::traits::Sealed for MultifactorHeston<T, K, S, B>
{
}

impl<T: FloatExt, const K: usize, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultifactorHeston<T, K, S, B>
{
  type Output = MultifactorHestonPaths<T, K>;
  type Sampler<'s>
    = MultifactorHestonSampler<T, K, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> MultifactorHestonSampler<T, K, S> {
    MultifactorHestonSampler {
      n: self.n,
      s0: self.s0,
      v0: self.v0.map(|x| self.boundary.observed(x)),
      boundary: self.boundary,
      kappa: self.kappa,
      theta: self.theta,
      sigma: self.sigma,
      mu: self.mu,
      dt: self.cgns[0].dt(),
      cgns: self.cgns.clone(),
      seed: self.seed.derive(),
    }
  }

  /// Through the Euler engine for one or two factors, stepped with the spot in one kernel; more
  /// factors stay on the host sampler, since a launch has four shocks and each factor takes two.
  fn sample(&self) -> MultifactorHestonPaths<T, K> {
    if self.device_ready() {
      slots_to_output(self.backend.system_sample(&MultifactorHestonLaunch(self)))
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(
    &self,
    m: usize,
    f: impl Fn(&MultifactorHestonPaths<T, K>) -> R + Sync,
  ) -> Vec<R> {
    if self.device_ready() {
      self
        .backend
        .system_paths_map(&MultifactorHestonLaunch(self), m, |slots| {
          f(&slots_to_output(slots.clone()))
        })
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn device_fallback(&self) -> Option<&'static str> {
    (K > DEVICE_FACTORS).then_some(FACTOR_LIMIT)
  }

  fn sample_par(&self, m: usize) -> Vec<MultifactorHestonPaths<T, K>> {
    if self.device_ready() {
      self
        .backend
        .system_paths(&MultifactorHestonLaunch(self), m)
        .into_iter()
        .map(slots_to_output)
        .collect()
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<MultifactorHestonPaths<T, K>, crate::device::DeviceError> {
    if self.device_ready() {
      Ok(slots_to_output(
        self
          .backend
          .try_system_sample(&MultifactorHestonLaunch(self))?,
      ))
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(
    &self,
    m: usize,
  ) -> Result<Vec<MultifactorHestonPaths<T, K>>, crate::device::DeviceError> {
    if self.device_ready() {
      Ok(
        self
          .backend
          .try_system_paths(&MultifactorHestonLaunch(self), m)?
          .into_iter()
          .map(slots_to_output)
          .collect(),
      )
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }
}

/// Reusable [`MultifactorHeston`] sampling state: one correlated-Gaussian generator per factor
/// and the seed source; per-factor noise is drawn off the owned `seed` in factor order.
#[doc(hidden)]
#[derive(Debug)]
pub struct MultifactorHestonSampler<T: FloatExt, const K: usize, S: SeedExt> {
  n: usize,
  s0: T,
  v0: [T; K],
  kappa: [T; K],
  theta: [T; K],
  sigma: [T; K],
  mu: T,
  dt: T,
  cgns: Vec<Cgns<T>>,
  boundary: VarianceBoundary,
  seed: S,
}

impl<T: FloatExt, const K: usize, S: SeedExt> MultifactorHestonSampler<T, K, S> {
  fn fill_paths(&mut self, s: &mut [T], v: &mut [&mut [T]; K]) {
    let mut carried = self.v0;
    fill_factors(
      s,
      v,
      self.s0,
      &mut carried,
      &self.kappa,
      &self.theta,
      &self.sigma,
      self.mu,
      self.dt,
      &self.cgns,
      self.boundary,
      &self.seed,
    );
  }
}

// Runtime-sized Python inputs and Rust's const-sized host sampler share the same order of draws
// and floating-point operations. A caller supplies the initial variances as scratch storage.
#[inline]
fn fill_factors<T: FloatExt, S: SeedExt, B: crate::device::HostBackend>(
  s: &mut [T],
  v: &mut [&mut [T]],
  s0: T,
  carried: &mut [T],
  kappa: &[T],
  theta: &[T],
  sigma: &[T],
  mu: T,
  dt: T,
  cgns: &[Cgns<T, Unseeded, B>],
  boundary: VarianceBoundary,
  seed: &S,
) {
  if s.is_empty() {
    return;
  }

  s[0] = s0;
  for k in 0..v.len() {
    v[k][0] = carried[k];
  }

  // Pre-sample all factor noises so the inner loop is a tight scalar pass.
  let factor_noises = (0..v.len())
    .map(|k| cgns[k].sample_impl(seed))
    .collect::<Vec<_>>();

  boundary.for_each_step(
    1..s.len(),
    #[inline(always)]
    |i, boundary| {
      let mut sum_sqrt_v_dw = T::zero();
      for k in 0..v.len() {
        let v_prev = v[k][i - 1].max(T::zero());
        sum_sqrt_v_dw += v_prev.sqrt() * factor_noises[k][0][i - 1];
      }
      s[i] = s[i - 1] + mu * s[i - 1] * dt + s[i - 1] * sum_sqrt_v_dw;

      for k in 0..v.len() {
        let (kappa, theta, sigma) = (kappa[k], theta[k], sigma[k]);
        let dw = factor_noises[k][1][i - 1];
        carried[k] = boundary.square_root_step(carried[k], kappa, theta, sigma, dt, dw);
        v[k][i] = boundary.observed(carried[k]);
      }
    },
  );
}

impl<T: FloatExt, const K: usize, S: SeedExt> crate::traits::Sealed
  for MultifactorHestonSampler<T, K, S>
{
}

impl<T: FloatExt, const K: usize, S: SeedExt> PathSampler<T> for MultifactorHestonSampler<T, K, S> {
  type Output = MultifactorHestonPaths<T, K>;

  fn sample_into(&mut self, out: &mut MultifactorHestonPaths<T, K>) {
    let MultifactorHestonPaths { s: s_arr, v: v_arr } = out;
    let s = s_arr
      .as_slice_mut()
      .expect("MultifactorHeston stock output must be contiguous");
    let mut v: [&mut [T]; K] = v_arr.each_mut().map(|arr| {
      arr
        .as_slice_mut()
        .expect("MultifactorHeston variance output must be contiguous")
    });
    self.fill_paths(s, &mut v);
  }

  fn sample(&mut self) -> MultifactorHestonPaths<T, K> {
    let mut s_arr = Array1::<T>::zeros(self.n);
    let mut v_arr: [Array1<T>; K] = std::array::from_fn(|_| Array1::<T>::zeros(self.n));
    {
      let s = s_arr.as_slice_mut().expect("contiguous");
      let mut v: [&mut [T]; K] = v_arr
        .each_mut()
        .map(|arr| arr.as_slice_mut().expect("contiguous"));
      self.fill_paths(s, &mut v);
    }
    MultifactorHestonPaths { s: s_arr, v: v_arr }
  }
}

#[cfg(any(test, feature = "python"))]
mod runtime;

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
#[doc(hidden)]
pub use python::PyMultifactorHeston;

#[cfg(test)]
mod tests;
