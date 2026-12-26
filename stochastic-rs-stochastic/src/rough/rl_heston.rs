//! Rough Heston with a hybrid Markov lift and a joint quadratic-exponential variance step.
//!
//! $$
//! \begin{aligned}
//! dS_t &= \mu S_t\\,dt + \sqrt{V_t}\\,S_t\\,dW^s_t,\qquad d\langle W^s, W^v\rangle_t = \rho\\,dt \\\\
//! V_t &= V_0 + \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} \kappa(\theta - V_s)\\,ds +
//! \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} \nu\sqrt{V_s}\\,dW^v_s
//! \end{aligned}
//! $$
//!
//! For a positive frozen mean the quadratic-exponential step matches the cell’s first two
//! moments. A nonpositive mean gives zero variance for that step.
//! The same innovation drives the correlated Euler spot and the lift of older cell averages.
//!
//! Reference: Gatheral (2022), Risk, February, pp. 1–6, Lemma 1, DOI 10.2139/ssrn.3876680
//! Reference: El Euch & Rosenbaum (2019), Math. Finance 29, 3–38, DOI 10.1111/mafi.12173

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use self::hybrid::HybridLift;
use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

mod hybrid;

/// Rough Heston with Volterra–CIR variance and a joint variance and spot step.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RlHeston<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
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
  degree: Option<usize>,
  seed: S,
  hybrid: HybridLift<T>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> RlHeston<T, S> {
  /// Panics unless every parameter is finite, `0 < hurst < 0.5`, `|rho| <= 1`, `n >= 2`, a given
  /// `t` is positive and finite, a given `1 <= degree <= 175` and `kappa, theta, nu, v0 >= 0`.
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
    degree: Option<usize>,
    seed: S,
  ) -> Self {
    super::check_hurst_finite(hurst);
    super::check_s0_finite(s0);
    Self::check_v0_finite(v0);
    super::check_kappa_finite(kappa);
    Self::check_theta_finite(theta);
    super::check_nu_finite(nu);
    Self::check_rho_finite(rho);
    super::check_mu_finite(mu);
    Self::check_kappa(kappa);
    Self::check_theta(theta);
    Self::check_nu(nu);
    Self::check_v0(v0);
    Self::check_rho(rho);
    Self {
      backend: Cpu,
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
      degree,
      seed,
      hybrid: HybridLift::new(hurst, n, t, degree),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> RlHeston<T, S, B> {
  parameter_getters! {
    /// Hurst exponent $H \in (0, 1/2)$ of the variance kernel.
    hurst: T,

    /// Initial spot.
    s0: T,

    /// Initial variance.
    v0: T,

    /// Variance mean-reversion speed $\kappa$.
    kappa: T,

    /// Long-run variance $\theta$.
    theta: T,

    /// Volatility of variance $\nu$.
    nu: T,

    /// Correlation between $W^s$ and $W^v$.
    rho: T,

    /// Asset drift $\mu$ (risk-free rate under $\mathbb{Q}$).
    mu: T,

    /// Number of simulation points.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Number of history factors. Use the logarithmic default for accuracy on refined grids.
    /// A small fixed degree gives a coarse approximation to the older cells.
    degree: Option<usize>,

    /// Seed strategy.
    seed: &S,
  }

  fn rebuild_lift(&mut self) {
    self.hybrid = HybridLift::new(self.hurst, self.n, self.t, self.degree);
  }

  rl_grid_setters!();

  /// Panics unless the value is finite.
  #[must_use]
  pub fn with_s0(mut self, s0: T) -> Self {
    super::check_s0_finite(s0);
    self.s0 = s0;
    self
  }

  fn check_v0_finite(v0: T) {
    require!(v0.is_finite(), v0);
  }

  fn check_v0(v0: T) {
    require!(v0 >= T::zero(), v0);
  }

  /// Panics unless the value is finite and nonnegative.
  #[must_use]
  pub fn with_v0(mut self, v0: T) -> Self {
    Self::check_v0_finite(v0);
    Self::check_v0(v0);
    self.v0 = v0;
    self
  }

  fn check_kappa(kappa: T) {
    require!(kappa >= T::zero(), kappa);
  }

  /// Panics unless the value is finite and nonnegative.
  #[must_use]
  pub fn with_kappa(mut self, kappa: T) -> Self {
    super::check_kappa_finite(kappa);
    Self::check_kappa(kappa);
    self.kappa = kappa;
    self
  }

  fn check_theta_finite(theta: T) {
    require!(theta.is_finite(), theta);
  }

  fn check_theta(theta: T) {
    require!(theta >= T::zero(), theta);
  }

  /// Panics unless the value is finite and nonnegative.
  #[must_use]
  pub fn with_theta(mut self, theta: T) -> Self {
    Self::check_theta_finite(theta);
    Self::check_theta(theta);
    self.theta = theta;
    self
  }

  fn check_nu(nu: T) {
    require!(nu >= T::zero(), nu);
  }

  /// Panics unless the value is finite and nonnegative.
  #[must_use]
  pub fn with_nu(mut self, nu: T) -> Self {
    super::check_nu_finite(nu);
    Self::check_nu(nu);
    self.nu = nu;
    self
  }

  fn check_rho_finite(rho: T) {
    require!(rho.is_finite(), rho);
  }

  fn check_rho(rho: T) {
    require!((-T::one()..=T::one()).contains(&rho), rho);
  }

  /// Panics unless `-1 <= rho <= 1`.
  #[must_use]
  pub fn with_rho(mut self, rho: T) -> Self {
    Self::check_rho_finite(rho);
    Self::check_rho(rho);
    self.rho = rho;
    self
  }

  /// Panics unless the value is finite.
  #[must_use]
  pub fn with_mu(mut self, mu: T) -> Self {
    super::check_mu_finite(mu);
    self.mu = mu;
    self
  }
}

/// The device carries the last corrected increment in a third, unreported state slot.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for RlHeston<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::HestonSpec::RiemannLiouvilleHeston {
      mu: self.mu,
      kappa: self.kappa,
      theta: self.theta,
      nu: self.nu,
      rho: self.rho,
      cell_mean: self.hybrid.mean,
      correlation: self.hybrid.correlation,
      bridge: self.hybrid.bridge,
    }
    .into()
  }

  fn initial_state(&self) -> [T; 4] {
    [self.s0, self.v0.max(T::zero()), T::zero(), T::zero()]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  fn time_step(&self) -> T {
    self.t.unwrap_or(T::one()) / T::from_usize_(self.n - 1)
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn lift_spec(&self) -> Option<crate::euler::LiftSpec<'_, T>> {
    let lift = &self.hybrid;
    // The device reads history before updating it. Add the latest increment at the
    // boundary, then store decay × (history + increment) for the next step.
    let decay = lift.decay.as_slice().expect("contiguous");
    Some(crate::euler::LiftSpec {
      decay,
      weight: lift.weight.as_slice().expect("contiguous"),
      drift_scale: decay,
      drift_boundary: lift.weight.sum(),
      diffusion_boundary: T::zero(),
      x0: self.v0.max(T::zero()),
    })
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] RlHeston<T, S> { hurst, s0, v0, kappa, theta, nu, rho, mu, n, t, degree, seed, hybrid } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for RlHeston<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for RlHeston<T, S, B>
{
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = RlHestonSampler<'s, T, S>
  where
    Self: 's;

  fn sampler(&self) -> RlHestonSampler<'_, T, S> {
    let hybrid = &self.hybrid;
    RlHestonSampler {
      n: self.n,
      s0: self.s0,
      v0: self.v0.max(T::zero()),
      kappa: self.kappa,
      theta: self.theta,
      nu: self.nu,
      mu: self.mu,
      dt: hybrid.dt,
      rho: self.rho,
      state: hybrid.state(),
      hybrid,
      bridge: Array1::zeros(self.n - 1),
      seed: self.seed.derive(),
    }
  }

  fn sample(&self) -> [Array1<T>; 2] {
    self.backend.system_sample(self)
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&[Array1<T>; 2]) -> R + Sync) -> Vec<R> {
    self.backend.system_paths_map(self, m, f)
  }

  fn sample_par(&self, m: usize) -> Vec<[Array1<T>; 2]> {
    self.backend.system_paths(self, m)
  }

  fn try_sample(&self) -> Result<[Array1<T>; 2], crate::device::DeviceError> {
    self.backend.try_system_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<[Array1<T>; 2]>, crate::device::DeviceError> {
    self.backend.try_system_paths(self, m)
  }
}

/// One set of reusable lift factors and bridge increments per path chunk.
#[doc(hidden)]
#[derive(Debug)]
pub struct RlHestonSampler<'a, T: FloatExt, S: SeedExt> {
  n: usize,
  s0: T,
  v0: T,
  kappa: T,
  theta: T,
  nu: T,
  mu: T,
  dt: T,
  rho: T,
  hybrid: &'a HybridLift<T>,
  state: Array1<T>,
  bridge: Array1<T>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> RlHestonSampler<'_, T, S> {
  fn fill_paths(&mut self, s: &mut [T], v_out: &mut [T]) {
    if self.n == 0 {
      return;
    }
    let dt = self.dt;
    let normal = SimdNormal::new(T::zero(), dt.sqrt());
    let mut spot = normal.seeded(&self.seed);
    let mut variance = normal.seeded(&self.seed);
    spot.fill_slice(&mut s[1..]);
    variance.fill_slice(&mut v_out[1..]);
    // Continue the second Gaussian stream for the bridge, keeping two seed draws per path.
    let bridge = self.bridge.as_slice_mut().expect("contiguous");
    variance.fill_slice(bridge);
    let state = self.state.as_slice_mut().expect("contiguous");
    state.fill(T::zero());

    let orthogonal = (T::one() - self.rho.powi(2)).sqrt();
    let projection = dt.sqrt() * self.hybrid.correlation;
    let normalization = dt.sqrt().recip();
    let sigma = self.nu * self.hybrid.mean * dt.sqrt() / self.hybrid.correlation;
    let mut previous = T::zero();
    s[0] = self.s0;
    v_out[0] = self.v0;
    for i in 1..self.n {
      let v = v_out[i - 1];
      let root = v.sqrt();
      let dw_s = s[i];
      let dw_v = self.rho * dw_s + orthogonal * v_out[i];
      let drift = self.kappa * (self.theta - v) * dt;
      let history = self.hybrid.history(state, previous);
      let mean = self.v0 + history + self.hybrid.mean * drift;
      let z = normalization * (self.hybrid.correlation * dw_v + self.hybrid.bridge * bridge[i - 1]);
      let (next, change) = hybrid::qe(mean, sigma * root, z);
      // Replace only the cell's standardized shock, retaining the orthogonal Gaussian residual.
      let adjustment = projection * change;
      previous = drift + self.nu * root * (dw_v + adjustment);
      v_out[i] = next;
      s[i] = s[i - 1] + self.mu * s[i - 1] * dt + s[i - 1] * root * (dw_s + self.rho * adjustment);
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for RlHestonSampler<'_, T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for RlHestonSampler<'_, T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [s, v] = out;
    self.fill_paths(
      s.as_slice_mut()
        .expect("RlHeston output must be contiguous"),
      v.as_slice_mut()
        .expect("RlHeston output must be contiguous"),
    );
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    let mut s = Array1::<T>::zeros(self.n);
    let mut v = Array1::<T>::zeros(self.n);
    self.fill_paths(
      s.as_slice_mut().expect("contiguous"),
      v.as_slice_mut().expect("contiguous"),
    );
    [s, v]
  }
}

py_process_2x1d!(PyRlHeston, RlHeston, "RlHeston",
  sig: (hurst, s0, v0, kappa, theta, nu, rho, mu, n, t=None, degree=None, seed=None, dtype=None),
  params: (hurst: f64, s0: f64, v0: f64, kappa: f64, theta: f64, nu: f64, rho: f64, mu: f64, n: usize, t: Option<f64>, degree: Option<usize>),
  device
);

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::RlHeston;
  use crate::traits::ProcessExt;

  #[test]
  #[should_panic(expected = "n must satisfy `n >= 2`, got n = 1")]
  fn rejects_too_short_grid() {
    let _ = RlHeston::<f64>::new(
      0.3,
      100.0,
      0.04,
      1.0,
      0.04,
      0.5,
      -0.5,
      0.0,
      1,
      Some(1.0),
      None,
      Unseeded,
    );
  }

  #[test]
  fn variance_stays_non_negative() {
    let p = RlHeston::new(
      0.12_f64,
      100.0,
      0.04,
      0.1,
      0.3156,
      0.0331,
      -0.681,
      0.0,
      256,
      Some(1.0),
      None,
      Deterministic::new(11),
    );
    let [s, v] = p.sample();
    assert!(v.iter().all(|x| *x >= 0.0));
    assert!(s.iter().all(|x| x.is_finite()));
  }

  #[test]
  fn paths_have_the_grid_length_and_a_non_negative_variance() {
    let p = RlHeston::new(
      0.12_f64,
      100.0,
      0.04,
      0.1,
      0.3156,
      0.0331,
      -0.681,
      0.0,
      64,
      Some(1.0),
      Some(25),
      Deterministic::new(17),
    );
    let paths = p.sample_par(13);
    assert_eq!(paths.len(), 13);
    for [spot, variance] in &paths {
      assert_eq!((spot.len(), variance.len()), (64, 64));
      assert!(variance.iter().all(|x| *x >= 0.0));
      assert!(spot.iter().all(|x| x.is_finite()));
    }
  }

  #[test]
  fn heston_limit_h_half_asymptotic_variance_is_finite() {
    let p = RlHeston::new(
      0.49_f64,
      100.0,
      0.04,
      1.0,
      0.04,
      0.3,
      -0.5,
      0.0,
      512,
      Some(1.0),
      None,
      Deterministic::new(3),
    );
    let [_s, v] = p.sample();
    let mean: f64 = v.iter().sum::<f64>() / v.len() as f64;
    assert!(
      mean > 0.0 && mean < 1.0,
      "mean variance out of sanity range: {mean}"
    );
  }

  /// The module doc calls this quantity ν, so the field is `nu`; a larger ν must widen the
  /// simulated variance dispersion.
  #[test]
  fn rl_heston_nu_drives_variance_dispersion() {
    let small = RlHeston::new(
      0.12_f64,
      100.0,
      0.04,
      0.5,
      0.04,
      0.05,
      -0.3,
      0.0,
      256,
      Some(1.0),
      None,
      Deterministic::new(11),
    );
    let large = RlHeston::new(
      0.12_f64,
      100.0,
      0.04,
      0.5,
      0.04,
      0.5,
      -0.3,
      0.0,
      256,
      Some(1.0),
      None,
      Deterministic::new(11),
    );
    assert_eq!(small.nu, 0.05);
    assert_eq!(large.nu, 0.5);

    let variance = |x: &Array1<f64>| {
      let mean = x.iter().sum::<f64>() / x.len() as f64;
      x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64
    };

    let [_s_small, v_small] = small.sample();
    let [_s_large, v_large] = large.sample();
    assert!(
      variance(&v_large) > variance(&v_small),
      "larger nu must widen variance dispersion"
    );
  }
}

#[cfg(test)]
mod moments;
