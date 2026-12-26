//! Fractional Black–Scholes in closed form, applied pointwise to an [`RlFbm`] path: no Euler step.
//!
//! $$
//! S_t = S_0\\,\exp\\!\left(rt - \tfrac{1}{2}\sigma^2 t^{2H} + \sigma W^H_t\right)
//! $$
//!
//! Solves `dS = rS dt + σS dW^H` under Wick–Itô–Skorokhod integration (Hu & Øksendal 2003).
//!
//! Reference: Bilokon & Wong (2026), §5.1
//! Reference: Hu & Øksendal (2003), IDAQP 6, 1–32, DOI 10.1142/S0219025703001110
//! Reference: Necula (2008), DOI 10.2139/ssrn.1286833

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use super::markov_lift::MarkovLift;
use super::rl_fbm::RlFbm;
use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::noise::gn::Gn;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Fractional Black–Scholes asset path driven by RL-fBM.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RlBlackScholes<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  hurst: T,
  s0: T,
  r: T,
  sigma: T,
  n: usize,
  t: Option<T>,
  degree: Option<usize>,
  seed: S,
  fbm: RlFbm<T>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> RlBlackScholes<T, S> {
  /// Panics unless every parameter is finite, `0 < hurst < 0.5`, `s0 > 0`, `sigma >= 0`, `n >= 2`,
  /// a given `t` is positive and finite, and a given `1 <= degree <= 175`.
  #[must_use]
  pub fn new(
    hurst: T,
    s0: T,
    r: T,
    sigma: T,
    n: usize,
    t: Option<T>,
    degree: Option<usize>,
    seed: S,
  ) -> Self {
    super::check_hurst_finite(hurst);
    super::check_s0_finite(s0);
    Self::check_r(r);
    Self::check_sigma_finite(sigma);
    crate::precondition::check_t(t);
    crate::precondition::check_n(n);
    Self::check_s0(s0);
    Self::check_sigma(sigma);
    Self {
      backend: Cpu,
      hurst,
      s0,
      r,
      sigma,
      n,
      t,
      degree,
      seed,
      fbm: RlFbm::new(hurst, n, t, degree, Unseeded),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> RlBlackScholes<T, S, B> {
  parameter_getters! {
    /// Hurst exponent.
    hurst: T,

    /// Initial spot $S_0$.
    s0: T,

    /// Risk-free rate $r$.
    r: T,

    /// Volatility $\sigma$.
    sigma: T,

    /// Number of simulation points.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Quadrature degree.
    degree: Option<usize>,

    /// Seed strategy.
    seed: &S,
  }

  fn rebuild_lift(&mut self) {
    self.fbm = RlFbm::new(self.hurst, self.n, self.t, self.degree, Unseeded);
  }

  rl_grid_setters!();

  fn check_s0(s0: T) {
    require!(s0 > T::zero(), s0);
  }

  /// Panics unless the value is finite and positive.
  #[must_use]
  pub fn with_s0(mut self, s0: T) -> Self {
    super::check_s0_finite(s0);
    Self::check_s0(s0);
    self.s0 = s0;
    self
  }

  fn check_r(r: T) {
    require!(r.is_finite(), r);
  }

  /// Panics unless the value is finite.
  #[must_use]
  pub fn with_r(mut self, r: T) -> Self {
    Self::check_r(r);
    self.r = r;
    self
  }

  fn check_sigma_finite(sigma: T) {
    require!(sigma.is_finite(), sigma);
  }

  fn check_sigma(sigma: T) {
    require!(sigma >= T::zero(), sigma);
  }

  /// Panics unless the value is finite and nonnegative.
  #[must_use]
  pub fn with_sigma(mut self, sigma: T) -> Self {
    Self::check_sigma_finite(sigma);
    Self::check_sigma(sigma);
    self.sigma = sigma;
    self
  }
}

/// The Euler engine's view: the inner fBm's lift ships as node constants and boundary terms; the
/// family steps it in its second slot, the closed-form spot in the first, the exponent as a curve.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for RlBlackScholes<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::RiemannLiouvilleBlackScholes {
      s0: self.s0,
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

  /// The deterministic exponent `r t - sigma^2 t^{2H} / 2` at each grid point,
  /// the curve the closed form adds the lifted fBm to.
  fn curves(&self) -> Option<Vec<Vec<T>>> {
    let dt = self.t.unwrap_or(T::one()) / T::from_usize_(self.n - 1);
    let two_h = T::from_f64_fast(2.0) * self.hurst;
    let half_sigma_sq = T::from_f64_fast(0.5) * self.sigma * self.sigma;
    Some(vec![
      (0..self.n)
        .map(|i| {
          let t = T::from_usize_(i) * dt;
          self.r * t - half_sigma_sq * t.powf(two_h)
        })
        .collect(),
    ])
  }

  fn lift_spec(&self) -> Option<crate::euler::LiftSpec<'_, T>> {
    let lift = self.fbm.markov().lift();
    Some(crate::euler::LiftSpec {
      decay: lift.exp_neg_x_dt.as_slice().expect("contiguous"),
      weight: lift.we.as_slice().expect("contiguous"),
      drift_scale: lift.one_minus_e_over_x.as_slice().expect("contiguous"),
      drift_boundary: lift.drift_boundary,
      diffusion_boundary: lift.diffusion_boundary,
      x0: T::zero(),
    })
  }

  fn host_sample(&self) -> Array1<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] RlBlackScholes<T, S> { hurst, s0, r, sigma, n, t, degree, seed, fbm } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for RlBlackScholes<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for RlBlackScholes<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = RlBlackScholesSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> RlBlackScholesSampler<T, S> {
    let horizon = self.t.unwrap_or(T::one());
    RlBlackScholesSampler {
      n: self.n,
      s0: self.s0,
      r: self.r,
      sigma: self.sigma,
      dt: horizon / T::from_usize_(self.n - 1),
      two_h: T::from_f64_fast(2.0) * self.hurst,
      half_sigma_sq: T::from_f64_fast(0.5) * self.sigma * self.sigma,
      gn: Gn::<T, S> {
        backend: Cpu,
        n: self.n - 1,
        t: self.t,
        seed: self.seed.derive(),
      },
      markov: self.fbm.markov().clone(),
    }
  }

  /// Through the Euler engine: a device runs the lift and the closed form in its kernel, the host
  /// runs this process's own sampler, chunked as [`ProcessExt`] chunks.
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

/// Reusable [`RlBlackScholes`] sampling state: the cloned RL-fBM [`MarkovLift`] stepper, the
/// Gaussian-increment source and the log-price scalars; each call advances the owned `Gn` stream.
#[doc(hidden)]
#[derive(Debug)]
pub struct RlBlackScholesSampler<T: FloatExt, S: SeedExt> {
  n: usize,
  s0: T,
  r: T,
  sigma: T,
  dt: T,
  two_h: T,
  half_sigma_sq: T,
  gn: Gn<T, S>,
  markov: MarkovLift<T>,
}

impl<T: FloatExt, S: SeedExt> RlBlackScholesSampler<T, S> {
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    let dw = self.gn.sample();
    let fbm = self.markov.simulate(
      T::zero(),
      |_| T::zero(),
      |_| T::one(),
      dw.as_slice().expect("dw contiguous"),
    );

    out[0] = self.s0;
    for i in 1..out.len() {
      let t_i = self.dt * T::from_usize_(i);
      let log_s = self.r * t_i - self.half_sigma_sq * t_i.powf(self.two_h) + self.sigma * fbm[i];
      out[i] = self.s0 * log_s.exp();
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for RlBlackScholesSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for RlBlackScholesSampler<T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("RlBlackScholes output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyRlBlackScholes, RlBlackScholes, "RlBlackScholes",
  sig: (hurst, s0, r, sigma, n, t=None, degree=None, seed=None, dtype=None),
  params: (hurst: f64, s0: f64, r: f64, sigma: f64, n: usize, t: Option<f64>, degree: Option<usize>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::RlBlackScholes;
  use crate::traits::ProcessExt;

  #[test]
  fn positive_path_and_correct_initial_value() {
    let p = RlBlackScholes::new(
      0.3_f64,
      100.0,
      0.05,
      0.2,
      200,
      Some(0.5),
      None,
      Deterministic::new(2),
    );
    let s = p.sample();
    assert_eq!(s[0], 100.0);
    assert!(s.iter().all(|v| *v > 0.0 && v.is_finite()));
  }

  /// With $\sigma = 0$ the process reduces to the deterministic compounding
  /// $S_t = S_0 e^{rt}$; check that the path matches term by term.
  #[test]
  fn zero_vol_matches_deterministic_compounding() {
    let s0 = 300.0;
    let r = 0.05;
    let n = 128;
    let t = 1.0;
    let p = RlBlackScholes::<f64>::new(0.2, s0, r, 0.0, n, Some(t), None, Unseeded);
    let s = p.sample();
    let dt = t / (n as f64 - 1.0);
    for i in 0..n {
      let expected = s0 * (r * dt * i as f64).exp();
      let rel = (s[i] - expected).abs() / expected;
      assert!(rel < 1e-12, "i={i} got={} expected={expected}", s[i]);
    }
  }

  /// The expected value of the terminal price under fBS is
  /// $\mathbb{E}\[S_T\] = S_0 e^{rT}$ (Hu–Øksendal 2003 Cor. 4.4). Monte Carlo.
  #[test]
  fn terminal_expectation_matches_risk_neutral_forward() {
    let s0 = 100.0_f64;
    let r = 0.05_f64;
    let t = 0.5_f64;
    let sigma = 0.2_f64;
    let samples = 4_000_usize;
    let mut sum = 0.0_f64;
    for k in 0..samples {
      let p = RlBlackScholes::new(
        0.25_f64,
        s0,
        r,
        sigma,
        128,
        Some(t),
        Some(35),
        Deterministic::new(10_000 + k as u64),
      );
      sum += *p.sample().last().unwrap();
    }
    let empirical = sum / samples as f64;
    let expected = s0 * (r * t).exp();
    let rel = (empirical - expected).abs() / expected;
    assert!(
      rel < 0.05,
      "empirical={empirical} expected={expected} rel={rel}"
    );
  }
}
