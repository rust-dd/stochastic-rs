//! Duffie–Kan two-factor affine short-rate model, without jumps.
//!
//! $$
//! dX_t=K(\Theta-X_t)dt+\sqrt{A+BX_t}\\,dW_t,\quad r_t=\ell_0+\ell^\top X_t
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

mod parameters;

pub use parameters::DuffieKanFactor;
pub use parameters::DuffieKanLoading;

use crate::device::Cpu;
use crate::noise::cgns::Cgns;
use crate::params::TimeGrid;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Duffie–Kan two-factor model without jumps: `a1..c2` and `alpha`, `beta`, `gamma` are the
/// numeric form of the module's `K(Θ-X)dt+√(A+BX)dW`; each field's doc names its term.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DuffieKan<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  alpha: T,
  beta: T,
  gamma: T,
  rho: T,
  a1: T,
  b1: T,
  c1: T,
  sigma1: T,
  a2: T,
  b2: T,
  c2: T,
  sigma2: T,
  n: usize,
  r0: Option<T>,
  x0: Option<T>,
  t: Option<T>,
  seed: S,
  cgns: Cgns<T>,
  backend: B,
}

impl<T: FloatExt, S: SeedExt> DuffieKan<T, S> {
  /// Panics unless `-1 <= rho <= 1`, `n >= 2`, a given `t` is positive and finite, and every
  /// parameter is finite.
  pub fn new(
    alpha: T,
    beta: T,
    gamma: T,
    rho: T,
    a1: T,
    b1: T,
    c1: T,
    sigma1: T,
    a2: T,
    b2: T,
    c2: T,
    sigma2: T,
    n: usize,
    r0: Option<T>,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    Self::from_factors(
      DuffieKanLoading {
        alpha,
        beta,
        gamma,
        rho,
      },
      DuffieKanFactor {
        a: a1,
        b: b1,
        c: c1,
        sigma: sigma1,
        initial: r0,
      },
      DuffieKanFactor {
        a: a2,
        b: b2,
        c: c2,
        sigma: sigma2,
        initial: x0,
      },
      TimeGrid {
        points: n,
        horizon: t,
      },
      seed,
    )
  }

  /// Groups the short-rate and auxiliary equations with their initial values.
  /// Panics under the same conditions as [`Self::new`].
  ///
  /// ```
  /// use stochastic_rs_core::simd_rng::Unseeded;
  /// use stochastic_rs_stochastic::interest::duffie_kan::{DuffieKan, DuffieKanFactor, DuffieKanLoading};
  /// use stochastic_rs_stochastic::params::TimeGrid;
  /// use stochastic_rs_stochastic::ProcessExt;
  ///
  /// let loading = DuffieKanLoading { alpha: 0.1, beta: 0.5, gamma: 0.0, rho: -0.3 };
  /// let rate = DuffieKanFactor { a: -0.5, b: 0.1, c: 0.02, sigma: 0.1, initial: Some(0.03) };
  /// let aux = DuffieKanFactor { a: 0.0, b: -0.8, c: 0.0, sigma: 0.2, initial: None };
  /// let grid = TimeGrid::new(32, Some(1.0));
  /// let [r, x] = DuffieKan::from_factors(loading, rate, aux, grid, Unseeded).sample();
  /// assert_eq!((r.len(), x.len()), (32, 32));
  /// assert_eq!((r[0], x[0]), (0.03, 0.0));
  /// ```
  pub fn from_factors(
    loading: DuffieKanLoading<T>,
    rate: DuffieKanFactor<T>,
    auxiliary: DuffieKanFactor<T>,
    grid: TimeGrid<T>,
    seed: S,
  ) -> Self {
    let DuffieKanLoading {
      alpha,
      beta,
      gamma,
      rho,
    } = loading;
    let DuffieKanFactor {
      a: a1,
      b: b1,
      c: c1,
      sigma: sigma1,
      initial: r0,
    } = rate;
    let DuffieKanFactor {
      a: a2,
      b: b2,
      c: c2,
      sigma: sigma2,
      initial: x0,
    } = auxiliary;
    let TimeGrid {
      points: n,
      horizon: t,
    } = grid;
    Self::check_alpha(alpha);
    Self::check_beta(beta);
    Self::check_gamma(gamma);
    Self::check_rho(rho);
    Self::check_a1(a1);
    Self::check_b1(b1);
    Self::check_c1(c1);
    Self::check_sigma1(sigma1);
    Self::check_a2(a2);
    Self::check_b2(b2);
    Self::check_c2(c2);
    Self::check_sigma2(sigma2);
    check_n(n);
    Self::check_r0(r0);
    Self::check_x0(x0);
    check_t(t);
    Self {
      backend: Cpu,
      alpha,
      beta,
      gamma,
      rho,
      a1,
      b1,
      c1,
      sigma1,
      a2,
      b2,
      c2,
      sigma2,
      n,
      r0,
      x0,
      t,
      seed,
      cgns: Cgns::new(rho, n - 1, t, Unseeded),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> DuffieKan<T, S, B> {
  parameter_getters! {
    /// Loading on `r_t` inside the shared diffusion scale `alpha*r + beta*x + gamma`, which
    /// `sigma1` and `sigma2` scale again.
    alpha: T,

    /// Diffusion-loading coefficient on `x_t`, shared between both factors'
    /// diffusion scaling.
    beta: T,

    /// Diffusion-loading intercept (constant term), shared between both
    /// factors' diffusion scaling.
    gamma: T,

    /// Instantaneous correlation ρ between the two driving Brownian motions
    /// `dW1`/`dW2`.
    rho: T,

    /// Coefficient of `r_t` in r's own drift (factor-1 equation).
    a1: T,

    /// Coefficient of `x_t` in r's drift (cross-factor coupling,
    /// factor-1 equation).
    b1: T,

    /// Constant drift intercept for r's equation (factor-1 equation).
    c1: T,

    /// Diffusion scale multiplying r's shared affine loading
    /// (factor-1 equation).
    sigma1: T,

    /// Coefficient of `r_t` in x's drift (cross-factor coupling,
    /// factor-2 equation).
    a2: T,

    /// Coefficient of `x_t` in x's own drift (factor-2 equation).
    b2: T,

    /// Constant drift intercept for x's equation (factor-2 equation).
    c2: T,

    /// Diffusion scale multiplying x's shared affine loading
    /// (factor-2 equation).
    sigma2: T,

    /// Number of points sampled along each of the `r`/`x` paths.
    n: usize,

    /// Initial short rate r₀; `None` starts at zero.
    r0: Option<T>,

    /// Initial value; `None` starts at zero.
    /// Of the auxiliary factor; the short rate starts at `r0`.
    x0: Option<T>,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  fn check_alpha(alpha: T) {
    require!(alpha.is_finite(), alpha);
  }

  fn check_beta(beta: T) {
    require!(beta.is_finite(), beta);
  }

  fn check_gamma(gamma: T) {
    require!(gamma.is_finite(), gamma);
  }

  fn check_rho(rho: T) {
    require!(rho.is_finite(), rho);
  }

  fn check_a1(a1: T) {
    require!(a1.is_finite(), a1);
  }

  fn check_b1(b1: T) {
    require!(b1.is_finite(), b1);
  }

  fn check_c1(c1: T) {
    require!(c1.is_finite(), c1);
  }

  fn check_sigma1(sigma1: T) {
    require!(sigma1.is_finite(), sigma1);
  }

  fn check_a2(a2: T) {
    require!(a2.is_finite(), a2);
  }

  fn check_b2(b2: T) {
    require!(b2.is_finite(), b2);
  }

  fn check_c2(c2: T) {
    require!(c2.is_finite(), c2);
  }

  fn check_sigma2(sigma2: T) {
    require!(sigma2.is_finite(), sigma2);
  }

  fn check_r0(r0: Option<T>) {
    require!(r0.is_none_or(|v| v.is_finite()), r0);
  }

  fn check_x0(x0: Option<T>) {
    require!(x0.is_none_or(|v| v.is_finite()), x0);
  }

  /// Replace `alpha`; panics unless `alpha` is finite.
  pub fn with_alpha(mut self, alpha: T) -> Self {
    Self::check_alpha(alpha);
    self.alpha = alpha;
    self
  }

  /// Replace `beta`; panics unless `beta` is finite.
  pub fn with_beta(mut self, beta: T) -> Self {
    Self::check_beta(beta);
    self.beta = beta;
    self
  }

  /// Replace `gamma`; panics unless `gamma` is finite.
  pub fn with_gamma(mut self, gamma: T) -> Self {
    Self::check_gamma(gamma);
    self.gamma = gamma;
    self
  }

  /// Replace `rho` and rebuild the correlated-Gaussian generator `cgns`, which would otherwise
  /// keep the old correlation; panics unless `-1 <= rho <= 1`.
  pub fn with_rho(mut self, rho: T) -> Self {
    Self::check_rho(rho);
    self.rho = rho;
    self.cgns = Cgns::new(rho, self.n - 1, self.t, Unseeded);
    self
  }

  /// Replace `a1`; panics unless `a1` is finite.
  pub fn with_a1(mut self, a1: T) -> Self {
    Self::check_a1(a1);
    self.a1 = a1;
    self
  }

  /// Replace `b1`; panics unless `b1` is finite.
  pub fn with_b1(mut self, b1: T) -> Self {
    Self::check_b1(b1);
    self.b1 = b1;
    self
  }

  /// Replace `c1`; panics unless `c1` is finite.
  pub fn with_c1(mut self, c1: T) -> Self {
    Self::check_c1(c1);
    self.c1 = c1;
    self
  }

  /// Replace `sigma1`; panics unless `sigma1` is finite.
  pub fn with_sigma1(mut self, sigma1: T) -> Self {
    Self::check_sigma1(sigma1);
    self.sigma1 = sigma1;
    self
  }

  /// Replace `a2`; panics unless `a2` is finite.
  pub fn with_a2(mut self, a2: T) -> Self {
    Self::check_a2(a2);
    self.a2 = a2;
    self
  }

  /// Replace `b2`; panics unless `b2` is finite.
  pub fn with_b2(mut self, b2: T) -> Self {
    Self::check_b2(b2);
    self.b2 = b2;
    self
  }

  /// Replace `c2`; panics unless `c2` is finite.
  pub fn with_c2(mut self, c2: T) -> Self {
    Self::check_c2(c2);
    self.c2 = c2;
    self
  }

  /// Replace `sigma2`; panics unless `sigma2` is finite.
  pub fn with_sigma2(mut self, sigma2: T) -> Self {
    Self::check_sigma2(sigma2);
    self.sigma2 = sigma2;
    self
  }

  /// Replace `r0`; panics unless `r0` is finite.
  pub fn with_r0(mut self, r0: Option<T>) -> Self {
    Self::check_r0(r0);
    self.r0 = r0;
    self
  }

  /// Replace `x0`; panics unless `x0` is finite.
  pub fn with_x0(mut self, x0: Option<T>) -> Self {
    Self::check_x0(x0);
    self.x0 = x0;
    self
  }

  /// Replace `n`, the grid points along the path, and rebuild the correlated-Gaussian generator,
  /// whose length and step size derive from it; panics unless `n >= 2`.
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.cgns = Cgns::new(self.rho, n - 1, self.t, Unseeded);
    self
  }

  /// Replace the horizon `t` and rebuild the correlated-Gaussian generator, whose step size
  /// derives from it; panics unless `t`, when given, is positive and finite.
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.cgns = Cgns::new(self.rho, self.n - 1, t, Unseeded);
    self
  }

  /// Replace the seed strategy's value.
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}

/// The Euler engine's view of the Duffie-Kan model. Both factors share one
/// affine volatility, which the step binds once.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for DuffieKan<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::DuffieKan {
      a1: self.a1,
      b1: self.b1,
      c1: self.c1,
      sigma1: self.sigma1,
      a2: self.a2,
      b2: self.b2,
      c2: self.c2,
      sigma2: self.sigma2,
      alpha: self.alpha,
      beta: self.beta,
      gamma: self.gamma,
      rho: self.rho,
    }
  }

  fn initial_state(&self) -> [T; 4] {
    [
      self.r0.unwrap_or(T::zero()),
      self.x0.unwrap_or(T::zero()),
      T::zero(),
      T::zero(),
    ]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The correlated-noise source divides the horizon by the number of points,
  /// not by the number of steps, so the device steps by that same amount.
  fn time_step(&self) -> T {
    self.cgns.dt()
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }
}

backend_switch!([T: FloatExt, S: SeedExt] DuffieKan<T, S> { alpha, beta, gamma, rho, a1, b1, c1, sigma1, a2, b2, c2, sigma2, n, r0, x0, t, seed, cgns } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for DuffieKan<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for DuffieKan<T, S, B>
{
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = DuffieKanSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> DuffieKanSampler<T, S> {
    DuffieKanSampler {
      n: self.n,
      r0: self.r0.unwrap_or(T::zero()),
      x0: self.x0.unwrap_or(T::zero()),
      alpha: self.alpha,
      beta: self.beta,
      gamma: self.gamma,
      a1: self.a1,
      b1: self.b1,
      c1: self.c1,
      sigma1: self.sigma1,
      a2: self.a2,
      b2: self.b2,
      c2: self.c2,
      sigma2: self.sigma2,
      dt: self.cgns.dt(),
      cgns: self.cgns,
      seed: self.seed.derive(),
    }
  }

  routed_sampling!(system direct);
}

/// Reusable [`DuffieKan`] sampling state: it owns the correlated-Gaussian generator and the
/// seed source, so a Monte-Carlo loop reuses both output buffers.
#[doc(hidden)]
#[derive(Debug)]
pub struct DuffieKanSampler<T: FloatExt, S: SeedExt> {
  n: usize,
  r0: T,
  x0: T,
  alpha: T,
  beta: T,
  gamma: T,
  a1: T,
  b1: T,
  c1: T,
  sigma1: T,
  a2: T,
  b2: T,
  c2: T,
  sigma2: T,
  dt: T,
  cgns: Cgns<T>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> DuffieKanSampler<T, S> {
  fn fill_paths(&mut self, r: &mut [T], x: &mut [T]) {
    if self.n == 0 {
      return;
    }
    let dt = self.dt;
    let [cgn1, cgn2] = &self.cgns.sample_impl(&self.seed);

    r[0] = self.r0;
    x[0] = self.x0;

    for i in 1..self.n {
      r[i] = r[i - 1]
        + (self.a1 * r[i - 1] + self.b1 * x[i - 1] + self.c1) * dt
        + self.sigma1 * (self.alpha * r[i - 1] + self.beta * x[i - 1] + self.gamma) * cgn1[i - 1];
      x[i] = x[i - 1]
        + (self.a2 * r[i - 1] + self.b2 * x[i - 1] + self.c2) * dt
        + self.sigma2 * (self.alpha * r[i - 1] + self.beta * x[i - 1] + self.gamma) * cgn2[i - 1];
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for DuffieKanSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for DuffieKanSampler<T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [r_arr, x_arr] = out;
    let r = r_arr
      .as_slice_mut()
      .expect("DuffieKan output must be contiguous");
    let x = x_arr
      .as_slice_mut()
      .expect("DuffieKan output must be contiguous");
    self.fill_paths(r, x);
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    let mut r = Array1::<T>::zeros(self.n);
    let mut x = Array1::<T>::zeros(self.n);
    self.fill_paths(
      r.as_slice_mut().expect("contiguous"),
      x.as_slice_mut().expect("contiguous"),
    );
    [r, x]
  }
}

py_process_2x1d!(PyDuffieKan, DuffieKan, "DuffieKan",
  sig: (alpha, beta, gamma_, rho, a1, b1, c1, sigma1, a2, b2, c2, sigma2, n, r0=None, x0=None, t=None, seed=None, dtype=None),
  params: (alpha: f64, beta: f64, gamma_: f64, rho: f64, a1: f64, b1: f64, c1: f64, sigma1: f64, a2: f64, b2: f64, c2: f64, sigma2: f64, n: usize, r0: Option<f64>, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests;
