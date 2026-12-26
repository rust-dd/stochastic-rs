//! CGMY on a CIR clock: `rho` is a loading on `v_t`, not a correlation, and may leave [-1, 1].
//! `Z` is Kim's standard CGMY process, mean zero and unit variance, independent of `v`.
//!
//! $$
//! L_t = Z_{V_t} + \rho v_t, \quad V_t = \int_0^t v_s ds,\qquad
//! dv_t=\kappa(\eta-v_t)dt+\zeta\sqrt{v_t}dW_t.
//! $$
//!
//! $$
//! \hat L\_{t\_m}=Y\_{t\_m}+\rho v\_{t\_m},\quad
//! E\\,e^{iu(Y\_{t\_m}-Y\_{t\_{m-1}})}\big|\_v=e^{v\_{t\_{m-1}}\Delta t\\,\psi(u)},\quad
//! \psi(u)=\frac{iu(\lambda\_+^{\alpha-1}-\lambda\_-^{\alpha-1})}
//! {(\alpha-1)(\lambda\_+^{\alpha-2}+\lambda\_-^{\alpha-2})}
//! +\frac{(\lambda\_+-iu)^\alpha-\lambda\_+^\alpha+(\lambda\_-+iu)^\alpha-\lambda\_-^\alpha}
//! {\alpha(\alpha-1)(\lambda\_+^{\alpha-2}+\lambda\_-^{\alpha-2})}
//! $$
//!
//! Reference: Kim (2021), JRFM 14(2), 77, eq. (3), (7)–(9), Algorithm 1, DOI 10.3390/jrfm14020077
//! Reference: Glasserman (2003), §3.4.1 (the exact CIR step), DOI 10.1007/978-0-387-21617-1

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::special::expm1_over;
use stochastic_rs_distributions::special::gamma;

use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

mod device;
mod remainder;
mod sampler;
#[cfg(test)]
mod tests;

use remainder::StepRemainder;
pub use sampler::SvcgmySampler;

/// Cgmy Stochastic Volatility process (CGMYSV)
///
/// Reference: Kim (2021), JRFM 14(2), 77, Algorithm 1, DOI 10.3390/jrfm14020077
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Svcgmy<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Positive tempering parameter λ+ > 0
  pub lambda_plus: T,
  /// Negative tempering parameter λ− > 0
  pub lambda_minus: T,
  /// Activity parameter α (0 < α < 2)
  pub alpha: T,
  /// Cir mean reversion κ > 0
  pub kappa: T,
  /// Cir long-term level η >= 0
  pub eta: T,
  /// Cir vol-of-vol ζ > 0
  pub zeta: T,
  /// Loading parameter ρ
  pub rho: T,
  /// Grid points sampled along the path; `dt = t / (n − 1)`.
  pub n: usize,
  /// Series terms; the rest enter each step as a normal of their mean and variance, so the two
  /// moments hold at any `j` and the law's shape once the last term is small.
  pub j: usize,
  /// Initial value; `None` starts at zero.
  pub x0: Option<T>,
  /// Initial variance.
  pub v0: T,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> Svcgmy<T, S> {
  /// Panics unless every parameter is finite, `lambda_plus`, `lambda_minus`, `kappa`, `zeta` are
  /// positive, `0 < alpha < 2`, `eta, v0 >= 0`, `n >= 2` and a given `t` is positive and finite.
  pub fn new(
    lambda_plus: T,
    lambda_minus: T,
    alpha: T,
    kappa: T,
    eta: T,
    zeta: T,
    rho: T,
    n: usize,
    j: usize,
    x0: Option<T>,
    v0: T,
    t: Option<T>,
    seed: S,
  ) -> Self {
    assert!(
      lambda_plus.is_finite(),
      "lambda_plus must satisfy `lambda_plus.is_finite()`, got lambda_plus = {lambda_plus:?}"
    );
    assert!(
      lambda_minus.is_finite(),
      "lambda_minus must satisfy `lambda_minus.is_finite()`, got lambda_minus = {lambda_minus:?}"
    );
    assert!(
      alpha.is_finite(),
      "alpha must satisfy `alpha.is_finite()`, got alpha = {alpha:?}"
    );
    assert!(
      kappa.is_finite(),
      "kappa must satisfy `kappa.is_finite()`, got kappa = {kappa:?}"
    );
    assert!(
      eta.is_finite(),
      "eta must satisfy `eta.is_finite()`, got eta = {eta:?}"
    );
    assert!(
      zeta.is_finite(),
      "zeta must satisfy `zeta.is_finite()`, got zeta = {zeta:?}"
    );
    assert!(
      rho.is_finite(),
      "rho must satisfy `rho.is_finite()`, got rho = {rho:?}"
    );
    assert!(
      x0.is_none_or(|v| v.is_finite()),
      "x0 must satisfy `x0.is_none_or(|v| v.is_finite())`, got x0 = {x0:?}"
    );
    assert!(
      v0.is_finite(),
      "v0 must satisfy `v0.is_finite()`, got v0 = {v0:?}"
    );
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    assert!(
      lambda_plus > T::zero(),
      "lambda_plus must satisfy `lambda_plus > T::zero()`, got lambda_plus = {lambda_plus:?}"
    );
    assert!(
      lambda_minus > T::zero(),
      "lambda_minus must satisfy `lambda_minus > T::zero()`, got lambda_minus = {lambda_minus:?}"
    );
    assert!(
      alpha > T::zero() && alpha < T::from_usize_(2),
      "alpha must satisfy `alpha > T::zero() && alpha < T::from_usize_(2)`, got alpha = {alpha:?}"
    );
    assert!(
      kappa > T::zero(),
      "kappa must satisfy `kappa > T::zero()`, got kappa = {kappa:?}"
    );
    assert!(
      eta >= T::zero(),
      "eta must satisfy `eta >= T::zero()`, got eta = {eta:?}"
    );
    assert!(
      zeta > T::zero(),
      "zeta must satisfy `zeta > T::zero()`, got zeta = {zeta:?}"
    );
    assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");

    assert!(
      v0 >= T::zero(),
      "v0 must satisfy `v0 >= T::zero()`, got v0 = {v0:?}"
    );

    Self {
      backend: Cpu,
      lambda_plus,
      lambda_minus,
      alpha,
      kappa,
      eta,
      zeta,
      rho,
      n,
      j,
      x0,
      v0,
      t,
      seed,
    }
  }
}

/// The exact CIR step's scale `c`; `exp_m1` keeps `1 − e^{−κΔ}` off zero in `f32`.
fn clock_constant<T: FloatExt>(kappa: T, zeta: T, dt: T) -> T {
  T::from_usize_(2) * kappa / (-(-kappa * dt).exp_m1() * zeta.powi(2))
}

impl<T: FloatExt, S: SeedExt, B> Svcgmy<T, S, B> {
  /// The horizon, one when omitted.
  fn t_max(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The grid spacing.
  fn dt(&self) -> T {
    self.t_max() / T::from_usize_(self.n - 1)
  }

  /// The CIR step's degrees of freedom, `4 κ η / ζ²`.
  fn degrees_of_freedom(&self) -> T {
    T::from_usize_(4) * self.kappa * self.eta / self.zeta.powi(2)
  }

  /// The tempered-stable scale `C = (Γ(2 − α)(λ₊^{α−2} + λ₋^{α−2}))^{-1}`.
  fn tempering_constant(&self) -> T {
    let two = T::from_usize_(2);
    T::one()
      / (T::from_f64_fast(gamma(2.0 - self.alpha.to_f64().unwrap()))
        * (self.lambda_plus.powf(self.alpha - two) + self.lambda_minus.powf(self.alpha - two)))
  }

  /// Kim's `b_m` per unit variance, `−(λ₊^{α−1} − λ₋^{α−1}) / ((1 − α)(λ₊^{α−2} + λ₋^{α−2}))`,
  /// through `expm1_over`: at `α = 1` it is `ln(λ₊/λ₋) / (λ₊^{-1} + λ₋^{-1})`, not `0/0`.
  fn compensator(&self) -> T {
    let f = |v: T| v.to_f64().unwrap();
    let (alpha, plus, minus) = (f(self.alpha), f(self.lambda_plus), f(self.lambda_minus));
    let slope = |lambda: f64| lambda.ln() * expm1_over((alpha - 1.0) * lambda.ln());
    T::from_f64_fast(
      (slope(plus) - slope(minus)) / (plus.powf(alpha - 2.0) + minus.powf(alpha - 2.0)),
    )
  }

  /// The arrival bound's rate at unit variance, `α / (2 C T)`.
  fn unit_rate(&self) -> T {
    self.alpha / (T::from_usize_(2) * self.tempering_constant() * self.t_max())
  }

  /// What `Z`'s series drops past an arrival, at any variance, with `b_m` in its drift.
  fn remainder(&self) -> StepRemainder {
    let f = |v: T| v.to_f64().unwrap();
    StepRemainder::new(
      f(self.alpha),
      f(self.lambda_plus),
      f(self.lambda_minus),
      f(self.tempering_constant()),
      f(self.unit_rate()),
      f(self.compensator()),
    )
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Svcgmy<T, S> { lambda_plus, lambda_minus, alpha, kappa, eta, zeta, rho, n, j, x0, v0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Svcgmy<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Svcgmy<T, S, B> {
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = SvcgmySampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> SvcgmySampler<T, S> {
    SvcgmySampler {
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
      alpha: self.alpha,
      kappa: self.kappa,
      eta: self.eta,
      zeta: self.zeta,
      rho: self.rho,
      n: self.n,
      j: self.j,
      x0: self.x0.unwrap_or(T::zero()),
      v0: self.v0,
      t: self.t,
      c_norm: self.tempering_constant(),
      remainder: self.remainder(),
      seed: self.seed.derive(),
    }
  }

  /// Through the Euler engine when the exact variance step has a degree of freedom to spare and
  /// the series fits the kernels' slots; anything else stays on the host's chunked sampler.
  fn sample(&self) -> [Array1<T>; 2] {
    if self.device_ready() {
      self.backend.system_sample(self)
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&[Array1<T>; 2]) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      self.backend.system_paths_map(self, m, f)
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn sample_par(&self, m: usize) -> Vec<[Array1<T>; 2]> {
    if self.device_ready() {
      self.backend.system_paths(self, m)
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<[Array1<T>; 2], crate::device::DeviceError> {
    if self.device_ready() {
      self.backend.try_system_sample(self)
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<[Array1<T>; 2]>, crate::device::DeviceError> {
    if self.device_ready() {
      self.backend.try_system_paths(self, m)
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs: at least one degree of freedom in the exact variance step (below it the
  /// host draws a Poisson mixture the kernels do not carry) and a level for `j` the cells reach.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.degrees_of_freedom() >= T::one() && self.j <= device::DEVICE_TERMS))
      .then_some("degrees of freedom below one, or more than 402 series terms")
  }
}

py_process_2x1d!(PySvcgmy, Svcgmy, "Svcgmy",
  sig: (lambda_plus, lambda_minus, alpha, kappa, eta, zeta, rho, n, j, x0=None, *, v0, t=None, seed=None, dtype=None),
  params: (lambda_plus: f64, lambda_minus: f64, alpha: f64, kappa: f64, eta: f64, zeta: f64, rho: f64, n: usize, j: usize, x0: Option<f64>, v0: f64, t: Option<f64>),
  device
);
