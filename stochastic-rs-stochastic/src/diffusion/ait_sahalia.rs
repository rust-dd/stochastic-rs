//! Aït-Sahalia's nonlinear drift and diffusion family by Euler–Maruyama; not its estimator.
//!
//! $$
//! dX_t=\left(\frac{a_{-1}}{X_t}+a_0+a_1 X_t+a_2 X_t^2\right)dt
//! +\sqrt{b_0+b_1 X_t+b_2 X_t^{b_3}}\\,dW_t
//! $$
//!
//! Reference: Aït-Sahalia (1996), Rev. Financ. Stud. 9(2), 385–426, DOI 10.1093/rfs/9.2.385
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use super::nonlinear::NonlinearPath;
use super::nonlinear::validate;
use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Nonlinear short-rate diffusion stepped with Euler–Maruyama.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct AitSahalia<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Inverse-state drift coefficient a₋₁ in `a₋₁/X_t + a_0 + a_1 X_t + a_2 X_t²`.
  pub am1: T,
  /// Constant drift coefficient a₀.
  pub a0: T,
  /// Linear drift coefficient a₁.
  pub a1: T,
  /// Quadratic drift coefficient a₂.
  pub a2: T,
  /// Constant term b₀ inside `√(b_0 + b_1 X_t + b_2 X_t^{b_3})`; the bracket is square-rooted,
  /// unlike [`NonlinearSde`](super::nonlinear_sde::NonlinearSde)'s.
  pub b0: T,
  /// Linear term b₁ inside the square-rooted diffusion bracket.
  pub b1: T,
  /// Power-law term b₂ scaling `X_t^{b_3}` inside the square-rooted
  /// diffusion bracket.
  pub b2: T,
  /// Diffusion exponent b₃ applied to `X_t` inside the square-rooted
  /// diffusion bracket.
  pub b3: T,
  /// Number of points sampled along the Aït-Sahalia path.
  pub n: usize,
  /// Initial value; `None` starts at zero.
  pub x0: Option<T>,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// Seed strategy (compile-time: `Unseeded` or `Deterministic`).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> AitSahalia<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(
    am1: T,
    a0: T,
    a1: T,
    a2: T,
    b0: T,
    b1: T,
    b2: T,
    b3: T,
    n: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    validate([am1, a0, a1, a2], [b0, b1, b2, b3], n, x0, t);
    Self {
      backend: Cpu,
      am1,
      a0,
      a1,
      a2,
      b0,
      b1,
      b2,
      b3,
      n,
      x0,
      t,
      seed,
    }
  }
}

/// The Euler engine's view of the Aït-Sahalia short-rate model.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for AitSahalia<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::AitSahalia {
      am1: self.am1,
      a0: self.a0,
      a1: self.a1,
      a2: self.a2,
      b0: self.b0,
      b1: self.b1,
      b2: self.b2,
      b3: self.b3,
    }
  }

  fn initial_value(&self) -> T {
    self.x0.unwrap_or(T::zero())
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

backend_switch!([T: FloatExt, S: SeedExt] AitSahalia<T, S> { am1, a0, a1, a2, b0, b1, b2, b3, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for AitSahalia<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for AitSahalia<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = AitSahaliaSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> AitSahaliaSampler<T> {
    AitSahaliaSampler(NonlinearPath::new(
      [self.am1, self.a0, self.a1, self.a2],
      [self.b0, self.b1, self.b2, self.b3],
      self.n,
      self.x0,
      self.t,
      &self.seed,
    ))
  }

  routed_sampling!(scalar direct);
}

/// Reusable [`AitSahalia`] sampling state.
#[doc(hidden)]
#[derive(Debug)]
pub struct AitSahaliaSampler<T: FloatExt>(NonlinearPath<T>);

impl<T: FloatExt> AitSahaliaSampler<T> {
  fn fill_path(&mut self, out: &mut [T]) {
    self.0.fill_path(out, |v| v.abs().sqrt())
  }
}

impl<T: FloatExt> crate::traits::Sealed for AitSahaliaSampler<T> {}

impl<T: FloatExt> PathSampler<T> for AitSahaliaSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("AitSahalia output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.0.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyAitSahalia, AitSahalia, "AitSahalia",
  sig: (am1, a0, a1, a2, b0, b1, b2, b3, n, x0=None, t=None, seed=None, dtype=None),
  params: (am1: f64, a0: f64, a1: f64, a2: f64, b0: f64, b1: f64, b2: f64, b3: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);
