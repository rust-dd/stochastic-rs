//! Aït-Sahalia's nonlinear drift with a diffusion bracket that is not square-rooted.
//!
//! $$
//! dX_t=\left(\frac{a_{-1}}{X_t}+a_0+a_1 X_t+a_2 X_t^2\right)dt+(b_0+b_1 X_t+b_2 X_t^{b_3})\\,dW_t
//! $$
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

/// Aït-Sahalia drift with the diffusion polynomial applied directly.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct NonlinearSde<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Inverse-state drift coefficient a₋₁ in `a₋₁/X_t + a_0 + a_1 X_t + a_2 X_t²`.
  pub am1: T,
  /// Constant drift coefficient a₀.
  pub a0: T,
  /// Linear drift coefficient a₁.
  pub a1: T,
  /// Quadratic drift coefficient a₂.
  pub a2: T,
  /// Constant diffusion coefficient b₀ in `b_0 + b_1 X_t + b_2 X_t^{b_3}`; the bracket is the
  /// diffusion itself, not square-rooted as [`AitSahalia`](super::ait_sahalia::AitSahalia)'s is.
  pub b0: T,
  /// Linear diffusion coefficient b₁.
  pub b1: T,
  /// Power-law diffusion coefficient b₂ scaling `X_t^{b_3}`.
  pub b2: T,
  /// Diffusion exponent b₃ applied to `X_t`.
  pub b3: T,
  /// Number of points sampled along the nonlinear-SDE path.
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

impl<T: FloatExt, S: SeedExt> NonlinearSde<T, S> {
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

/// The Euler engine's view of the non-linear SDE.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for NonlinearSde<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::NonLinear {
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

backend_switch!([T: FloatExt, S: SeedExt] NonlinearSde<T, S> { am1, a0, a1, a2, b0, b1, b2, b3, n, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for NonlinearSde<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for NonlinearSde<T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = NonLinearSdeSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> NonLinearSdeSampler<T> {
    NonLinearSdeSampler(NonlinearPath::new(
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

/// Reusable [`NonlinearSde`] sampling state: precomputed Euler step and the
/// owned Gaussian source.
#[doc(hidden)]
#[derive(Debug)]
pub struct NonLinearSdeSampler<T: FloatExt>(NonlinearPath<T>);

impl<T: FloatExt> NonLinearSdeSampler<T> {
  fn fill_path(&mut self, out: &mut [T]) {
    self.0.fill_path(out, std::convert::identity)
  }
}

impl<T: FloatExt> crate::traits::Sealed for NonLinearSdeSampler<T> {}

impl<T: FloatExt> PathSampler<T> for NonLinearSdeSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("NonlinearSde output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.0.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyNonLinearSDE, NonlinearSde, "NonlinearSde",
  sig: (am1, a0, a1, a2, b0, b1, b2, b3, n, x0=None, t=None, seed=None, dtype=None),
  params: (am1: f64, a0: f64, a1: f64, a2: f64, b0: f64, b1: f64, b2: f64, b3: f64, n: usize, x0: Option<f64>, t: Option<f64>),
  device
);
