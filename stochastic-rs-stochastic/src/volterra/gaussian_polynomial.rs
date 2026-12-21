//! A volatility that is a polynomial of a Gaussian Volterra process; the price leg is not included.
//!
//! $$
//! X_t = \int_0^t K(t-s)\\,dW_s, \qquad \sigma_t = p(X_t) = \sum_{k=0}^{d} c_k X_t^k
//! $$
//!
//! An `ExponentialKernel` makes $X$ the quintic model's exact OU process.
//!
//! Reference: Abi Jaber, Illand & Li (2022), arXiv:2212.08297, joint SPX-VIX calibration
//! Reference: Abi Jaber, Illand & Li (2022), arXiv:2212.10917, the quintic OU model

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::noise::gn::Gn;
use crate::precondition::assert_entries;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;
use crate::volterra::kernel::VolterraKernel;
use crate::volterra::lift::VolterraLift;

/// Volatility as a polynomial of a Gaussian Volterra process.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GaussianPolynomialVolatility<T: FloatExt, K, S: SeedExt = Unseeded, B = Cpu>
where
  K: VolterraKernel<T> + Send + Sync,
{
  kernel: K,
  coefficients: Array1<T>,
  n: usize,
  t: Option<T>,
  seed: S,
  /// The Markov lift of `kernel` at the grid spacing, which the host steps and a device replays
  /// node by node. Changing the grid or kernel rebuilds it.
  lift: VolterraLift<T, K>,
  backend: B,
}

impl<T: FloatExt, K, S: SeedExt> GaussianPolynomialVolatility<T, K, S>
where
  K: VolterraKernel<T> + Send + Sync,
{
  /// Panics unless `n >= 2`, a given `t` is positive and finite, and `coefficients` is non-empty
  /// with every entry finite.
  #[must_use]
  pub fn new(kernel: K, coefficients: Array1<T>, n: usize, t: Option<T>, seed: S) -> Self {
    check_t(t);
    check_n(n);
    Self::check_coefficients(&coefficients);
    let lift = VolterraLift::new(kernel.clone(), grid_spacing(n, t));
    Self {
      backend: Cpu,
      kernel,
      coefficients,
      n,
      t,
      seed,
      lift,
    }
  }

  /// The sparse quintic of arXiv:2212.10917, degrees 2 and 4 at zero; panics as [`new`](Self::new),
  /// which takes a dense polynomial, a model the paper's results do not cover.
  ///
  /// $$ p(x) = \alpha_0 + \alpha_1 x + \alpha_3 x^3 + \alpha_5 x^5 . $$
  #[must_use]
  pub fn quintic(
    kernel: K,
    alpha0: T,
    alpha1: T,
    alpha3: T,
    alpha5: T,
    n: usize,
    t: Option<T>,
    seed: S,
  ) -> Self {
    let coefficients = Array1::from_vec(vec![alpha0, alpha1, T::zero(), alpha3, T::zero(), alpha5]);
    Self::new(kernel, coefficients, n, t, seed)
  }
}

impl<T: FloatExt, K, S: SeedExt, B> GaussianPolynomialVolatility<T, K, S, B>
where
  K: VolterraKernel<T> + Send + Sync,
{
  parameter_getters! {
    /// Kernel $K$ of the driving Gaussian Volterra process.
    kernel: &K,

    /// Polynomial coefficients $c_0,\dots,c_d$ in ascending order, so
    /// `coefficients[k]` multiplies $X^k$.
    coefficients: &Array1<T>,

    /// Number of points sampled along the path.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  /// Rebuilds the lift for this kernel at the existing grid spacing.
  #[must_use]
  pub fn with_kernel(mut self, kernel: K) -> Self {
    self.lift = VolterraLift::new(kernel.clone(), grid_spacing(self.n, self.t));
    self.kernel = kernel;
    self
  }

  fn check_coefficients(coefficients: &Array1<T>) {
    assert_entries(
      "coefficients",
      "coefficients[i].is_finite()",
      coefficients,
      |v| v.is_finite(),
    );
    assert!(
      !coefficients.is_empty(),
      "coefficients must satisfy `!coefficients.is_empty()`, got coefficients = []"
    );
  }

  /// Replace the polynomial; panics unless `coefficients` is non-empty with every entry finite.
  #[must_use]
  pub fn with_coefficients(mut self, coefficients: Array1<T>) -> Self {
    Self::check_coefficients(&coefficients);
    self.coefficients = coefficients;
    self
  }

  /// Replace `n`, the grid points along the path; panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.lift = VolterraLift::new(self.kernel.clone(), grid_spacing(n, self.t));
    self
  }

  /// Replace `t`; panics unless `t`, when given, is positive and finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.lift = VolterraLift::new(self.kernel.clone(), grid_spacing(self.n, t));
    self
  }

  /// Seed the driving Gaussian process while keeping the volatility polynomial.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }

  /// $p(x)$ by Horner's rule: in the regime arXiv:2212.10917 calibrates in, $|x|$ is large enough
  /// for a naive power sum's cancellation to matter at the fifth power.
  #[must_use]
  pub fn evaluate_polynomial(&self, x: T) -> T {
    let mut acc = T::zero();
    for c in self.coefficients.iter().rev() {
      acc = acc * x + *c;
    }
    acc
  }
}

/// The grid spacing of `n` points over `[0, t]`, `t` defaulting to one.
fn grid_spacing<T: FloatExt>(n: usize, t: Option<T>) -> T {
  t.unwrap_or(T::one()) / T::from_usize_(n - 1)
}

/// The most coefficients a device evaluates: the kernels unroll Horner's
/// rule over this many slots, and a longer polynomial samples on the host.
pub(crate) const DEVICE_COEFFICIENTS: usize = 8;

impl<T: FloatExt, K, S: SeedExt, B: crate::euler::EulerBackend<T>>
  crate::euler::EulerCoefficients<T> for GaussianPolynomialVolatility<T, K, S, B>
where
  K: VolterraKernel<T> + Send + Sync,
{
  /// The coefficients in rising order, zero-padded to the kernels' slots. [`ProcessExt::sample`]
  /// keeps a longer polynomial on the host, so a launch that asks here bypassed that guard.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    assert!(
      self.device_ready(),
      "GaussianPolynomialVolatility: a device evaluates at most {DEVICE_COEFFICIENTS} \
       coefficients; sample through `ProcessExt`, which keeps a longer polynomial on the host"
    );
    let mut coefficients = [T::zero(); DEVICE_COEFFICIENTS];
    coefficients[..self.coefficients.len()].copy_from_slice(
      self
        .coefficients
        .as_slice()
        .expect("coefficients must be contiguous"),
    );
    crate::euler::EulerSpec::GaussianPolynomialVolatility { coefficients }
  }

  /// The reported path starts at the polynomial of a zero Gaussian, its
  /// constant term, as on the host.
  fn initial_value(&self) -> T {
    self.coefficients[0]
  }

  /// The state is the lifted Gaussian itself, which starts at zero; the first
  /// point comes out of the report expression, not this slot.
  fn initial_state(&self) -> [T; 4] {
    [T::zero(); 4]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The lift's nodes, decays and weights, and the boundary terms of its
  /// first step, exactly as the host's stepper holds them.
  fn lift_spec(&self) -> Option<crate::euler::LiftSpec<'_, T>> {
    Some(crate::euler::LiftSpec {
      decay: self.lift.exp_neg_x_dt.as_slice().expect("contiguous"),
      weight: self.lift.we.as_slice().expect("contiguous"),
      drift_scale: self.lift.one_minus_e_over_x.as_slice().expect("contiguous"),
      drift_boundary: self.lift.drift_boundary,
      diffusion_boundary: self.lift.diffusion_boundary,
      x0: T::zero(),
    })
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

backend_switch!([T: FloatExt, K, S: SeedExt] GaussianPolynomialVolatility<T, K, S> { kernel, coefficients, n, t, seed, lift } via euler where  K: VolterraKernel<T> + Send + Sync);

impl<T: FloatExt, K, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for GaussianPolynomialVolatility<T, K, S, B>
where
  K: VolterraKernel<T> + Send + Sync,
{
}

impl<T: FloatExt, K, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for GaussianPolynomialVolatility<T, K, S, B>
where
  K: VolterraKernel<T> + Send + Sync,
{
  type Output = Array1<T>;
  type Sampler<'s>
    = GaussianPolynomialVolatilitySampler<T, K, S>
  where
    Self: 's;

  fn sampler(&self) -> GaussianPolynomialVolatilitySampler<T, K, S> {
    GaussianPolynomialVolatilitySampler {
      n: self.n,
      coefficients: self.coefficients.clone(),
      lift: self.lift.clone(),
      gn: Gn::<T, S> {
        backend: Cpu,
        n: self.n - 1,
        t: self.t,
        seed: self.seed.derive(),
      },
    }
  }

  /// Through the Euler engine when the polynomial fits the kernels' coefficient slots; anything
  /// else stays on the host, chunked as [`ProcessExt`] chunks.
  fn sample(&self) -> Array1<T> {
    if self.device_ready() {
      crate::euler::EulerBackend::euler_sample(&self.backend, self)
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array1<T>) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      crate::euler::EulerBackend::euler_paths_map(&self.backend, self, m, f)
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn sample_map_view<R: Send>(
    &self,
    m: usize,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Vec<R> {
    if self.device_ready() {
      crate::euler::EulerBackend::euler_paths_map_view(&self.backend, self, m, f)
    } else {
      crate::traits::process::sample_map_chunked(self, m, |path| f(path.view()))
    }
  }

  fn sample_par(&self, m: usize) -> Vec<Array1<T>> {
    if self.device_ready() {
      crate::euler::EulerBackend::euler_paths(&self.backend, self, m)
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<Array1<T>, crate::device::DeviceError> {
    if self.device_ready() {
      crate::euler::EulerBackend::try_sample(&self.backend, self)
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array1<T>>, crate::device::DeviceError> {
    if self.device_ready() {
      crate::euler::EulerBackend::try_euler_paths(&self.backend, self, m)
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs here: the polynomial fits the kernels'
  /// coefficient slots.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.coefficients.len() <= DEVICE_COEFFICIENTS))
      .then_some("more coefficients than a launch carries")
  }
}

/// Reusable [`GaussianPolynomialVolatility`] sampling state.
#[doc(hidden)]
#[derive(Debug)]
pub struct GaussianPolynomialVolatilitySampler<T: FloatExt, K, S: SeedExt>
where
  K: VolterraKernel<T> + Send + Sync,
{
  n: usize,
  coefficients: Array1<T>,
  lift: VolterraLift<T, K>,
  gn: Gn<T, S>,
}

impl<T: FloatExt, K, S: SeedExt> GaussianPolynomialVolatilitySampler<T, K, S>
where
  K: VolterraKernel<T> + Send + Sync,
{
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    let dw = self.gn.sample();
    let path = self.lift.simulate(
      T::zero(),
      |_, _| T::zero(),
      |_, _| T::one(),
      dw.as_slice().expect("dw must be contiguous"),
    );
    for (o, x) in out
      .iter_mut()
      .zip(path.as_slice().expect("lift path must be contiguous"))
    {
      let mut acc = T::zero();
      for c in self.coefficients.iter().rev() {
        acc = acc * *x + *c;
      }
      *o = acc;
    }
  }
}

impl<T: FloatExt, K, S: SeedExt> crate::traits::Sealed
  for GaussianPolynomialVolatilitySampler<T, K, S>
where
  K: VolterraKernel<T> + Send + Sync,
{
}

impl<T: FloatExt, K, S: SeedExt> PathSampler<T> for GaussianPolynomialVolatilitySampler<T, K, S>
where
  K: VolterraKernel<T> + Send + Sync,
{
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out
      .as_slice_mut()
      .expect("GaussianPolynomialVolatility output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

#[cfg(test)]
mod tests;
