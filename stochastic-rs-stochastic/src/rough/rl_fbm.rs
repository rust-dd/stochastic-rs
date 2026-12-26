//! Riemann–Liouville fBM: unlike Mandelbrot–Van Ness fBm, its increments are not stationary near 0.
//!
//! $$
//! W^H_t = \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2}\\,dW_s,\qquad H\in(0, 1/2)
//! $$
//!
//! The kernel is $N\' \approx \log n$ exponentials. `new` builds the [`MarkovLift`] once.
//!
//! Reference: Bilokon & Wong (2026), doi:10.1017/jpr.2025.10071.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use super::kernel::RlKernel;
use super::markov_lift::MarkovLift;
use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::noise::gn::Gn;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Riemann–Liouville fractional Brownian motion, Hurst $H \in (0, 1/2)$.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RlFbm<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  hurst: T,
  n: usize,
  t: Option<T>,
  degree: Option<usize>,
  seed: S,
  markov: MarkovLift<T>,
  backend: B,
}

fn build_markov<T: FloatExt>(
  hurst: T,
  n: usize,
  t: Option<T>,
  degree: Option<usize>,
) -> MarkovLift<T> {
  super::check_hurst_finite(hurst);
  crate::precondition::check_t(t);
  crate::precondition::check_n(n);
  let dt = t.unwrap_or(T::one()) / T::from_usize_(n - 1);
  let deg = degree.unwrap_or_else(|| RlKernel::<T>::default_degree(n));
  let kernel = RlKernel::<T>::new(hurst, deg);
  MarkovLift::new(kernel, dt)
}

impl<T: FloatExt, S: SeedExt> RlFbm<T, S> {
  /// An RL-fBM generator on an $n$-point grid; the [`MarkovLift`] is built once here. Panics unless
  /// `0 < hurst < 0.5`, `n >= 2`, a given `t` is positive and finite, a given `1 <= degree <= 175`.
  #[must_use]
  pub fn new(hurst: T, n: usize, t: Option<T>, degree: Option<usize>, seed: S) -> Self {
    let markov = build_markov(hurst, n, t, degree);
    Self {
      backend: Cpu,
      hurst,
      n,
      t,
      degree,
      seed,
      markov,
    }
  }

  /// The precomputed [`MarkovLift`] stepper, which `RlFou` and `RlBlackScholes` clone for their
  /// samplers instead of rebuilding the kernel quadrature.
  pub(crate) fn markov(&self) -> &MarkovLift<T> {
    &self.markov
  }
}

impl<T: FloatExt, S: SeedExt, B> RlFbm<T, S, B> {
  parameter_getters! {
    /// Hurst exponent.
    hurst: T,

    /// Number of points sampled along the RL-fBM path.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// Quadrature degree $N\'$ (defaults to [`RlKernel::default_degree`] of `n`).
    degree: Option<usize>,

    /// Seed strategy.
    seed: &S,
  }

  fn rebuild_lift(&mut self) {
    self.markov = build_markov(self.hurst, self.n, self.t, self.degree);
  }

  rl_grid_setters!();
}

/// The Euler engine's view: the lift ships as node constants and boundary terms, and the device
/// keeps `2 · degree` lift states per path. No drift, unit diffusion: the lifted value is the path.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for RlFbm<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::RiemannLiouville
  }

  fn initial_value(&self) -> T {
    T::zero()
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

  fn lift_spec(&self) -> Option<crate::euler::LiftSpec<'_, T>> {
    let lift = self.markov.lift();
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

backend_switch!([T: FloatExt, S: SeedExt] RlFbm<T, S> { hurst, n, t, degree, seed, markov } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for RlFbm<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for RlFbm<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = RlFbmSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` for the inner [`Gn`], never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, as in `RlFou` and `RlBlackScholes`.
  fn sampler(&self) -> RlFbmSampler<T, S> {
    RlFbmSampler {
      n: self.n,
      gn: Gn::<T, S> {
        backend: Cpu,
        n: self.n - 1,
        t: self.t,
        seed: self.seed.derive(),
      },
      markov: self.markov.clone(),
    }
  }

  /// Through the Euler engine: a device runs the lift in its kernel, its state per path in the
  /// frame's arrays; the host runs this process's own sampler, chunked as [`ProcessExt`] chunks.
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

/// Reusable [`RlFbm`] sampling state: the cloned [`MarkovLift`] stepper with its quadrature and
/// the Gaussian-increment source; each `fill_path` advances the owned `Gn` stream.
#[doc(hidden)]
#[derive(Debug)]
pub struct RlFbmSampler<T: FloatExt, S: SeedExt> {
  n: usize,
  gn: Gn<T, S>,
  markov: MarkovLift<T>,
}

impl<T: FloatExt, S: SeedExt> RlFbmSampler<T, S> {
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    let dw = self.gn.sample();
    let path = self.markov.simulate(
      T::zero(),
      |_| T::zero(),
      |_| T::one(),
      dw.as_slice().expect("dw contiguous"),
    );
    out.copy_from_slice(path.as_slice().expect("markov path contiguous"));
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for RlFbmSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for RlFbmSampler<T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out.as_slice_mut().expect("RlFbm output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyRlFbm, RlFbm, "RlFbm",
  sig: (hurst, n, t=None, degree=None, seed=None, dtype=None),
  params: (hurst: f64, n: usize, t: Option<f64>, degree: Option<usize>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::RlFbm;
  use crate::traits::ProcessExt;

  #[test]
  #[should_panic(expected = "n must satisfy `n >= 2`, got n = 1")]
  fn rejects_too_short_grid() {
    let _ = RlFbm::<f64>::new(0.3, 1, Some(1.0), None, Unseeded);
  }

  #[test]
  fn starts_at_zero_and_is_finite() {
    let p = RlFbm::new(0.25_f64, 256, Some(1.0), None, Deterministic::new(42));
    let path = p.sample();
    assert_eq!(path.len(), 256);
    assert_eq!(path[0], 0.0);
    assert!(path.iter().all(|v| v.is_finite()));
  }

  #[test]
  fn paths_have_the_grid_length_and_start_at_zero() {
    let p = RlFbm::new(0.2_f64, 64, Some(1.0), Some(25), Deterministic::new(11));
    let paths = p.sample_par(17);
    assert_eq!(paths.len(), 17);
    for path in &paths {
      assert_eq!((path.len(), path[0]), (64, 0.0));
      assert!(path.iter().all(|v| v.is_finite()));
    }
  }

  #[test]
  fn variance_at_horizon_matches_theory_within_mc_error() {
    use stochastic_rs_distributions::special::gamma;
    let hurst = 0.2_f64;
    let n = 512;
    let t = 1.0_f64;
    let samples = 2_000_usize;

    let mut endpoints: Vec<f64> = Vec::with_capacity(samples);
    for k in 0..samples {
      let p = RlFbm::new(
        hurst,
        n,
        Some(t),
        Some(40),
        Deterministic::new(1_000 + k as u64),
      );
      endpoints.push(*p.sample().last().unwrap());
    }
    let mean: f64 = endpoints.iter().sum::<f64>() / samples as f64;
    let var: f64 = endpoints.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / samples as f64;

    let g = gamma(hurst + 0.5);
    let theoretical = t.powf(2.0 * hurst) / (2.0 * hurst * g * g);
    let rel = (var - theoretical).abs() / theoretical;
    assert!(
      rel < 0.15,
      "empirical var={var} theoretical={theoretical} rel={rel}"
    );
  }
}
