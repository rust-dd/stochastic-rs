//! ARIMA(p, d, q): an ARMA recursion on Gaussian noise, integrated `d` times.
//!
//! $$
//! \phi(B)(1-B)^dX_t=\theta(B)\varepsilon_t,\qquad \varepsilon_t\sim\mathcal N(0,\sigma^2)
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::precondition::assert_entries;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// ARIMA(p, d, q) in backshift form: `ar_coefs` and `ma_coefs` are the polynomials $\phi(B)$
/// and $\theta(B)$, and `d` the number of differences $(1 - B)$.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Arima<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// AR coefficients (\(\phi_1,\dots,\phi_p\)) as an Array1
  pub ar_coefs: Array1<T>,
  /// MA coefficients (\(\theta_1,\dots,\theta_q\)) as an Array1
  pub ma_coefs: Array1<T>,
  /// Differencing order (d)
  pub d: usize,
  /// Noise std dev (\(\sigma\)) for the innovations
  pub sigma: T,
  /// Final length of time series
  pub n: usize,
  /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> Arima<T, S> {
  /// ARIMA(p, d, q). Panics unless `n >= 1`, `sigma >= 0`, and `sigma` and every coefficient are
  /// finite.
  pub fn new(
    ar_coefs: Array1<T>,
    ma_coefs: Array1<T>,
    d: usize,
    sigma: T,
    n: usize,
    seed: S,
  ) -> Self {
    assert!(
      sigma.is_finite(),
      "sigma must satisfy `sigma.is_finite()`, got sigma = {sigma:?}"
    );
    assert_entries("ar_coefs", "ar_coefs[i].is_finite()", &ar_coefs, |v| {
      v.is_finite()
    });
    assert_entries("ma_coefs", "ma_coefs[i].is_finite()", &ma_coefs, |v| {
      v.is_finite()
    });
    assert!(n >= 1, "n must satisfy `n >= 1`, got n = {n:?}");
    assert!(
      sigma >= T::zero(),
      "sigma must satisfy `sigma >= T::zero()`, got sigma = {sigma:?}"
    );
    Self {
      backend: Cpu,
      ar_coefs,
      ma_coefs,
      d,
      sigma,
      n,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Arima<T, S, B> {
  /// `sigma` as host and device read it; a write past `new` that breaks its rule fails here.
  fn checked_sigma(&self) -> T {
    let sigma = self.sigma;
    assert!(
      sigma.is_finite() && sigma >= T::zero(),
      "sigma must satisfy `sigma.is_finite() && sigma >= T::zero()`, got sigma = {sigma:?}"
    );
    sigma
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Arima<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::MovingAverageFilter {
      sigma: self.checked_sigma(),
    }
  }

  fn initial_value(&self) -> T {
    T::zero()
  }

  /// The first point is itself a draw, as on the host.
  fn step_first(&self) -> bool {
    true
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  /// A unit step per point: the series has no time of its own.
  fn horizon(&self) -> T {
    T::from_usize_(self.n)
  }

  fn time_step(&self) -> T {
    T::one()
  }

  /// The impulse response of this ARIMA's own recursion, so the device's
  /// convolution of the innovations is that recursion exactly, at any order.
  fn curves(&self) -> Option<Vec<Vec<T>>> {
    Some(vec![impulse_response(self.n, |unit, out| {
      arima_filter(unit, &self.ar_coefs, &self.ma_coefs, self.d, out)
    })])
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

backend_switch!([T: FloatExt, S: SeedExt] Arima<T, S> { ar_coefs, ma_coefs, d, sigma, n, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Arima<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Arima<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = ArimaSampler<T>
  where
    Self: 's;

  fn sampler(&self) -> ArimaSampler<T> {
    let sigma = self.checked_sigma();
    ArimaSampler {
      n: self.n,
      ar_coefs: self.ar_coefs.clone(),
      ma_coefs: self.ma_coefs.clone(),
      d: self.d,
      noise: Array1::zeros(0),
      normal: (sigma != T::zero())
        .then(|| SimdNormal::<T>::new(T::zero(), sigma).seeded(&self.seed)),
    }
  }

  /// Through the Euler engine when the series fits the kernels' per-path history; a longer
  /// series stays on the host, chunked as [`ProcessExt`] chunks.
  fn sample(&self) -> Array1<T> {
    if self.device_ready() {
      self.backend.euler_sample(self)
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array1<T>) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      self.backend.euler_paths_map(self, m, f)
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
      self.backend.euler_paths_map_view(self, m, f)
    } else {
      crate::traits::process::sample_map_chunked(self, m, |path| f(path.view()))
    }
  }

  fn sample_par(&self, m: usize) -> Vec<Array1<T>> {
    if self.device_ready() {
      self.backend.euler_paths(self, m)
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<Array1<T>, crate::device::DeviceError> {
    if self.device_ready() {
      self.backend.try_sample(self)
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array1<T>>, crate::device::DeviceError> {
    if self.device_ready() {
      self.backend.try_euler_paths(self, m)
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs here: the series fits the kernels'
  /// per-path history. A longer series samples on the host.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.n <= crate::euler::HISTORY_SLOTS))
      .then_some("a series longer than the kernels' per-path history")
  }
}

/// Reusable [`Arima`] sampling state: owns the Gaussian innovation source and
/// the ARMA coefficients so a Monte-Carlo loop pays the `SimdNormal` setup once.
#[doc(hidden)]
#[derive(Debug)]
pub struct ArimaSampler<T: FloatExt> {
  n: usize,
  ar_coefs: Array1<T>,
  ma_coefs: Array1<T>,
  d: usize,
  noise: Array1<T>,
  /// `None` at `sigma = 0`, where every innovation is zero.
  normal: Option<Seeded<SimdNormal<T>>>,
}

impl<T: FloatExt> ArimaSampler<T> {
  fn fill_path(&mut self, out: &mut [T]) {
    innovations(&mut self.normal, &mut self.noise, out.len());
    arima_filter(&self.noise, &self.ar_coefs, &self.ma_coefs, self.d, out);
  }
}

pub(super) fn innovations<T: FloatExt>(
  normal: &mut Option<Seeded<SimdNormal<T>>>,
  noise: &mut Array1<T>,
  n: usize,
) {
  if noise.len() != n {
    *noise = Array1::zeros(n);
  }
  if let Some(normal) = normal.as_mut().filter(|_| n > 0) {
    normal.fill_slice(noise.as_slice_mut().unwrap());
  }
}

/// The ARIMA recursion as a linear filter: one ARMA(p, q) pass on shared noise, then `d` inverse
/// differences. Run on a unit impulse it gives the response a device convolves innovations with.
fn arima_filter<T: FloatExt>(
  noise: &Array1<T>,
  ar_coefs: &Array1<T>,
  ma_coefs: &Array1<T>,
  d: usize,
  out: &mut [T],
) {
  let noise = noise.as_slice().unwrap();
  for t in 0..out.len() {
    let mut val = noise[t];
    for (&coef, &past) in ar_coefs.iter().zip(out[..t].iter().rev()) {
      val += coef * past;
    }
    for (&coef, &past) in ma_coefs.iter().zip(noise[..t].iter().rev()) {
      val += coef * past;
    }
    out[t] = val;
  }
  integrate(out, 1, d);
}

/// Invert (1 − B^lag)^order with zero history. Each pass reads its own integrated prefix.
pub(super) fn integrate<T: FloatExt>(out: &mut [T], lag: usize, order: usize) {
  if lag == 0 || lag >= out.len() {
    return;
  }
  for _ in 0..order {
    if lag == 1 {
      let mut sum = out[0];
      for x in &mut out[1..] {
        sum += *x;
        *x = sum;
      }
    } else {
      for t in lag..out.len() {
        out[t] = out[t - lag] + out[t];
      }
    }
  }
}

/// Response to a unit innovation at the origin and silence after it.
pub(super) fn impulse_response<T: FloatExt>(
  n: usize,
  filter: impl FnOnce(&Array1<T>, &mut [T]),
) -> Vec<T> {
  let mut unit = Array1::zeros(n);
  if n > 0 {
    unit[0] = T::one();
  }
  array1_from_fill(n, |out| filter(&unit, out))
    .into_raw_vec_and_offset()
    .0
}

impl<T: FloatExt> crate::traits::Sealed for ArimaSampler<T> {}

impl<T: FloatExt> PathSampler<T> for ArimaSampler<T> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let slice = out.as_slice_mut().expect("Arima output must be contiguous");
    self.fill_path(slice);
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyArima, Arima, "Arima",
  sig: (ar_coefs, ma_coefs, d, sigma, n, seed=None, dtype=None),
  params: (ar_coefs: Vec<f64>, ma_coefs: Vec<f64>, d: usize, sigma: f64, n: usize),
  device
);
