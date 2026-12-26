//! `xn` independent latent factors, each mean-reverting and observed through a quadratic map.
//!
//! $$
//! dX_{i,t}=(k(t)-\theta(t)X_{i,t})dt+\sigma_i dW_{i,t},\quad
//! r_i(t)=\phi(t)+b(t)X_{i,t}+c(t)X_{i,t}^2
//! $$
//!
//! Each reverts at speed `θ(t)` toward the target `k(t)`; the map is `phi(t) + b(t)X + c(t)X²`.
//!

use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::device::Cpu;
use crate::precondition::assert_entries;
use crate::traits::FloatExt;
use crate::traits::Fn1D;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Quadratic observation of independent mean-reverting latent factors.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Adg<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Time-dependent additive drift target function k(t) — the level each
  /// latent factor is pulled toward, analogous to Hull-White's θ(t).
  pub k: Fn1D<T>,
  /// Time-dependent mean-reversion speed θ(t), multiplying `−X_t`; a speed, not a level, which
  /// is `k`.
  pub theta: Fn1D<T>,
  /// Per-factor diffusion scale vector σ_i, one entry per latent factor
  /// (length `xn`).
  pub sigma: Array1<T>,
  /// Time-dependent intercept φ(t) of the output observation equation
  /// `r = φ(t) + b(t)·X + c(t)·X²`.
  pub phi: Fn1D<T>,
  /// Time-dependent linear loading b(t) on the latent factor in the
  /// observation equation.
  pub b: Fn1D<T>,
  /// Time-dependent quadratic loading c(t) on the squared latent factor
  /// in the observation equation (the "quadratic" in quadratic-Gaussian).
  pub c: Fn1D<T>,
  /// Grid points sampled along the path; `dt = t / (n − 1)`.
  pub n: usize,
  /// Number of independent latent factors (rows of the output matrix);
  /// each evolves as its own `dX_i = (k(t) − θ(t)X_i)dt + σ_i dW_i`.
  pub xn: usize,
  /// Initial values `X_i(0)` for each latent factor, length `xn`.
  pub x0: Array1<T>,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// Seed: [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> Adg<T, S> {
  /// Panics unless `n >= 2`, a given `t` is positive and finite, `sigma.len() == xn`,
  /// `x0.len() == xn`, and every parameter is finite.
  pub fn new(
    k: impl Into<Fn1D<T>>,
    theta: impl Into<Fn1D<T>>,
    sigma: Array1<T>,
    phi: impl Into<Fn1D<T>>,
    b: impl Into<Fn1D<T>>,
    c: impl Into<Fn1D<T>>,
    n: usize,
    xn: usize,
    x0: Array1<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    assert_entries("sigma", "sigma[i].is_finite()", &sigma, |v| v.is_finite());
    assert_entries("x0", "x0[i].is_finite()", &x0, |v| v.is_finite());
    assert!(
      sigma.len() == xn,
      "sigma.len() must satisfy `sigma.len() == xn`, got sigma.len() = {:?}",
      sigma.len()
    );
    assert!(
      x0.len() == xn,
      "x0.len() must satisfy `x0.len() == xn`, got x0.len() = {:?}",
      x0.len()
    );
    Self {
      backend: Cpu,
      k: k.into(),
      theta: theta.into(),
      sigma,
      phi: phi.into(),
      b: b.into(),
      c: c.into(),
      n,
      xn,
      x0,
      t,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Adg<T, S, B> {
  /// The grid spacing: `n - 1` increments over the horizon, zero when the
  /// grid has no increment to take.
  fn dt(&self) -> T {
    if self.n > 1 {
      self.t.unwrap_or(T::one()) / T::from_usize_(self.n - 1)
    } else {
      T::zero()
    }
  }

  /// One factor's row of the observed rate: the tail holds `N(0, dt)` draws, `x` reverts under
  /// `k(t)` and `theta(t)`, and each point is written as `phi(t) + b(t) x + c(t) x^2`.
  fn fill_row<S2: SeedExt>(&self, row: &mut [T], factor: usize, seed: &S2) {
    if row.is_empty() {
      return;
    }
    let dt = self.dt();
    let observe = |t: T, x: T| self.phi.call(t) + self.b.call(t) * x + self.c.call(t) * x * x;
    let mut x = self.x0[factor];
    row[0] = observe(T::zero(), x);
    if row.len() == 1 {
      return;
    }
    let mut normal = SimdNormal::<T>::new(T::zero(), dt.sqrt()).seeded(seed);
    normal.fill_slice(&mut row[1..]);
    for j in 1..row.len() {
      let t = T::from_usize_(j) * dt;
      x = x + (self.k.call(t) - self.theta.call(t) * x) * dt + self.sigma[factor] * row[j];
      row[j] = observe(t, x);
    }
  }
}

/// One factor as a path of its own, which carries a launch: its own diffusion scale and start,
/// the five coefficients tabulated once. It borrows, so it advances the process's seed.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct AdgRow<'a, T: FloatExt, S: SeedExt, B>(&'a Adg<T, S, B>, usize);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for AdgRow<'_, T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for AdgRow<'_, T, S, B>
{
  type Output = Array1<T>;
  type Sampler<'s>
    = AdgRowSampler<'s, T, S, B>
  where
    Self: 's;

  fn sampler(&self) -> AdgRowSampler<'_, T, S, B> {
    AdgRowSampler {
      adg: self.0,
      factor: self.1,
      seed: self.0.seed.derive(),
    }
  }
}

/// [`AdgRow`]'s sampler: one factor's recursion from a seed derived once.
#[doc(hidden)]
#[derive(Debug)]
pub struct AdgRowSampler<'a, T: FloatExt, S: SeedExt, B> {
  adg: &'a Adg<T, S, B>,
  factor: usize,
  seed: S,
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for AdgRowSampler<'_, T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> PathSampler<T>
  for AdgRowSampler<'_, T, S, B>
{
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    let row = out
      .as_slice_mut()
      .expect("Adg row must be contiguous in memory");
    self.adg.fill_row(row, self.factor, &self.seed);
  }

  fn sample(&mut self) -> Array1<T> {
    let mut out = Array1::<T>::zeros(self.adg.n);
    self.sample_into(&mut out);
    out
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for AdgRow<'_, T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::AffineDiffusionGaussian {
      sigma: self.0.sigma[self.1],
    }
  }

  fn initial_value(&self) -> T {
    self.0.x0[self.1]
  }

  fn grid_points(&self) -> usize {
    self.0.n
  }

  fn horizon(&self) -> T {
    self.0.t.unwrap_or(T::one())
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.0.seed)
  }

  /// `k`, `theta`, `phi`, `b` and `c` at each grid point, in the step's order `ct` to `ct4`. Step
  /// `j` and the observation written at it both read `j · dt`, as the host does.
  fn curves(&self) -> Option<Vec<Vec<T>>> {
    let adg = self.0;
    let dt = adg.dt();
    let grid = |f: &dyn Fn(T) -> T| (0..adg.n).map(|j| f(T::from_usize_(j) * dt)).collect();
    Some(vec![
      grid(&|t| adg.k.call(t)),
      grid(&|t| adg.theta.call(t)),
      grid(&|t| adg.phi.call(t)),
      grid(&|t| adg.b.call(t)),
      grid(&|t| adg.c.call(t)),
    ])
  }

  fn host_sample(&self) -> Array1<T> {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Adg<T, S> { k, theta, sigma, phi, b, c, n, xn, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Adg<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Adg<T, S, B> {
  type Output = Array2<T>;
  type Sampler<'s>
    = AdgSampler<'s, T, S, B>
  where
    Self: 's;

  /// Derives one seed for [`AdgSampler`] to own; deriving, not cloning, decorrelates the chunks.
  /// The [`Fn1D`] maps cannot be cloned (Python holds a `pyo3::Py`), so nothing else is hoisted.
  fn sampler(&self) -> AdgSampler<'_, T, S, B> {
    AdgSampler {
      adg: self,
      seed: self.seed.derive(),
    }
  }

  /// Through the Euler engine, one launch per independent factor under the tabulated
  /// coefficients, assembled into the matrix here; the host runs the same row recursion.
  fn sample(&self) -> Array2<T> {
    let mut out = Array2::<T>::zeros((self.xn, self.n));
    for i in 0..self.xn {
      out
        .row_mut(i)
        .assign(&self.backend.euler_sample(&AdgRow(self, i)));
    }
    out
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array2<T>) -> R + Sync) -> Vec<R> {
    self.sample_par(m).iter().map(f).collect()
  }

  fn sample_par(&self, m: usize) -> Vec<Array2<T>> {
    let mut out: Vec<Array2<T>> = (0..m).map(|_| Array2::zeros((self.xn, self.n))).collect();
    for i in 0..self.xn {
      let rows = self.backend.euler_paths(&AdgRow(self, i), m);
      for (matrix, row) in out.iter_mut().zip(rows) {
        matrix.row_mut(i).assign(&row);
      }
    }
    out
  }

  fn try_sample(&self) -> Result<Array2<T>, crate::device::DeviceError> {
    let mut out = Array2::<T>::zeros((self.xn, self.n));
    for i in 0..self.xn {
      out
        .row_mut(i)
        .assign(&self.backend.try_sample(&AdgRow(self, i))?);
    }
    Ok(out)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array2<T>>, crate::device::DeviceError> {
    let mut out: Vec<Array2<T>> = (0..m).map(|_| Array2::zeros((self.xn, self.n))).collect();
    for i in 0..self.xn {
      let rows = self.backend.try_euler_paths(&AdgRow(self, i), m)?;
      for (matrix, row) in out.iter_mut().zip(rows) {
        matrix.row_mut(i).assign(&row);
      }
    }
    Ok(out)
  }
}

/// Reusable [`Adg`] sampler: it borrows the process and owns a seed derived once, from which the
/// row recursion draws its Gaussian increments.
#[doc(hidden)]
#[derive(Debug)]
pub struct AdgSampler<'a, T: FloatExt, S: SeedExt, B> {
  adg: &'a Adg<T, S, B>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for AdgSampler<'_, T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> PathSampler<T>
  for AdgSampler<'_, T, S, B>
{
  type Output = Array2<T>;

  fn sample_into(&mut self, out: &mut Array2<T>) {
    for i in 0..self.adg.xn {
      let mut row = out.row_mut(i);
      let row = row
        .as_slice_mut()
        .expect("Adg state row must be contiguous in memory");
      self.adg.fill_row(row, i, &self.seed);
    }
  }

  fn sample(&mut self) -> Array2<T> {
    let mut out = Array2::<T>::zeros((self.adg.xn, self.adg.n));
    self.sample_into(&mut out);
    out
  }
}

#[cfg(feature = "python")]
/// Sample Adg paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Adg", module = "stochastic_rs", dict)]
pub struct PyAdg {
  inner_f32: Option<Adg<f32>>,
  inner_f64: Option<Adg<f64>>,
  seeded_f32: Option<Adg<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<Adg<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

#[cfg(feature = "python")]
py_process_methods!(PyAdg, py_dispatch, |p| Some(&[p.xn, p.n][..]), {
  callbacks: [k, theta, phi, b, c],
  #[new]
  #[pyo3(signature = (k, theta, sigma, phi, b, c, n, xn, x0, t=None, seed=None, dtype=None))]
  fn new(
    k: crate::python_params::Callable,
    theta: crate::python_params::Callable,
    sigma: Vec<f64>,
    phi: crate::python_params::Callable,
    b: crate::python_params::Callable,
    c: crate::python_params::Callable,
    n: usize,
    xn: usize,
    x0: Vec<f64>,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, |F, src| Adg::new(
        Fn1D::Py(k.0),
        Fn1D::Py(theta.0),
        ndarray::Array1::from_iter(sigma.into_iter().map(|x| x as F)),
        Fn1D::Py(phi.0),
        Fn1D::Py(b.0),
        Fn1D::Py(c.0),
        n,
        xn,
        ndarray::Array1::from_iter(x0.into_iter().map(|x| x as F)),
        t.map(|x| x as F),
        src
      ))
    })
  }
});

#[cfg(test)]
mod tests {
  use ndarray::Array1;

  use super::*;

  fn const_one(_t: f64) -> f64 {
    1.0
  }

  fn const_zero(_t: f64) -> f64 {
    0.0
  }

  #[test]
  fn sample_runs() {
    let xn = 2;
    let sigma = Array1::<f64>::from_vec(vec![0.01, 0.01]);
    let x0 = Array1::<f64>::from_vec(vec![0.05, 0.05]);
    let adg = Adg::<f64>::new(
      const_one as fn(f64) -> f64,
      const_one as fn(f64) -> f64,
      sigma,
      const_zero as fn(f64) -> f64,
      const_one as fn(f64) -> f64,
      const_zero as fn(f64) -> f64,
      32,
      xn,
      x0,
      Some(1.0),
      Unseeded,
    );
    let path = adg.sample();
    assert_eq!(path.nrows(), xn);
    assert_eq!(path.ncols(), 32);
  }
}

#[cfg(test)]
mod tabulation {
  use ndarray::array;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::Adg;
  use super::AdgRow;

  /// The five coefficients are tabulated at `j · dt`, the time both the step
  /// and the observation written at it read on the host.
  #[test]
  fn the_curves_are_the_host_coefficients_at_the_host_times() {
    fn k(t: f64) -> f64 {
      0.01 + 0.02 * t
    }
    fn theta(t: f64) -> f64 {
      0.5 + 0.2 * t
    }
    fn phi(t: f64) -> f64 {
      0.002 + 0.01 * t
    }
    fn b(t: f64) -> f64 {
      0.8 + 0.4 * t
    }
    fn c(t: f64) -> f64 {
      2.0 + t
    }
    let adg = Adg::<f64>::new(
      k as fn(f64) -> f64,
      theta as fn(f64) -> f64,
      array![0.01, 0.02],
      phi as fn(f64) -> f64,
      b as fn(f64) -> f64,
      c as fn(f64) -> f64,
      33,
      2,
      array![0.02, 0.03],
      Some(1.0),
      Unseeded,
    );
    let row = AdgRow(&adg, 1);
    let curves = crate::euler::EulerCoefficients::curves(&row).expect("five curves");
    assert_eq!(curves.len(), 5);
    let dt = 1.0 / 32.0;
    for j in 0..33 {
      let t = j as f64 * dt;
      assert_eq!(curves[0][j], k(t), "k at step {j}");
      assert_eq!(curves[1][j], theta(t), "theta at step {j}");
      assert_eq!(curves[2][j], phi(t), "phi at step {j}");
      assert_eq!(curves[3][j], b(t), "b at step {j}");
      assert_eq!(curves[4][j], c(t), "c at step {j}");
    }
  }
}
