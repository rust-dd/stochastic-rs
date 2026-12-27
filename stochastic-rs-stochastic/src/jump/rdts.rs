//! Kim, Rachev, Bianchi & Fabozzi's standard rapidly decreasing tempered stable process, mean zero
//! and unit variance per unit time, by a shot-noise series of `j` terms and its Gaussian remainder.
//!
//! $$
//! \nu(dx)=C\left(e^{-\lambda_+^2x^2/2}\mathbf 1_{x>0}+e^{-\lambda_-^2x^2/2}\mathbf 1_{x<0}\right)
//! |x|^{-1-\alpha}dx,\quad
//! C=\left(2^{-\alpha/2}\Gamma(1-\alpha/2)(\lambda_+^{\alpha-2}+\lambda_-^{\alpha-2})\right)^{-1}
//! $$
//!
//! Reference: Kim et al. (2010), JBF 34(9), 2096–2109, DOI 10.1016/j.jbankfin.2010.01.015
//! Reference: Asmussen & Rosiński (2001), J. Appl. Prob. 38(2), 482–493, DOI 10.1239/jap/996986757

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::special::gamma;

use super::tempered_series::Series;
use super::tempered_series::SeriesSampler;
use super::tempered_series::Tempering;
use super::tempered_series::validate;
use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Rapidly decreasing tempered stable jump process.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Rdts<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Gaussian tempering parameter λ₊ of the positive jumps.
  pub lambda_plus: T,
  /// Gaussian tempering parameter λ₋ of the negative jumps.
  pub lambda_minus: T,
  /// Jump activity parameter alpha (corresponds to Y), with 0 < alpha < 2
  pub alpha: T,
  /// Number of time steps
  pub n: usize,
  /// Series terms; the rest enter as a Brownian motion of their mean and variance, so the two
  /// moments hold at any `j` and the law's shape once `j α / (T ‖σ‖) ≫ 1`.
  pub j: usize,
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

impl<T: FloatExt, S: SeedExt> Rdts<T, S> {
  /// Panics unless `lambda_plus > 0`, `lambda_minus > 0`, `0 < alpha < 2`, `alpha != 1` (a pole of
  /// `Γ((1 − α)/2)`), `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
  pub fn new(
    lambda_plus: T,
    lambda_minus: T,
    alpha: T,
    n: usize,
    j: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    validate(lambda_plus, lambda_minus, alpha, n, x0, t);
    Self {
      backend: Cpu,
      lambda_plus,
      lambda_minus,
      alpha,
      n,
      j,
      x0,
      t,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Rdts<T, S, B> {
  /// The horizon, one when omitted.
  fn t_max(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The grid spacing.
  fn dt(&self) -> T {
    self.t_max() / T::from_usize_(self.n - 1)
  }

  /// The standard RDTS's scale `C = (2^{-α/2} Γ(1 - α/2) (λ₊^{α-2} + λ₋^{α-2}))^{-1}`, under which
  /// `X_1` has variance one.
  fn tempering_constant(&self) -> T {
    let g = gamma(1.0 - self.alpha.to_f64().unwrap() / 2.0);
    (T::from_usize_(2).powf(-self.alpha / T::from_usize_(2))
      * T::from_f64_fast(g)
      * (self.lambda_plus.powf(self.alpha - T::from_usize_(2))
        + self.lambda_minus.powf(self.alpha - T::from_usize_(2))))
    .powi(-1)
  }

  /// The mean-compensating drift
  /// `-C Γ((1 - α) / 2) 2^{-(α + 1) / 2} (λ₊^{α-1} - λ₋^{α-1})`.
  fn drift_rate(&self, c: T) -> T {
    let g = gamma((1.0 - self.alpha.to_f64().unwrap()) / 2.0);
    -c * (T::from_f64_fast(g) / T::from_usize_(2).powf((self.alpha + T::one()) / T::from_usize_(2)))
      * (self.lambda_plus.powf(self.alpha - T::one())
        - self.lambda_minus.powf(self.alpha - T::one()))
  }

  fn series(&self) -> Series<T> {
    let c = self.tempering_constant();
    Series {
      tempering: Tempering::Gaussian,
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
      alpha: self.alpha,
      t_max: self.t_max(),
      c,
      b_t: self.drift_rate(c),
    }
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Rdts<T, S, B>
{
  /// The series constants with the launch's remainder: its drift in `b_t`, its deviation `rem_sd`.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    self.series().launch(self.j)
  }

  fn initial_value(&self) -> T {
    self.x0.unwrap_or(T::zero())
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t_max()
  }

  fn time_step(&self) -> T {
    self.dt()
  }

  /// One term per series index, as many as the host draws.
  fn series_terms(&self) -> Option<u32> {
    Some(self.j as u32)
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> Array1<T> {
    crate::traits::process::sample_host(self)
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Rdts<T, S> { lambda_plus, lambda_minus, alpha, n, j, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Rdts<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Rdts<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = RdtsSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> RdtsSampler<T, S> {
    RdtsSampler(self.series().sampler(
      self.n,
      self.j,
      self.x0.unwrap_or(T::zero()),
      self.dt(),
      &self.seed,
    ))
  }

  routed_sampling!(scalar);

  /// What a device runs here: the grid fits the kernels'
  /// per-path series cells. A longer grid samples on the host.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.n <= crate::euler::SERIES_SLOTS))
      .then_some("a grid longer than the kernels' per-path series cells")
  }
}

/// Reusable [`Rdts`] sampling state: the series' uniform and exponential sources, the
/// remainder's normal one, and a seed derived once more per fill for the arrival times.
#[doc(hidden)]
#[derive(Debug)]
pub struct RdtsSampler<T: FloatExt, S: SeedExt>(SeriesSampler<T, S>);

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for RdtsSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for RdtsSampler<T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    self
      .0
      .fill_path(out.as_slice_mut().expect("Rdts output must be contiguous"));
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.0.n;
    array1_from_fill(n, |out| self.0.fill_path(out))
  }
}

py_process_1d!(PyRdts, Rdts, "Rdts",
  sig: (lambda_plus, lambda_minus, alpha, n, j, x0=None, t=None, seed=None, dtype=None),
  params: (lambda_plus: f64, lambda_minus: f64, alpha: f64, n: usize, j: usize, x0: Option<f64>, t: Option<f64>),
  device
);
