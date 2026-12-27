//! The standard classical tempered stable process of Kim, Rachev, Bianchi & Fabozzi: one scale
//! `C`, set for unit variance per unit time. `2CT` is the Lévy mass, `R_J` the Gaussian remainder.
//!
//! $$
//! \nu(dx)=C\left(e^{-\lambda_+ x}x^{-1-\alpha}\mathbf 1_{x>0}
//! +e^{-\lambda_-|x|}|x|^{-1-\alpha}\mathbf 1_{x<0}\right)dx,\quad
//! C=\left(\Gamma(2-\alpha)(\lambda_+^{\alpha-2}+\lambda_-^{\alpha-2})\right)^{-1}
//! $$
//!
//! $$
//! X_t=\sum_{j=1}^{J}\Big(\Big(\frac{\alpha\Gamma_j}{2CT}\Big)^{-1/\alpha}\wedge
//! E_j\\,U_j^{1/\alpha}\\,|V_j|^{-1}\Big)\frac{V_j}{|V_j|}\mathbf 1_{\\{\tau_j\le t\\}}+b_T\\,t
//! +R_J(t),
//! $$
//!
//! $$
//! \Gamma_j-\Gamma_{j-1},\\,E_j\sim\mathrm{Exp}(1),\quad U_j,\\,\tau_j/T\sim U(0,1),\quad
//! P(V_j=\lambda_+)=P(V_j=-\lambda_-)=\tfrac12
//! $$
//!
//! Reference: Rosiński (2007), Thm 5.1, SPA 117(6), 677–707, DOI 10.1016/j.spa.2006.10.003
//! Reference: Asmussen & Rosiński (2001), J. Appl. Prob. 38(2), 482–493, DOI 10.1239/jap/996986757
//! Reference: Kim et al. (2010), JBF 34(9), 2096–2109, DOI 10.1016/j.jbankfin.2010.01.015
//! Reference: Bianchi et al. (2010), Springer, 33–42, DOI 10.1007/978-88-470-1481-7_4
//!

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

/// Cts process (Classical Tempered Stable process)
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Cts<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Tempering rate λ₊ of the positive jumps, CGMY's M.
  pub lambda_plus: T,
  /// Tempering rate λ₋ of the negative jumps, CGMY's G.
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

impl<T: FloatExt, S: SeedExt> Cts<T, S> {
  /// Panics unless `lambda_plus > 0`, `lambda_minus > 0`, `0 < alpha < 2`, `alpha != 1` (a pole of
  /// `Γ(1 − α)`), `n >= 2`, a given `t` is positive and finite, and every parameter is finite.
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

impl<T: FloatExt, S: SeedExt, B> Cts<T, S, B> {
  /// The horizon, one when omitted.
  fn t_max(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The grid spacing.
  fn dt(&self) -> T {
    self.t_max() / T::from_usize_(self.n - 1)
  }

  /// The scale `C = (Γ(2 - α) (λ₊^{α-2} + λ₋^{α-2}))^{-1}` that normalises
  /// the law's variance to one.
  fn tempering_constant(&self) -> T {
    let g = gamma(2.0 - self.alpha.to_f64().unwrap());
    (T::from_f64_fast(g)
      * (self.lambda_plus.powf(self.alpha - T::from_usize_(2))
        + self.lambda_minus.powf(self.alpha - T::from_usize_(2))))
    .powi(-1)
  }

  /// The mean-compensating drift `-C Γ(1 - α) (λ₊^{α-1} - λ₋^{α-1})`.
  fn drift_rate(&self, c: T) -> T {
    let g = gamma(1.0 - self.alpha.to_f64().unwrap());
    -c * T::from_f64_fast(g)
      * (self.lambda_plus.powf(self.alpha - T::one())
        - self.lambda_minus.powf(self.alpha - T::one()))
  }

  fn series(&self) -> Series<T> {
    let c = self.tempering_constant();
    Series {
      tempering: Tempering::Exponential,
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
  for Cts<T, S, B>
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

backend_switch!([T: FloatExt, S: SeedExt] Cts<T, S> { lambda_plus, lambda_minus, alpha, n, j, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Cts<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Cts<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = CtsSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> CtsSampler<T, S> {
    CtsSampler(self.series().sampler(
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

/// Reusable [`Cts`] sampling state: the series' uniform and exponential sources, the
/// remainder's normal one, and a seed derived once more per fill for the arrival times.
#[doc(hidden)]
#[derive(Debug)]
pub struct CtsSampler<T: FloatExt, S: SeedExt>(SeriesSampler<T, S>);

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for CtsSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for CtsSampler<T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    self
      .0
      .fill_path(out.as_slice_mut().expect("Cts output must be contiguous"));
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.0.n;
    array1_from_fill(n, |out| self.0.fill_path(out))
  }
}

py_process_1d!(PyCts, Cts, "Cts",
  sig: (lambda_plus, lambda_minus, alpha, n, j, x0=None, t=None, seed=None, dtype=None),
  params: (lambda_plus: f64, lambda_minus: f64, alpha: f64, n: usize, j: usize, x0: Option<f64>, t: Option<f64>),
  device
);
