//! CGMY by `J` terms of Rosiński's series and their Gaussian remainder `R_J`; `C` is an input.
//!
//! $$
//! \nu(dx)=C\left(e^{-Mx}x^{-1-Y}\mathbf 1_{x>0}+e^{-G|x|}|x|^{-1-Y}\mathbf 1_{x<0}\right)dx
//! $$
//!
//! No drift at any `Y`: the mean is `C Γ(1 − Y)(M^{Y−1} − G^{Y−1}) t`, `C ln(G/M) t` at `Y = 1`.
//!
//! $$
//! \ln\mathbb E\\,e^{iuX(t)}=tC\\,\Gamma(-Y)\left((M-iu)^Y-M^Y+(G+iu)^Y-G^Y\right)
//! $$
//!
//! $$
//! X(t)=\sum_{j=1}^{J}\Big(\Big(\frac{Y\Gamma_j}{2CT}\Big)^{-1/Y}\wedge
//! E_j\\,U_j^{1/Y}\\,|V_j|^{-1}\Big)\frac{V_j}{|V_j|}\mathbf 1_{\\{\tau_j\le t\\}}+R_J(t),\quad
//! V_j\in\\{+M,-G\\},\ P(V_j=+M)=P(V_j=-G)=\tfrac12
//! $$
//!
//! Reference: Carr, Geman, Madan & Yor (2002), J. Business 75(2), 305–332, DOI 10.1086/338705
//! Reference: Rosiński (2007), Stoch. Proc. Appl. 117(6), 677–707, DOI 10.1016/j.spa.2006.10.003
//! Reference: Asmussen & Rosiński (2001), J. Appl. Prob. 38(2), 482–493, DOI 10.1239/jap/996986757

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::exp::SimdExp;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::special::gamma;
use stochastic_rs_distributions::uniform::SimdUniform;

use crate::buffer::array1_from_fill;
use crate::device::Cpu;
use crate::jump::series_remainder::SeriesRemainder;
use crate::params::Horizon;
use crate::process::poisson::Poisson;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Tempered stable jumps with distinct exponential damping on the two tails.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Cgmy<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Overall jump intensity scale C > 0
  pub c: T,
  /// Tempering rate of the positive jumps, CGMY's M > 0.
  pub lambda_plus: T,
  /// Tempering rate of the negative jumps, CGMY's G > 0.
  pub lambda_minus: T,
  /// Activity parameter Y in (0, 2)
  pub alpha: T, // Y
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

impl<T: FloatExt, S: SeedExt> Cgmy<T, S> {
  /// Panics unless a given `t` is positive and finite, `c > 0`, `lambda_plus > 0`,
  /// `lambda_minus > 0`, `0 < alpha < 2`, `n >= 2`, `j >= 2`, and every parameter is finite.
  pub fn new(
    c: T,
    lambda_plus: T,
    lambda_minus: T,
    alpha: T,
    n: usize,
    j: usize,
    x0: Option<T>,
    t: Option<T>,
    seed: S,
  ) -> Self {
    assert!(
      c.is_finite(),
      "c must satisfy `c.is_finite()`, got c = {c:?}"
    );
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
      x0.is_none_or(|v| v.is_finite()),
      "x0 must satisfy `x0.is_none_or(|v| v.is_finite())`, got x0 = {x0:?}"
    );
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    assert!(
      c > T::zero(),
      "c must satisfy `c > T::zero()`, got c = {c:?}"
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
    assert!(n >= 2, "n must satisfy `n >= 2`, got n = {n:?}");
    assert!(j >= 2, "j must satisfy `j >= 2`, got j = {j:?}");

    Self {
      backend: Cpu,
      c,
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

  /// Optional helper if you still want your old "unit variance at t=1" normalization:
  /// Var(X_1) = C Γ(2-Y) (G^{Y-2} + M^{Y-2})
  pub fn c_for_unit_variance(lambda_plus: T, lambda_minus: T, alpha: T) -> T {
    let g2 = gamma(2.0 - alpha.to_f64().unwrap());
    (T::from_f64_fast(g2)
      * (lambda_plus.powf(alpha - T::from_usize_(2))
        + lambda_minus.powf(alpha - T::from_usize_(2))))
    .powi(-1)
  }
}

impl<T: FloatExt, S: SeedExt, B> Cgmy<T, S, B> {
  /// The horizon, one when omitted.
  fn t_max(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  /// The grid spacing.
  fn dt(&self) -> T {
    self.t_max() / T::from_usize_(self.n - 1)
  }

  /// The series constants folded once: the arrival bound's rate `Y / (2 C T)`,
  /// the exponential draw entering plainly, and the two sides equally likely.
  fn series_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::TemperedStableSeries {
      b_t: T::zero(),
      rem_sd: T::zero(),
      rate: self.alpha / (T::from_usize_(2) * self.c * self.t_max()),
      inv_alpha: T::one() / self.alpha,
      e_scale: T::one(),
      e_pow: T::one(),
      w_plus: T::from_f64_fast(0.5),
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
    }
  }

  /// What the series drops past its `j`-th term, from the constants of [`Self::series_spec`].
  fn remainder(&self) -> SeriesRemainder {
    let f = |v: T| v.to_f64().unwrap();
    SeriesRemainder::of(&self.series_spec(), f(self.alpha), f(self.t_max()))
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerCoefficients<T>
  for Cgmy<T, S, B>
{
  /// The series constants with the launch's remainder: its drift in `b_t`, its deviation `rem_sd`.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    self.remainder().launch(self.series_spec(), self.j)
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
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Cgmy<T, S> { c, lambda_plus, lambda_minus, alpha, n, j, x0, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Cgmy<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Cgmy<T, S, B> {
  type Output = Array1<T>;
  type Sampler<'s>
    = CgmySampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> CgmySampler<T, S> {
    // The uniform, Exp(1), arrival and normal sources are derived from `self.seed` in this order,
    // which the seeded streams depend on.
    let t_max = self.t_max();
    let dt = self.dt();

    CgmySampler {
      n: self.n,
      j: self.j,
      scratch: None,
      c: self.c,
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
      alpha: self.alpha,
      x0: self.x0.unwrap_or(T::zero()),
      t_max,
      dt,
      uniform: SimdUniform::<T>::new(T::zero(), T::one()).seeded(&self.seed),
      exp: SimdExp::<T>::new(T::one()).seeded(&self.seed),
      seed: self.seed.derive(),
      remainder: self.remainder(),
      normal: SimdNormal::<T>::new(T::zero(), dt.sqrt()).seeded(&self.seed),
    }
  }

  /// Through the Euler engine when the grid fits the kernels' per-path series cells; a longer
  /// grid stays on the host, chunked as [`ProcessExt`] chunks.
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

  /// What a device runs here: the grid fits the kernels'
  /// per-path series cells. A longer grid samples on the host.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.n <= crate::euler::SERIES_SLOTS))
      .then_some("a grid longer than the kernels' per-path series cells")
  }
}

/// Reusable [`Cgmy`] sampling state: the series' uniform and exponential sources, the
/// remainder's normal one, and a seed derived once more per fill for the arrival times.
#[doc(hidden)]
#[derive(Debug)]
pub struct CgmySampler<T: FloatExt, S: SeedExt> {
  n: usize,
  j: usize,
  scratch: Option<SeriesScratch<T>>,
  c: T,
  lambda_plus: T,
  lambda_minus: T,
  alpha: T,
  x0: T,
  t_max: T,
  dt: T,
  uniform: Seeded<SimdUniform<T>>,
  exp: Seeded<SimdExp<T>>,
  seed: S,
  remainder: SeriesRemainder,
  normal: Seeded<SimdNormal<T>>,
}

#[derive(Debug)]
struct SeriesScratch<T> {
  u: Array1<T>,
  arrivals: Array1<T>,
  tau: Array1<T>,
  jumps: Array1<T>,
  order: Vec<usize>,
}

impl<T: FloatExt, S: SeedExt> CgmySampler<T, S> {
  fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }

    let t_max = self.t_max;
    let dt = self.dt;
    let c = self.c;

    // Index zero is the origin. Both uniform fills and the exponential stream include its draw.
    let size = self.j + 1;
    let SeriesScratch {
      u,
      arrivals,
      tau,
      jumps,
      order,
    } = self.scratch.get_or_insert_with(|| SeriesScratch {
      u: Array1::zeros(size),
      arrivals: Array1::zeros(size),
      tau: Array1::zeros(size),
      jumps: Array1::zeros(size),
      order: (1..size).collect(),
    });
    self.uniform.fill_slice(u.as_slice_mut().unwrap());
    for x in jumps.iter_mut() {
      *x = self.exp.sample();
    }
    Poisson::new(T::one(), Horizon::Events(self.j), self.seed.derive())
      .sampler()
      .sample_into(arrivals);
    let (drift, variance) = self.remainder.rates(arrivals[self.j].to_f64().unwrap());
    let drift = T::from_f64_fast(drift);
    let spread = T::from_f64_fast(variance.sqrt());

    let tau = tau.as_slice_mut().unwrap();
    self.uniform.fill_slice(tau);
    let u = u.as_slice().unwrap();
    let jumps = jumps.as_slice_mut().unwrap();
    let arrivals = arrivals.as_slice().unwrap();
    let divisor = T::from_usize_(2) * c * t_max;
    for j in 1..size {
      tau[j] = tau[j] * t_max;
      order[j - 1] = j;
      let v_j = if self.uniform.sample() < T::from_f64_fast(0.5) {
        self.lambda_plus
      } else {
        -self.lambda_minus
      };

      let term1 = (self.alpha * arrivals[j] / divisor).powf(-T::one() / self.alpha);
      let term2 = jumps[j] * u[j].powf(T::one() / self.alpha) / v_j.abs();
      jumps[j] = term1.min(term2) * (v_j / v_j.abs());
    }

    // Ties must sum in series order even when the previous path left a different permutation.
    order.sort_unstable_by(|&a, &b| tau[a].nan_last(&tau[b]));
    for ties in order.chunk_by_mut(|&a, &b| tau[a] == tau[b]) {
      if ties.len() > 1 {
        ties.sort_unstable();
      }
    }

    out[0] = self.x0;

    let mut k: usize = 0;
    let mut cum_jumps = T::zero();
    let mut gauss = T::zero();

    for i in 1..out.len() {
      let t_i = T::from_usize_(i) * dt;

      while k < order.len() && tau[order[k]] <= t_i {
        cum_jumps += jumps[order[k]];
        k += 1;
      }

      gauss += self.normal.sample();
      out[i] = self.x0 + cum_jumps + drift * t_i + spread * gauss;
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for CgmySampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for CgmySampler<T, S> {
  type Output = Array1<T>;

  fn sample_into(&mut self, out: &mut Array1<T>) {
    self.fill_path(out.as_slice_mut().expect("Cgmy output must be contiguous"));
  }

  fn sample(&mut self) -> Array1<T> {
    let n = self.n;
    array1_from_fill(n, |out| self.fill_path(out))
  }
}

py_process_1d!(PyCgmy, Cgmy, "Cgmy",
  sig: (c, lambda_plus, lambda_minus, alpha, n, j, x0=None, t=None, seed=None, dtype=None),
  params: (c: f64, lambda_plus: f64, lambda_minus: f64, alpha: f64, n: usize, j: usize, x0: Option<f64>, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::traits::RealExt;

  #[test]
  fn repeated_truncations_keep_all_jumps_in_stable_time_order() {
    for terms in [2, 64, 8192] {
      let model = Cgmy::new(
        0.5_f32,
        5.0,
        7.0,
        1.2,
        17,
        terms,
        Some(1.0),
        Some(1.25),
        Deterministic::new(73),
      );
      let mut sampler = model.sampler();
      let mut normal = sampler.normal.clone();
      let mut path = Array1::zeros(17);
      for _ in 0..4 {
        sampler.sample_into(&mut path);
        let work = sampler.scratch.as_ref().unwrap();
        let mut order = (1..=terms).collect::<Vec<_>>();
        order.sort_by(|&a, &b| work.tau[a].nan_last(&work.tau[b]));
        assert_eq!(work.order, order);
        assert_eq!(work.arrivals.len(), terms + 1);
        assert_eq!(work.arrivals[0], 0.0);
        let (drift, variance) = sampler.remainder.rates(work.arrivals[terms] as f64);
        let jumps = order.iter().fold(0.0, |sum, &i| sum + work.jumps[i]);
        let gauss = (1..17).fold(0.0, |sum, _| sum + normal.sample());
        let expected = 1.0 + jumps + drift as f32 * 1.25 + variance.sqrt() as f32 * gauss;
        assert_eq!(path[16], expected);
      }
    }
  }
}
