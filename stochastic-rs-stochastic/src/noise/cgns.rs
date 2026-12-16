//! Two Gaussian increment streams of variance `dt`, correlated by `rho`.
//!
//! $$
//! Z_t=L\varepsilon_t,\quad \varepsilon_t\sim\mathcal N(0,I),\ LL^\top=\Sigma
//! $$
//!

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;

use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Two Gaussian increment streams with variance dt and correlation ρ.
#[derive(Debug, Copy, Clone)]
#[non_exhaustive]
pub struct Cgns<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Instantaneous correlation ρ between the two output Gaussian streams.
  pub rho: T,
  /// Increments drawn per stream; `dt = t / n`.
  pub n: usize,
  /// Horizon of the path; `None` is a unit horizon.
  pub t: Option<T>,
  /// [`Unseeded`] or a [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> Cgns<T, S> {
  /// Panics unless `n >= 1`, a given `t` is positive and finite, `-1 <= rho <= 1`, and `rho` is
  /// finite.
  pub fn new(rho: T, n: usize, t: Option<T>, seed: S) -> Self {
    assert!(
      rho.is_finite(),
      "rho must satisfy `rho.is_finite()`, got rho = {rho:?}"
    );
    assert!(n >= 1, "n must satisfy `n >= 1`, got n = {n:?}");
    assert!(
      t.is_none_or(|t| t > T::zero() && t.is_finite()),
      "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = {t:?}"
    );
    assert!(
      (-T::one()..=T::one()).contains(&rho),
      "rho must satisfy `(-T::one()..=T::one()).contains(&rho)`, got rho = {rho:?}"
    );

    Self {
      backend: Cpu,
      rho,
      n,
      t,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> Cgns<T, S, B> {
  /// Core sampling — monomorphised per seed strategy, zero runtime branching.
  #[inline]
  pub(crate) fn sample_impl<S2: SeedExt>(&self, seed: &S2) -> [Array1<T>; 2] {
    let mut out = std::array::from_fn(|_| Array1::zeros(self.n));
    let [first, second] = &mut out;
    self.fill_increments(
      seed,
      first.as_slice_mut().unwrap(),
      second.as_slice_mut().unwrap(),
    );
    out
  }

  #[inline]
  pub(crate) fn fill_increments<S2: SeedExt>(&self, seed: &S2, first: &mut [T], second: &mut [T]) {
    assert_eq!(first.len(), self.n);
    assert_eq!(second.len(), self.n);
    if self.n == 0 {
      return;
    }
    let law = stochastic_rs_distributions::normal::SimdNormal::new(T::zero(), self.dt().sqrt());
    let mut n1 = law.seeded(seed);
    let mut n2 = law.seeded(seed);
    n1.fill_slice(first);
    n2.fill_slice(second);
    let c = (T::one() - self.rho.powi(2)).sqrt();
    for (&x, y) in first.iter().zip(second) {
      *y = self.rho * x + c * *y;
    }
  }

  /// Time in years between consecutive grid points.
  pub fn dt(&self) -> T {
    self.t.unwrap_or(T::one()) / T::from_usize_(self.n)
  }
}

/// The Euler engine's view: every grid point is one draw, so the launch steps before it writes
/// the first, and the step correlates the second component as the host does.
impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for Cgns<T, S, B>
{
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    crate::euler::EulerSpec::CorrelatedInnovation { rho: self.rho }
  }

  fn initial_state(&self) -> [T; 4] {
    [T::zero(); 4]
  }

  fn step_first(&self) -> bool {
    true
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t.unwrap_or(T::one())
  }

  fn time_step(&self) -> T {
    self.dt()
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Cgns<T, S> { rho, n, t, seed } via euler);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Cgns<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Cgns<T, S, B> {
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = CgnsSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed`, never clones it: a raw clone leaves adjacent chunks' bases one γ stride
  /// apart, where the derived tick hash-scrambles them.
  fn sampler(&self) -> CgnsSampler<T, S> {
    CgnsSampler {
      cgns: Cgns {
        backend: Cpu,
        rho: self.rho,
        n: self.n,
        t: self.t,
        seed: self.seed.derive(),
      },
    }
  }

  /// Through the Euler engine: a device draws both rows in its kernel, the host runs this
  /// process's own sampler, chunked as `ProcessExt` chunks.
  fn sample(&self) -> [Array1<T>; 2] {
    self.backend.system_sample(self)
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&[Array1<T>; 2]) -> R + Sync) -> Vec<R> {
    self.backend.system_paths_map(self, m, f)
  }

  fn sample_par(&self, m: usize) -> Vec<[Array1<T>; 2]> {
    self.backend.system_paths(self, m)
  }

  fn try_sample(&self) -> Result<[Array1<T>; 2], crate::device::DeviceError> {
    self.backend.try_system_sample(self)
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<[Array1<T>; 2]>, crate::device::DeviceError> {
    self.backend.try_system_paths(self, m)
  }
}

/// Reusable [`Cgns`] sampling state: the `Copy` generator and a seed derived once by `sampler()`,
/// so each chunk starts from a hash-mixed basis, as `sample_par` and `sample_map` need.
#[doc(hidden)]
#[derive(Debug)]
pub struct CgnsSampler<T: FloatExt, S: SeedExt> {
  cgns: Cgns<T, S>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for CgnsSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for CgnsSampler<T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [a, b] = out;
    let gn1 = a.as_slice_mut().expect("Cgns output must be contiguous");
    let gn2 = b.as_slice_mut().expect("Cgns output must be contiguous");
    self.cgns.fill_increments(&self.cgns.seed, gn1, gn2);
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    self.cgns.sample_impl(&self.cgns.seed)
  }
}

py_process_2x1d!(PyCgns, Cgns, "Cgns",
  sig: (rho, n, t=None, seed=None, dtype=None),
  params: (rho: f64, n: usize, t: Option<f64>),
  device
);

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn caller_owned_pairs_keep_within_factor_and_cross_factor_correlations() {
    use stochastic_rs_core::simd_rng::Deterministic;

    let n = 65_536;
    let seed = Deterministic::new(73);
    let mut draws = std::array::from_fn::<_, 4, _>(|_| Array1::<f64>::zeros(n));
    for ([first, second], rho) in draws.as_chunks_mut::<2>().0.iter_mut().zip([-0.7, 0.3]) {
      let model = Cgns::new(rho, n, Some(n as f64), Unseeded);
      let expected = model.sample_impl(&seed.clone());
      model.fill_increments(
        &seed,
        first.as_slice_mut().unwrap(),
        second.as_slice_mut().unwrap(),
      );
      assert_eq!(first, &expected[0]);
      assert_eq!(second, &expected[1]);
    }
    for (i, x) in draws.iter().enumerate() {
      for (j, y) in draws.iter().enumerate().skip(i + 1) {
        let target = match (i, j) {
          (0, 1) => -0.7,
          (2, 3) => 0.3,
          _ => 0.0,
        };
        let x = x - x.mean().unwrap();
        let y = y - y.mean().unwrap();
        let corr = x.dot(&y) / (x.dot(&x) * y.dot(&y)).sqrt();
        assert!((corr - target).abs() < 0.025, "pair {i}/{j}: {corr}");
      }
    }
  }

  #[test]
  #[should_panic(
    expected = "rho must satisfy `(-T::one()..=T::one()).contains(&rho)`, got rho = 1.5"
  )]
  fn a_correlation_outside_the_unit_interval_is_named_with_its_value() {
    let _ = Cgns::<f64, Unseeded>::new(1.5, 8, Some(1.0), Unseeded);
  }
}
