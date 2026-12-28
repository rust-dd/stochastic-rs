//! Shot-noise series with exponential or Gaussian tempering and a Brownian remainder.
//!
//! Reference: Rosiński (2007), Thm 5.1, SPA 117(6), 677–707, DOI 10.1016/j.spa.2006.10.003

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::exp::SimdExp;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::uniform::SimdUniform;

use super::series_remainder::SeriesRemainder;
use crate::euler::EulerSpec;
use crate::params::Horizon;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::process::poisson::Poisson;
use crate::traits::FloatExt;
use crate::traits::ProcessExt;

pub(super) fn validate<T: FloatExt>(
  lambda_plus: T,
  lambda_minus: T,
  alpha: T,
  n: usize,
  x0: Option<T>,
  t: Option<T>,
) {
  require!(lambda_plus.is_finite(), lambda_plus);
  require!(lambda_minus.is_finite(), lambda_minus);
  require!(alpha.is_finite(), alpha);
  check_n(n);
  require!(x0.is_none_or(|v| v.is_finite()), x0);
  check_t(t);
  require!(lambda_plus > T::zero(), lambda_plus);
  require!(lambda_minus > T::zero(), lambda_minus);
  require!(alpha > T::zero() && alpha < T::from_usize_(2), alpha);
  require!(alpha != T::one(), alpha);
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Tempering {
  Exponential,
  Gaussian,
}

impl Tempering {
  /// The threshold is scale × E^power for a unit exponential E.
  fn threshold<T: FloatExt>(self) -> (T, T) {
    match self {
      Self::Exponential => (T::one(), T::one()),
      Self::Gaussian => (
        T::from_f64_fast(std::f64::consts::SQRT_2),
        T::from_f64_fast(0.5),
      ),
    }
  }
}

#[derive(Debug)]
pub(super) struct Series<T: FloatExt> {
  pub(super) tempering: Tempering,
  pub(super) lambda_plus: T,
  pub(super) lambda_minus: T,
  pub(super) alpha: T,
  pub(super) t_max: T,
  pub(super) c: T,
  pub(super) b_t: T,
}

impl<T: FloatExt> Series<T> {
  fn spec(&self) -> EulerSpec<T> {
    let (e_scale, e_pow) = self.tempering.threshold();
    EulerSpec::TemperedStableSeries {
      b_t: self.b_t,
      rem_sd: T::zero(),
      rate: self.alpha / (T::from_usize_(2) * self.c * self.t_max),
      inv_alpha: T::one() / self.alpha,
      e_scale,
      e_pow,
      w_plus: T::from_f64_fast(0.5),
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
    }
  }

  fn remainder(&self, spec: &EulerSpec<T>) -> SeriesRemainder {
    SeriesRemainder::of(
      spec,
      self.alpha.to_f64().unwrap(),
      self.t_max.to_f64().unwrap(),
    )
  }

  pub(super) fn launch(&self, terms: usize) -> EulerSpec<T> {
    let spec = self.spec();
    self.remainder(&spec).launch(spec, terms)
  }

  pub(super) fn sampler<S: SeedExt>(
    self,
    n: usize,
    terms: usize,
    x0: T,
    dt: T,
    seed: &S,
  ) -> SeriesSampler<T, S> {
    // The stream depends on deriving the uniform, exponential, arrival and normal sources in order.
    SeriesSampler {
      n,
      terms,
      x0,
      dt,
      uniform: SimdUniform::new(T::zero(), T::one()).seeded(seed),
      exp: SimdExp::new(T::one()).seeded(seed),
      seed: seed.derive(),
      remainder: self.remainder(&self.spec()),
      normal: SimdNormal::new(T::zero(), dt.sqrt()).seeded(seed),
      series: self,
    }
  }
}

#[derive(Debug)]
pub(super) struct SeriesSampler<T: FloatExt, S: SeedExt> {
  pub(super) n: usize,
  terms: usize,
  x0: T,
  dt: T,
  series: Series<T>,
  uniform: Seeded<SimdUniform<T>>,
  exp: Seeded<SimdExp<T>>,
  seed: S,
  remainder: SeriesRemainder,
  normal: Seeded<SimdNormal<T>>,
}

impl<T: FloatExt, S: SeedExt> SeriesSampler<T, S> {
  pub(super) fn fill_path(&mut self, out: &mut [T]) {
    if out.is_empty() {
      return;
    }
    let series = &self.series;
    let size = self.terms + 1; // Γ₀ is the origin of the Poisson process.
    let mut u = Array1::<T>::zeros(size);
    self.uniform.fill_slice(u.as_slice_mut().unwrap());
    let e = Array1::from_shape_fn(size, |_| self.exp.sample());
    let arrivals = Poisson::new(T::one(), Horizon::Events(self.terms), self.seed.derive()).sample();
    let (drift, variance) = self.remainder.rates(arrivals[self.terms].to_f64().unwrap());
    let drift = series.b_t + T::from_f64_fast(drift);
    let spread = T::from_f64_fast(variance.sqrt());
    let mut tau = Array1::<T>::zeros(size);
    self.uniform.fill_slice(tau.as_slice_mut().unwrap());
    let tau = tau * series.t_max;
    let mut jump_size = Array1::<T>::zeros(size);

    let (scale, power) = series.tempering.threshold::<T>();
    let divisor = T::from_usize_(2) * series.c * series.t_max;
    for j in 1..size {
      let v_j = if self.uniform.sample() < T::from_f64_fast(0.5) {
        series.lambda_plus
      } else {
        -series.lambda_minus
      };

      let stable = (series.alpha * arrivals[j] / divisor).powf(-T::one() / series.alpha);
      let threshold = match series.tempering {
        Tempering::Exponential => e[j],
        Tempering::Gaussian => scale * e[j].powf(power),
      };
      let tempered = threshold * u[j].powf(T::one() / series.alpha) / v_j.abs();
      jump_size[j] = stable.min_or_nan(tempered) * (v_j / v_j.abs());
    }

    let mut idx = (1..size).collect::<Vec<_>>();
    idx.sort_by(|&a, &b| tau[a].nan_last(&tau[b]));
    out[0] = self.x0;
    let mut k = 0;
    let mut cum_jumps = T::zero();
    let mut gauss = T::zero();

    for (i, point) in out.iter_mut().enumerate().skip(1) {
      let t_i = T::from_usize_(i) * self.dt;
      while k < idx.len() && tau[idx[k]] <= t_i {
        cum_jumps += jump_size[idx[k]];
        k += 1;
      }
      gauss += self.normal.sample();
      *point = self.x0 + cum_jumps + drift * t_i + spread * gauss;
    }
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::euler::EulerCoefficients;
  use crate::jump::cts::Cts;
  use crate::jump::rdts::Rdts;
  use crate::traits::PathSampler;

  #[test]
  fn zero_terms_leave_the_standard_brownian_remainder() {
    let seed = || Deterministic::new(1928);
    let cts = Cts::<f64, _>::new(2., 4., 1.4, 17, 0, Some(0.25), Some(0.5), seed());
    let rdts = Rdts::<f64, _>::new(2., 4., 1.4, 17, 0, Some(0.25), Some(0.5), seed());
    let (mut cts, mut rdts) = (cts.sampler(), rdts.sampler());
    for _ in 0..2 {
      let x = cts.sample();
      let y = rdts.sample();
      assert_eq!(x[0], 0.25);
      assert_eq!(y[0], 0.25);
      assert!(x.iter().any(|&v| v != 0.25));
      assert!(x.iter().zip(&y).all(|(&x, &y)| (x - y).abs() < 1e-12));
    }
  }

  #[test]
  fn device_series_uses_each_laws_exponential_threshold() {
    let seed = || Deterministic::new(1928);
    let cts = Cts::<f64, _>::new(2., 4., 1.4, 17, 7, None, None, seed());
    let rdts = Rdts::<f64, _>::new(2., 4., 1.4, 17, 7, None, None, seed());
    for (spec, scale, power) in [
      (cts.euler_spec(), 1., 1.),
      (rdts.euler_spec(), std::f64::consts::SQRT_2, 0.5),
    ] {
      let EulerSpec::TemperedStableSeries {
        e_scale,
        e_pow,
        w_plus,
        ..
      } = spec
      else {
        panic!("expected tempered series")
      };
      assert_eq!((e_scale, e_pow, w_plus), (scale, power, 0.5));
    }
    assert_ne!(cts.sample(), rdts.sample());
  }
}
