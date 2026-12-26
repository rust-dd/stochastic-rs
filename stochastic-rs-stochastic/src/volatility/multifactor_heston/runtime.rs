//! The host path for a factor count supplied at runtime.

use super::*;
use crate::device::HostBackend;

#[derive(Clone)]
pub(super) struct Runtime<T: FloatExt, S: SeedExt, B = Cpu> {
  pub(super) v0: Vec<T>,
  pub(super) n: usize,
  s0: T,
  kappa: Vec<T>,
  theta: Vec<T>,
  sigma: Vec<T>,
  mu: T,
  cgns: Vec<Cgns<T, Unseeded, B>>,
  boundary: VarianceBoundary,
  seed: S,
}

impl<T: FloatExt, S: SeedExt> Runtime<T, S> {
  pub(super) fn new(
    s0: T,
    v0: Vec<T>,
    kappa: Vec<T>,
    theta: Vec<T>,
    sigma: Vec<T>,
    rho: Vec<T>,
    mu: T,
    n: usize,
    t: Option<T>,
    boundary: VarianceBoundary,
    seed: S,
  ) -> Self {
    validate_params(s0, &v0, &kappa, &theta, &sigma, &rho, mu, n, t);
    Self {
      s0,
      v0: v0.into_iter().map(|x| boundary.observed(x)).collect(),
      kappa,
      theta,
      sigma,
      mu,
      n,
      cgns: factor_drivers(&rho, n, t),
      boundary,
      seed,
    }
  }
}

pub(super) struct Draw<'a, T: FloatExt, S: SeedExt, B> {
  model: &'a Runtime<T, S, B>,
  seed: S,
}

impl<T: FloatExt, S: SeedExt, B: HostBackend> crate::traits::Sealed for Runtime<T, S, B> {}
impl<T: FloatExt, S: SeedExt, B: HostBackend> crate::traits::Sealed for Draw<'_, T, S, B> {}

impl<T: FloatExt, S: SeedExt, B: HostBackend> ProcessExt<T> for Runtime<T, S, B> {
  type Output = Vec<Array1<T>>;
  type Sampler<'a>
    = Draw<'a, T, S, B>
  where
    Self: 'a;

  fn sampler(&self) -> Self::Sampler<'_> {
    Draw {
      model: self,
      seed: self.seed.derive(),
    }
  }

  fn device_fallback(&self) -> Option<&'static str> {
    Some(FACTOR_LIMIT)
  }
}

impl<T: FloatExt, S: SeedExt, B: HostBackend> PathSampler<T> for Draw<'_, T, S, B> {
  type Output = Vec<Array1<T>>;

  fn sample(&mut self) -> Self::Output {
    let mut out = vec![Array1::zeros(self.model.n); 1 + self.model.v0.len()];
    self.sample_into(&mut out);
    out
  }

  fn sample_into(&mut self, out: &mut Self::Output) {
    let p = self.model;
    let (spot, factors) = out
      .split_first_mut()
      .expect("a spot and at least one factor");
    let mut rows = factors
      .iter_mut()
      .map(|row| row.as_slice_mut().expect("contiguous factor paths"))
      .collect::<Vec<_>>();
    fill_factors(
      spot.as_slice_mut().expect("contiguous spot"),
      &mut rows,
      p.s0,
      &mut p.v0.clone(),
      &p.kappa,
      &p.theta,
      &p.sigma,
      p.mu,
      p.cgns[0].dt(),
      &p.cgns,
      p.boundary,
      &self.seed,
    );
  }
}
