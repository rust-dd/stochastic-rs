use super::*;

use stochastic_rs_core::simd_rng::Deterministic;

/// Sample RoughBergomi paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "RoughBergomi", module = "stochastic_rs", dict)]
pub struct PyRoughBergomi {
  inner_f32: Option<RoughBergomi<f32>>,
  inner_f64: Option<RoughBergomi<f64>>,
  seeded_f32: Option<RoughBergomi<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<RoughBergomi<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(PyRoughBergomi, pair, py_dispatch, {
  #[new]
  #[pyo3(signature = (hurst, nu, r, rho, n, v0, s0, t=None, seed=None, dtype=None))]
  fn new(
    hurst: f64,
    nu: f64,
    r: f64,
    rho: f64,
    n: usize,
    v0: f64,
    s0: f64,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      let mut s = Self {
        inner_f32: None,
        inner_f64: None,
        seeded_f32: None,
        seeded_f64: None,
      };
      match (seed, dtype.unwrap_or_default().as_str()) {
        (Some(sd), "f32") => {
          s.seeded_f32 = Some(RoughBergomi::new(
            hurst as f32,
            nu as f32,
            v0 as f32,
            s0 as f32,
            r as f32,
            rho as f32,
            n,
            t.map(|v| v as f32),
            Deterministic::new(sd),
          ));
        }
        (Some(sd), _) => {
          s.seeded_f64 = Some(RoughBergomi::new(
            hurst,
            nu,
            v0,
            s0,
            r,
            rho,
            n,
            t,
            Deterministic::new(sd),
          ));
        }
        (None, "f32") => {
          s.inner_f32 = Some(RoughBergomi::new(
            hurst as f32,
            nu as f32,
            v0 as f32,
            s0 as f32,
            r as f32,
            rho as f32,
            n,
            t.map(|v| v as f32),
            Unseeded,
          ));
        }
        (None, _) => {
          s.inner_f64 = Some(RoughBergomi::new(hurst, nu, v0, s0, r, rho, n, t, Unseeded));
        }
      }
      s
    })
  }
});
