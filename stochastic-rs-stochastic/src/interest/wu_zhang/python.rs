use super::*;

use stochastic_rs_core::simd_rng::Deterministic;

/// Sample WuZhang paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "WuZhang", module = "stochastic_rs", dict)]
pub struct PyWuZhangD {
  inner_f32: Option<WuZhang<f32>>,
  inner_f64: Option<WuZhang<f64>>,
  seeded_f32: Option<WuZhang<f32, Deterministic>>,
  seeded_f64: Option<WuZhang<f64, Deterministic>>,
}

fn build<T: FloatExt, S: SeedExt>(
  [alpha, beta, nu, lambda, x0, v0]: [Array1<T>; 6],
  xn: usize,
  n: usize,
  t: Option<T>,
  seed: S,
  boundary: VarianceBoundary,
) -> WuZhang<T, S> {
  WuZhang::new(alpha, beta, nu, lambda, x0, v0, xn, t, n, seed).with_boundary(boundary)
}

py_process_methods!(PyWuZhangD, py_dispatch, |p| Some(&[2 * p.xn, p.n][..]), {
  /// Euler variance boundary. Choose "full_truncation" (default), "absorption" or "reflect".
  #[new]
  #[pyo3(signature = (alpha, beta, nu, lambda_, x0, v0, xn, n, t=None, seed=None, dtype=None, *, boundary=None))]
  fn new(
    alpha: Vec<f64>,
    beta: Vec<f64>,
    nu: Vec<f64>,
    lambda_: Vec<f64>,
    x0: Vec<f64>,
    v0: Vec<f64>,
    xn: usize,
    n: usize,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      let data = [alpha, beta, nu, lambda_, x0, v0];
      let boundary = crate::python_params::boundary(boundary);
      let mut process = Self {
        inner_f32: None,
        inner_f64: None,
        seeded_f32: None,
        seeded_f64: None,
      };
      if dtype == Some(stochastic_rs_core::python::Dtype::F32) {
        let data = data.map(|row| Array1::from_iter(row.into_iter().map(|x| x as f32)));
        let t = t.map(|x| x as f32);
        if let Some(s) = seed {
          process.seeded_f32 = Some(build(data, xn, n, t, Deterministic::new(s), boundary));
        } else {
          process.inner_f32 = Some(build(data, xn, n, t, Unseeded, boundary));
        }
      } else {
        let data = data.map(Array1::from_vec);
        if let Some(s) = seed {
          process.seeded_f64 = Some(build(data, xn, n, t, Deterministic::new(s), boundary));
        } else {
          process.inner_f64 = Some(build(data, xn, n, t, Unseeded, boundary));
        }
      }
      process
    })
  }
});
