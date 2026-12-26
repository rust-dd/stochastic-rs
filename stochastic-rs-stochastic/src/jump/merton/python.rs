use super::*;

use stochastic_rs_core::simd_rng::Deterministic;

/// Sample Merton paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Merton", module = "stochastic_rs", dict)]
pub struct PyMerton {
  inner_f32: Option<Merton<f32, crate::traits::CallableDist<f32>>>,
  inner_f64: Option<Merton<f64, crate::traits::CallableDist<f64>>>,
  seeded_f32: Option<
    Merton<f32, crate::traits::CallableDist<f32>, stochastic_rs_core::simd_rng::Deterministic>,
  >,
  seeded_f64: Option<
    Merton<f64, crate::traits::CallableDist<f64>, stochastic_rs_core::simd_rng::Deterministic>,
  >,
}

py_process_methods!(PyMerton, array1, py_dispatch, {
  callbacks: [jumps.law],
  #[new]
  #[pyo3(signature = (alpha, sigma, lambda_, theta, distribution, n, x0=None, t=None, seed=None, dtype=None))]
  fn new(
    alpha: f64,
    sigma: f64,
    lambda_: f64,
    theta: f64,
    distribution: crate::python_params::Callable,
    n: usize,
    x0: Option<f64>,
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
      match dtype.unwrap_or_default().as_str() {
        "f32" => {
          let jump_dist = crate::traits::CallableDist::new(distribution.0);
          match seed {
            Some(sd) => {
              s.seeded_f32 = Some(Merton::new(
                alpha as f32,
                sigma as f32,
                lambda_ as f32,
                theta as f32,
                jump_dist,
                n,
                x0.map(|v| v as f32),
                t.map(|v| v as f32),
                Deterministic::new(sd),
              ));
            }
            None => {
              s.inner_f32 = Some(Merton::new(
                alpha as f32,
                sigma as f32,
                lambda_ as f32,
                theta as f32,
                jump_dist,
                n,
                x0.map(|v| v as f32),
                t.map(|v| v as f32),
                Unseeded,
              ));
            }
          }
        }
        _ => {
          let jump_dist = crate::traits::CallableDist::new(distribution.0);
          match seed {
            Some(sd) => {
              s.seeded_f64 = Some(Merton::new(
                alpha,
                sigma,
                lambda_,
                theta,
                jump_dist,
                n,
                x0,
                t,
                Deterministic::new(sd),
              ));
            }
            None => {
              s.inner_f64 = Some(Merton::new(
                alpha, sigma, lambda_, theta, jump_dist, n, x0, t, Unseeded,
              ));
            }
          }
        }
      }
      s
    })
  }
});
