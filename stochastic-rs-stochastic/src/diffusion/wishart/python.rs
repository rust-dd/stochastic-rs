use super::*;

/// Sample Wishart paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Wishart", module = "stochastic_rs", dict)]
pub struct PyWishart {
  inner_f32: Option<Wishart<f32>>,
  inner_f64: Option<Wishart<f64>>,
  seeded_f32: Option<Wishart<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<Wishart<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(
  PyWishart,
  py_dispatch,
  |p| Some(&[p.n, p.x0.nrows(), p.x0.ncols()][..]),
  {
    /// Wishart process with degree `alpha`, drift `b`, volatility `a` and
    /// initial matrix `x0` (all `d × d` arrays), `n` grid points over `[0, t]`.
    #[new]
    #[pyo3(signature = (alpha, b, a, x0, n, t=None, seed=None, dtype=None))]
    fn new(
      alpha: f64,
      b: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
      a: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
      x0: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
      n: usize,
      t: Option<f64>,
      seed: Option<u64>,
      dtype: Option<stochastic_rs_core::python::Dtype>,
    ) -> pyo3::PyResult<Self> {
      stochastic_rs_distributions::python::value_error_on_panic(|| {
        py_build!(dtype, seed, |F, src| Wishart::new(
          alpha as F,
          b.as_array().mapv(|x| x as F),
          a.as_array().mapv(|x| x as F),
          x0.as_array().mapv(|x| x as F),
          n,
          t.map(|x| x as F),
          src
        ))
      })
    }

    /// Mean of the matrix at time t.
    fn mean(&self, py: pyo3::Python<'_>, t: f64) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
      py_dispatch!(self, |p| crate::python_paths::one(py, || p.mean(t as _)))
    }
    /// Matrix Laplace transform for a symmetric argument v.
    fn laplace_transform(
      &self,
      py: pyo3::Python<'_>,
      v: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
      t: f64,
    ) -> pyo3::PyResult<f64> {
      stochastic_rs_distributions::python::runtime_error_on_panic(|| {
        py_dispatch!(self, |p| {
          let v = v.as_array().mapv(|x| x as _);
          py.detach(|| crate::python_paths::scalar(p.laplace_transform(&v, t as _)))
        })
      })
    }
  }
);
