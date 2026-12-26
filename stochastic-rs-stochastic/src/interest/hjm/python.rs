use super::*;

/// Sample Hjm paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Hjm", module = "stochastic_rs", dict)]
pub struct PyHjm {
  inner_f32: Option<Hjm<f32>>,
  inner_f64: Option<Hjm<f64>>,
  seeded_f32: Option<Hjm<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<Hjm<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(PyHjm, py_dispatch, |p| Some(&[3, p.n][..]), {
  callbacks: [a, b, p, q, v, alpha, sigma],
  #[new]
  #[pyo3(signature = (a, b, p, q, v, alpha, sigma, n, r0=None, p0=None, f0=None, t=None, seed=None, dtype=None))]
  fn new(
    a: crate::python_params::Callable,
    b: crate::python_params::Callable,
    p: crate::python_params::Callable,
    q: crate::python_params::Callable,
    v: crate::python_params::Callable,
    alpha: crate::python_params::Callable,
    sigma: crate::python_params::Callable,
    n: usize,
    r0: Option<f64>,
    p0: Option<f64>,
    f0: Option<f64>,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    use crate::traits::Fn2D;
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, |F, src| Hjm::new(
        Fn1D::Py(a.0),
        Fn1D::Py(b.0),
        Fn2D::Py(p.0),
        Fn2D::Py(q.0),
        Fn2D::Py(v.0),
        Fn2D::Py(alpha.0),
        Fn2D::Py(sigma.0),
        n,
        r0.map(|x| x as F),
        p0.map(|x| x as F),
        f0.map(|x| x as F),
        t.map(|x| x as F),
        src
      ))
    })
  }
});
