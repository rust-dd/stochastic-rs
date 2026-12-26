use super::*;

/// Sample MultiGbm paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "MultiGbm", module = "stochastic_rs", dict)]
pub struct PyMultiGbm {
  inner_f32: Option<MultiGbm<f32>>,
  inner_f64: Option<MultiGbm<f64>>,
  seeded_f32: Option<MultiGbm<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<MultiGbm<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(PyMultiGbm, py_dispatch, |p| Some(&[p.mu.len(), p.n][..]), {
  /// Correlated multi-asset GBM: `mu`, `sigma`, `x0` per asset, `rho` the
  /// `k × k` correlation matrix, `n` grid points over `[0, t]`.
  #[new]
  #[pyo3(signature = (mu, sigma, rho, n, x0, t=None, seed=None, dtype=None))]
  fn new(
    mu: Vec<f64>,
    sigma: Vec<f64>,
    rho: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    n: usize,
    x0: Vec<f64>,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, |F, src| MultiGbm::new(
        Array1::from_iter(mu.into_iter().map(|x| x as F)),
        Array1::from_iter(sigma.into_iter().map(|x| x as F)),
        rho.as_array().mapv(|x| x as F),
        n,
        Array1::from_iter(x0.into_iter().map(|x| x as F)),
        t.map(|x| x as F),
        src
      ))
    })
  }
});
