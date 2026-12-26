use super::*;

// Hand-written: `new` takes a `VolterraKernelSpec`, not the flat list `py_process_1d!` expands.
/// Sample Volterra paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Volterra", module = "stochastic_rs", dict)]
pub struct PyVolterra {
  inner_f32: Option<Volterra<f32>>,
  inner_f64: Option<Volterra<f64>>,
  seeded_f32: Option<Volterra<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<Volterra<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(PyVolterra, array1, py_dispatch, {
  /// `kernel` is `"fbm"`, `"power_law"` (alias `"powerlaw"`) or `"exponential"` and `param` its
  /// Hurst $H$, exponent $\gamma$ or decay $\beta$; `n` grid points over `t` (default 1); a `seed`.
  #[new]
  #[pyo3(signature = (kernel, param, n, t = None, seed=None, dtype=None))]
  fn new(
    kernel: &str,
    param: f64,
    n: usize,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, |F, src| Volterra::new(
        crate::python_params::kernel::<F>(kernel, param),
        n,
        t.map(|x| x as F),
        src
      ))
    })
  }
});
