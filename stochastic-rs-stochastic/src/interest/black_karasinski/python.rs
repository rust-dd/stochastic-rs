use super::*;

/// The initial rate `r0` must be finite and strictly positive. It defaults to one.
/// Sample BlackKarasinski paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "BlackKarasinski", module = "stochastic_rs", dict)]
pub struct PyBlackKarasinski {
  inner_f32: Option<BlackKarasinski<f32>>,
  inner_f64: Option<BlackKarasinski<f64>>,
  seeded_f32: Option<BlackKarasinski<f32, crate::python_device::SharedSeed>>,
  seeded_f64: Option<BlackKarasinski<f64, crate::python_device::SharedSeed>>,
  device: crate::python_device::Device,
}

py_process_methods!(PyBlackKarasinski, array1, py_device_dispatch, {
  callbacks: [theta],
  #[new]
  #[pyo3(signature = (theta, a, sigma, n, r0=None, t=None, seed=None, dtype=None, device=None))]
  fn new(
    theta: crate::python_params::Callable,
    a: f64,
    sigma: f64,
    n: usize,
    r0: Option<f64>,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
    device: Option<&str>,
  ) -> pyo3::PyResult<Self> {
    let device = crate::python_device::Device::parse(device, dtype.unwrap_or_default().as_str())?;
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, device, |F, src| BlackKarasinski::new(
        Fn1D::Py(theta.0),
        a as F,
        sigma as F,
        n,
        r0.map(|x| x as F),
        t.map(|x| x as F),
        src
      ))
    })
  }
});
