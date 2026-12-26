use super::*;

/// Sample CirPlusPlus paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "CirPlusPlus", module = "stochastic_rs", dict)]
pub struct PyCirPlusPlus {
  inner_f32: Option<CirPlusPlus<f32>>,
  inner_f64: Option<CirPlusPlus<f64>>,
  seeded_f32: Option<CirPlusPlus<f32, crate::python_device::SharedSeed>>,
  seeded_f64: Option<CirPlusPlus<f64, crate::python_device::SharedSeed>>,
  device: crate::python_device::Device,
}

py_process_methods!(PyCirPlusPlus, array1, py_device_dispatch, {
  callbacks: [phi],
  #[new]
  #[pyo3(signature = (kappa, theta, sigma, phi, n, x0=None, t=None, boundary=None, seed=None, dtype=None, device=None))]
  fn new(
    kappa: f64,
    theta: f64,
    sigma: f64,
    phi: crate::python_params::Callable,
    n: usize,
    x0: Option<f64>,
    t: Option<f64>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
    device: Option<&str>,
  ) -> pyo3::PyResult<Self> {
    let device = crate::python_device::Device::parse(device, dtype.unwrap_or_default().as_str())?;
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, device, |F, src| CirPlusPlus::new(
        kappa as F,
        theta as F,
        sigma as F,
        Fn1D::Py(phi.0),
        n,
        x0.map(|x| x as F),
        t.map(|x| x as F),
        crate::python_params::boundary(boundary),
        src
      ))
    })
  }
});
