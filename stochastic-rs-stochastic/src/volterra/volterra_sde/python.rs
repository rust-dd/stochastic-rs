use super::*;

use crate::python_kernel::Kernel;

py_typed_process!(
  /// Volterra SDE with a kernel tuple and callable drift(t, x) and diffusion(t, x).
  PyVolterraSde, VolterraSde<Kernel>, "VolterraSde",
  sig: (kernel, drift, diffusion, n, x0=None, t=None),
  params: (
    kernel: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    drift: crate::python_params::Callable,
    diffusion: crate::python_params::Callable,
    n: usize,
    x0: Option<f64>,
    t: Option<f64>,
  ),
  shape: |p| Some(&[p.n][..]),
  callbacks: [drift, diffusion],
  build: |F, src| {
    VolterraSde::new(
      Kernel::<F>::parse(kernel)?,
      Fn2D::Py(drift.0),
      Fn2D::Py(diffusion.0),
      n,
      x0.map(|x| x as F),
      t.map(|x| x as F),
      src,
    )
  },
);
