use super::*;

use crate::python_kernel::Kernel;

py_typed_process!(
  /// Square-root variance with a fractional, exponential, gamma or exponential-sum kernel tuple.
  PyVolterraSquareRoot, VolterraSquareRoot<Kernel>, "VolterraSquareRoot",
  sig: (kernel, kappa, theta, nu, n, v0, t=None),
  params: (
    kernel: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    kappa: f64,
    theta: f64,
    nu: f64,
    n: usize,
    v0: f64,
    t: Option<f64>,
  ),
  shape: |p| Some(&[p.n][..]),
  build: |F, src| {
    VolterraSquareRoot::new(
      Kernel::<F>::parse(kernel)?,
      kappa as F,
      theta as F,
      nu as F,
      n,
      v0 as F,
      t.map(|x| x as F),
      src,
    )
  },
);
