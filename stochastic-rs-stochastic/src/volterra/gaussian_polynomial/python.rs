use super::*;

use crate::python_kernel::Kernel;

py_typed_process!(
  /// Volatility polynomial with coefficients in ascending order and a Volterra kernel tuple.
  PyGaussianPolynomialVolatility, GaussianPolynomialVolatility<Kernel>, "GaussianPolynomialVolatility",
  sig: (kernel, coefficients, n, t=None),
  params: (
    kernel: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    coefficients: Vec<f64>,
    n: usize,
    t: Option<f64>,
  ),
  shape: |p| Some(&[p.n][..]),
  build: |F, src| {
    GaussianPolynomialVolatility::new(
      Kernel::<F>::parse(kernel)?,
      ndarray::Array1::from_iter(coefficients.into_iter().map(|x| x as F)),
      n,
      t.map(|x| x as F),
      src,
    )
  },
);
