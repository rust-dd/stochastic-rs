use pyo3::prelude::*;

use super::stats_error;

/// Univariate Gaussian kernel density estimator with fixed or Silverman bandwidth.
#[pyclass(name = "GaussianKde", module = "stochastic_rs", dict)]
pub struct PyGaussianKDE {
  inner: crate::kde::GaussianKde,
}

#[pymethods]
impl PyGaussianKDE {
  /// Construct a Gaussian KDE with explicit bandwidth.
  #[new]
  fn new<'py>(py: Python<'py>, data: super::Series<'py>, bandwidth: f64) -> pyo3::PyResult<Self> {
    let data = data.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::kde::GaussianKde::new(data.view(), bandwidth).map_err(stats_error)?,
      })
    })
  }

  /// Construct a Gaussian KDE with Silverman's rule-of-thumb bandwidth.
  #[staticmethod]
  fn silverman<'py>(py: Python<'py>, data: super::Series<'py>) -> PyResult<Self> {
    let data = data.as_array().to_owned();
    super::compute(py, || {
      crate::kde::GaussianKde::with_silverman_bandwidth(data.view())
        .map(|inner| Self { inner })
        .map_err(stats_error)
    })
  }

  fn evaluate(&self, x: f64) -> f64 {
    self.inner.evaluate(x)
  }

  fn evaluate_array<'py>(
    &self,
    py: Python<'py>,
    x: super::Series<'py>,
  ) -> PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    let x = x.as_array().to_owned();
    use numpy::IntoPyArray;
    let values = super::compute(py, || Ok(self.inner.evaluate_array(x.view())))?;
    Ok(values.into_pyarray(py))
  }
}
