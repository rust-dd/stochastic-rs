//! Fourier estimates for observed log-price series.

use numpy::IntoPyArray;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::query::detached;
use crate::fourier_malliavin::FmVol;

/// Fourier–Malliavin variance and covariance from log prices on an observation grid.
#[pyclass(dict, module = "stochastic_rs", name = "FmVol", frozen)]
pub struct PyFmVol {
  inner: FmVol<f64>,
}

#[pymethods]
impl PyFmVol {
  /// Times must be strictly increasing and span the observation period.
  #[new]
  #[pyo3(signature = (log_prices, times, period, *, n_freq=None, max_freq=None))]
  fn new(
    py: Python<'_>,
    log_prices: Vec<f64>,
    times: Vec<f64>,
    period: f64,
    n_freq: Option<usize>,
    max_freq: Option<usize>,
  ) -> PyResult<Self> {
    let inner = match (n_freq, max_freq) {
      (None, None) => detached(py, || FmVol::try_new(&log_prices, &times, period))?,
      (Some(n), Some(max)) => detached(py, || {
        FmVol::try_with_freq(&log_prices, &times, period, n, max)
      })?,
      _ => {
        return Err(PyValueError::new_err(
          "set both n_freq and max_freq or neither",
        ));
      }
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Self { inner })
  }

  /// Integrated variance over the full observation period.
  fn integrated_variance(&self, py: Python<'_>) -> PyResult<f64> {
    detached(py, || self.inner.integrated_variance())
  }

  /// Fejér-weighted integrated covariance, including when both series are the same.
  fn integrated_covariance(&self, py: Python<'_>, other: &Self) -> PyResult<f64> {
    detached(py, || self.inner.try_integrated_covariance(&other.inner))?
      .map_err(|e| PyValueError::new_err(e.to_string()))
  }

  /// Integrated covariation of log price and variance.
  #[pyo3(signature = (m_freq=None))]
  fn integrated_leverage(&self, py: Python<'_>, m_freq: Option<usize>) -> PyResult<f64> {
    detached(py, || self.inner.try_integrated_leverage(m_freq))?
      .map_err(|e| PyValueError::new_err(e.to_string()))
  }

  /// Reconstruct spot variance at each requested time.
  #[pyo3(signature = (tau, m_freq=None))]
  fn spot_variance<'py>(
    &self,
    py: Python<'py>,
    tau: Vec<f64>,
    m_freq: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = detached(py, || self.inner.try_spot_variance(&tau, m_freq))?
      .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(values.into_pyarray(py))
  }

  /// Reconstruct spot covariance at each requested time.
  #[pyo3(signature = (other, tau, m_freq=None))]
  fn spot_covariance<'py>(
    &self,
    py: Python<'py>,
    other: &Self,
    tau: Vec<f64>,
    m_freq: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = detached(py, || {
      self.inner.try_spot_covariance(&other.inner, &tau, m_freq)
    })?
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(values.into_pyarray(py))
  }
}
