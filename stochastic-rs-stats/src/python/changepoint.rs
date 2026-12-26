use pyo3::prelude::*;

use super::stats_error;

#[pyclass(name = "Cusum", module = "stochastic_rs", dict)]
pub struct PyCusum {
  inner: crate::econometrics::changepoint::ChangepointCusumResult,
}

#[pymethods]
impl PyCusum {
  /// CUSUM control chart with reference value `k` (half the smallest shift in
  /// SD units) and threshold `h`.
  #[new]
  fn new<'py>(py: Python<'py>, series: super::Series<'py>, k: f64, h: f64) -> pyo3::PyResult<Self> {
    let series = series.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::changepoint::cusum(series.view(), k, h).map_err(stats_error)?,
      })
    })
  }

  fn upper<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.upper.clone().into_pyarray(py)
  }

  fn lower<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.lower.clone().into_pyarray(py)
  }

  #[getter]
  fn alarms(&self) -> Vec<usize> {
    self.inner.alarms.clone()
  }
}

#[pyclass(name = "Pelt", module = "stochastic_rs", dict)]
pub struct PyPelt {
  inner: crate::econometrics::changepoint::PeltResult,
}

#[pymethods]
impl PyPelt {
  /// PELT changepoint detection with mean-shift cost and `penalty` per
  /// changepoint. `min_size` enforces a minimum segment length.
  #[new]
  #[pyo3(signature = (series, penalty, min_size=1))]
  fn new<'py>(
    py: Python<'py>,
    series: super::Series<'py>,
    penalty: f64,
    min_size: usize,
  ) -> pyo3::PyResult<Self> {
    let series = series.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::changepoint::pelt(series.view(), penalty, min_size)
          .map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn changepoints(&self) -> Vec<usize> {
    self.inner.changepoints.clone()
  }

  #[getter]
  fn cost(&self) -> f64 {
    self.inner.cost
  }
}

/// Spectral / periodogram bindings — Welch / Bartlett / Parzen periodograms via FFT.
#[pyclass(name = "PeriodogramFft", module = "stochastic_rs", dict)]
pub struct PyPeriodogramFFT {
  inner: crate::spectral::PeriodogramResult,
}

#[pymethods]
impl PyPeriodogramFFT {
  /// FFT periodogram with default config (mean-detrend, Hann window, one-sided density).
  #[new]
  #[pyo3(signature = (signal, sampling_rate=1.0))]
  fn new<'py>(
    py: Python<'py>,
    signal: super::Series<'py>,
    sampling_rate: f64,
  ) -> pyo3::PyResult<Self> {
    let signal = signal.as_array().to_owned();
    super::compute(py, || {
      let cfg = crate::spectral::PeriodogramConfig::default().with_sampling_rate(sampling_rate);
      Ok(Self {
        inner: crate::spectral::periodogram_fft(signal.view(), cfg).map_err(stats_error)?,
      })
    })
  }

  fn frequencies(&self) -> Vec<f64> {
    self.inner.frequencies.clone()
  }

  fn spectrum(&self) -> Vec<f64> {
    self.inner.spectrum.clone()
  }

  #[getter]
  fn resolution_hz(&self) -> f64 {
    self.inner.resolution_hz
  }

  #[getter]
  fn nfft(&self) -> usize {
    self.inner.nfft
  }
}
