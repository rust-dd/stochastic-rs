use pyo3::prelude::*;

use super::stats_error;

/// Rough volatility estimates from log realized variance.
#[pyclass(name = "FukasawaHurst", module = "stochastic_rs", dict)]
pub struct PyFukasawaHurst {
  inner: crate::hurst::whittle::FukasawaFit,
}

#[pymethods]
impl PyFukasawaHurst {
  /// Fit to log realized variance with `m` intraday samples per day of length `delta`.
  #[staticmethod]
  fn from_log_rv<'py>(
    py: Python<'py>,
    log_rv: super::Series<'py>,
    m: usize,
    delta: f64,
  ) -> PyResult<Self> {
    let log_rv = log_rv.as_array().to_owned();
    super::compute(py, || {
      crate::hurst::Whittle::new(m, delta)
        .fit(log_rv.view())
        .map(|inner| Self { inner })
        .map_err(stats_error)
    })
  }

  #[getter]
  fn hurst(&self) -> f64 {
    self.inner.hurst
  }

  #[getter]
  fn eta(&self) -> f64 {
    self.inner.eta
  }

  #[getter]
  fn neg_log_lik(&self) -> f64 {
    self.inner.neg_log_lik
  }

  #[getter]
  fn n_obs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn converged(&self) -> bool {
    self.inner.converged
  }

  /// `converged`, or why not: `not stationary`, `stopped at the bound of hurst` (or `nu`)…
  #[getter]
  fn message(&self) -> &str {
    &self.inner.message
  }
}

/// Fractional Ornstein–Uhlenbeck estimates from filtered variations or central differences.
#[pyclass(name = "FouEstimate", module = "stochastic_rs", dict)]
pub struct PyFouEstimate {
  inner: crate::fou::FouFit,
}

#[pymethods]
impl PyFouEstimate {
  /// `fit_fou_filtered_variations` with the Daubechies filter.
  #[staticmethod]
  #[pyo3(signature = (path, delta=None, hurst_override=None))]
  fn v1<'py>(
    py: Python<'py>,
    path: super::Series<'py>,
    delta: Option<f64>,
    hurst_override: Option<f64>,
  ) -> PyResult<Self> {
    let path = path.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::fou::fit_fou_filtered_variations(
          path.view(),
          crate::fou::FilterType::Daubechies,
          delta,
          hurst_override,
        )
        .map_err(stats_error)?,
      })
    })
  }

  /// `fit_fou_central_differences`.
  #[staticmethod]
  #[pyo3(signature = (path, delta=None, hurst_override=None))]
  fn v2<'py>(
    py: Python<'py>,
    path: super::Series<'py>,
    delta: Option<f64>,
    hurst_override: Option<f64>,
  ) -> PyResult<Self> {
    let path = path.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::fou::fit_fou_central_differences(path.view(), delta, hurst_override)
          .map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn hurst(&self) -> f64 {
    self.inner.hurst
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.sigma
  }

  #[getter]
  fn mu(&self) -> f64 {
    self.inner.mu
  }

  #[getter]
  fn theta(&self) -> f64 {
    self.inner.theta
  }
}

/// Estimated Hurst exponent and diagnostics for the fitted scaling law.
#[pyclass(name = "HurstResult", module = "stochastic_rs", dict)]
pub struct PyHurstResult {
  inner: crate::hurst::HurstFit<f64>,
}

#[pymethods]
impl PyHurstResult {
  #[getter]
  fn hurst(&self) -> f64 {
    self.inner.hurst
  }

  #[getter]
  fn std_err(&self) -> Option<f64> {
    self.inner.std_err
  }

  #[getter]
  fn n_obs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn slope(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::hurst::HurstDiagnostic::LogLogRegression { slope, .. } => Some(*slope),
      _ => None,
    }
  }

  #[getter]
  fn intercept(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::hurst::HurstDiagnostic::LogLogRegression { intercept, .. } => Some(*intercept),
      _ => None,
    }
  }

  #[getter]
  fn r_squared(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::hurst::HurstDiagnostic::LogLogRegression { r_squared, .. } => Some(*r_squared),
      _ => None,
    }
  }

  #[getter]
  fn fractal_dim(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::hurst::HurstDiagnostic::FractalDim { d } => Some(*d),
      _ => None,
    }
  }
}

/// Estimate the Hurst exponent using rescaled ranges across block sizes.
#[pyclass(name = "RescaledRange", module = "stochastic_rs", dict)]
pub struct PyRescaledRange {
  inner: crate::hurst::RescaledRange,
}

#[pymethods]
impl PyRescaledRange {
  #[new]
  #[pyo3(signature = (anis_lloyd=true, take_differences=true, min_window=16, max_window=None, n_windows=30))]
  fn new(
    anis_lloyd: bool,
    take_differences: bool,
    min_window: usize,
    max_window: Option<usize>,
    n_windows: usize,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::hurst::RescaledRange::default()
        .with_anis_lloyd(anis_lloyd)
        .with_take_differences(take_differences)
        .with_min_window(min_window)
        .with_max_window(max_window)
        .with_n_windows(n_windows),
    })
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Detrended fluctuation analysis with polynomial trends and overlapping windows.
#[pyclass(name = "Dfa", module = "stochastic_rs", dict)]
pub struct PyDfa {
  inner: crate::hurst::Dfa,
}

#[pymethods]
impl PyDfa {
  #[new]
  #[pyo3(signature = (order=1, min_window=8, max_window=None, n_windows=24, overlap_pct=0.0, assume_integrated=false))]
  fn new(
    order: usize,
    min_window: usize,
    max_window: Option<usize>,
    n_windows: usize,
    overlap_pct: f64,
    assume_integrated: bool,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::hurst::Dfa::new(order)
        .with_min_window(min_window)
        .with_max_window(max_window)
        .with_n_windows(n_windows)
        .with_overlap_pct(overlap_pct)
        .with_assume_integrated(assume_integrated),
    })
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Geweke–Porter-Hudak log-periodogram estimator of long memory.
#[pyclass(name = "Gph", module = "stochastic_rs", dict)]
pub struct PyGph {
  inner: crate::hurst::Gph,
}

#[pymethods]
impl PyGph {
  #[new]
  #[pyo3(signature = (bandwidth_alpha=0.6, take_differences=true))]
  fn new(bandwidth_alpha: f64, take_differences: bool) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::hurst::Gph::default()
        .with_bandwidth_alpha(bandwidth_alpha)
        .with_take_differences(take_differences),
    })
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Estimate the Hurst exponent from the scale dependence of wavelet coefficients.
#[pyclass(name = "Wavelet", module = "stochastic_rs", dict)]
pub struct PyWavelet {
  inner: crate::hurst::Wavelet,
}

#[pymethods]
impl PyWavelet {
  #[new]
  #[pyo3(signature = (take_differences=true, j_min=2, j_max=None))]
  fn new(take_differences: bool, j_min: usize, j_max: Option<usize>) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::hurst::Wavelet::default()
        .with_wavelet(crate::hurst::WaveletKind::Daubechies4)
        .with_take_differences(take_differences)
        .with_j_min(j_min)
        .with_j_max(j_max),
    })
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Fractal dimension and diagnostics for the fitted scaling law.
#[pyclass(name = "FdResult", module = "stochastic_rs", dict)]
pub struct PyFdResult {
  inner: crate::fractal_dim::FdFit<f64>,
}

#[pymethods]
impl PyFdResult {
  #[getter]
  fn d(&self) -> f64 {
    self.inner.d
  }

  #[getter]
  fn n_obs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn slope(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::fractal_dim::FdDiagnostic::LogLogRegression { slope, .. } => Some(*slope),
      _ => None,
    }
  }

  #[getter]
  fn intercept(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::fractal_dim::FdDiagnostic::LogLogRegression { intercept, .. } => Some(*intercept),
      _ => None,
    }
  }

  #[getter]
  fn r_squared(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::fractal_dim::FdDiagnostic::LogLogRegression { r_squared, .. } => Some(*r_squared),
      _ => None,
    }
  }

  #[getter]
  fn v_short(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::fractal_dim::FdDiagnostic::VariogramRatio { v_short, .. } => Some(*v_short),
      _ => None,
    }
  }

  #[getter]
  fn v_long(&self) -> Option<f64> {
    match &self.inner.diagnostic {
      crate::fractal_dim::FdDiagnostic::VariogramRatio { v_long, .. } => Some(*v_long),
      _ => None,
    }
  }
}

/// Estimate fractal dimension from path lengths at several sampling intervals.
#[pyclass(name = "Higuchi", module = "stochastic_rs", dict)]
pub struct PyHiguchi {
  inner: crate::fractal_dim::Higuchi,
}

#[pymethods]
impl PyHiguchi {
  #[new]
  #[pyo3(signature = (kmax=32))]
  fn new(kmax: usize) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::fractal_dim::Higuchi::new(kmax),
    })
  }

  /// Return the fractal dimension `D` via the
  /// [`FractalDimEstimator`](crate::fractal_dim::FractalDimEstimator) trait.
  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyFdResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::fractal_dim::FractalDimEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyFdResult { inner })
        .map_err(stats_error)
    })
  }

  /// Return the Hurst exponent `H = 2 - D`, unclamped, via the
  /// [`HurstEstimator`](crate::hurst::HurstEstimator) trait impl.
  fn estimate_hurst<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      HurstEstimator::<f64>::estimate(&self.inner, x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Estimate fractal dimension from variogram scaling at short lags.
#[pyclass(name = "Variogram", module = "stochastic_rs", dict)]
pub struct PyVariogram {
  inner: crate::fractal_dim::Variogram,
}

#[pymethods]
impl PyVariogram {
  #[new]
  #[pyo3(signature = (p=2.0))]
  fn new(p: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::fractal_dim::Variogram::new(p),
    })
  }

  /// Return the fractal dimension `D` via the
  /// [`FractalDimEstimator`](crate::fractal_dim::FractalDimEstimator) trait.
  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyFdResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::fractal_dim::FractalDimEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyFdResult { inner })
        .map_err(stats_error)
    })
  }

  /// Return the Hurst exponent `H = 2 - D`, unclamped, via the
  /// [`HurstEstimator`](crate::hurst::HurstEstimator) trait impl.
  fn estimate_hurst<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      HurstEstimator::<f64>::estimate(&self.inner, x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}

/// Whittle estimation of the Hurst exponent from the frequency-domain likelihood.
#[pyclass(name = "Whittle", module = "stochastic_rs", dict)]
pub struct PyWhittle {
  inner: crate::hurst::Whittle,
}

#[pymethods]
impl PyWhittle {
  #[new]
  #[pyo3(signature = (m=1, delta=1.0/250.0, psi=1e-5, k_trunc=500, j_max=20))]
  fn new(m: usize, delta: f64, psi: f64, k_trunc: usize, j_max: usize) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      let inner = crate::hurst::Whittle::new(m, delta)
        .with_psi(psi)
        .with_k_trunc(k_trunc)
        .with_j_max(j_max);
      Self { inner }
    })
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyFukasawaHurst> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      self
        .inner
        .fit(x.view())
        .map(|inner| PyFukasawaHurst { inner })
        .map_err(stats_error)
    })
  }
}

/// Estimate roughness from filtered or power variations of a sampled path.
#[pyclass(name = "Variations", module = "stochastic_rs", dict)]
pub struct PyVariations {
  inner: crate::hurst::Variations,
}

#[pymethods]
impl PyVariations {
  /// `kind` is `"daubechies"`, `"central_diff"` or `"power_variation"`, which takes `k` and `p`
  /// (defaults `k=2`, `p=2.0`).
  #[new]
  #[pyo3(signature = (kind="central_diff", k=2, p=2.0))]
  fn new(kind: &str, k: usize, p: f64) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let kind = match kind {
        "daubechies" => crate::hurst::VariationKind::Daubechies,
        "central_diff" => crate::hurst::VariationKind::CentralDiff,
        "power_variation" => crate::hurst::VariationKind::PowerVariation { k, p },
        other => {
          return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown variation kind `{other}` (expected daubechies/central_diff/power_variation)"
          )));
        }
      };
      Ok(Self {
        inner: crate::hurst::Variations::new(kind),
      })
    })?
  }

  fn estimate<'py>(&self, py: Python<'py>, x: super::Series<'py>) -> PyResult<PyHurstResult> {
    let x = x.as_array().to_owned();
    super::compute(py, || {
      use crate::hurst::HurstEstimator;
      self
        .inner
        .estimate(x.view())
        .map(|inner| PyHurstResult { inner })
        .map_err(stats_error)
    })
  }
}
