use pyo3::prelude::*;

use super::stats_error;

/// Hill (1975) tail-index estimate from the `k` largest positive entries.
#[pyclass(name = "HillEstimator", module = "stochastic_rs", dict)]
pub struct PyHillEstimator {
  inner: crate::evt::HillFit,
}

#[pymethods]
impl PyHillEstimator {
  #[staticmethod]
  fn _from_snapshot(
    xi: f64,
    alpha: f64,
    std_error: f64,
    k: usize,
    threshold: f64,
    nobs: usize,
  ) -> Self {
    Self {
      inner: crate::evt::HillFit {
        xi,
        alpha,
        std_error,
        k,
        threshold,
        nobs,
      },
    }
  }

  #[new]
  fn new<'py>(py: Python<'py>, data: super::Series<'py>, k: usize) -> pyo3::PyResult<Self> {
    let data = data.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::evt::fit_hill(data.view(), k).map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn xi(&self) -> f64 {
    self.inner.xi
  }

  #[getter]
  fn alpha(&self) -> f64 {
    self.inner.alpha
  }

  #[getter]
  fn std_error(&self) -> f64 {
    self.inner.std_error
  }

  #[getter]
  fn k(&self) -> usize {
    self.inner.k
  }

  #[getter]
  fn threshold(&self) -> f64 {
    self.inner.threshold
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}

/// GPD maximum-likelihood fit to non-negative threshold excesses.
#[pyclass(name = "GpdFit", module = "stochastic_rs", dict)]
pub struct PyGpdFit {
  inner: crate::evt::GpdFit,
}

#[pymethods]
impl PyGpdFit {
  #[staticmethod]
  fn _from_snapshot(
    sigma: f64,
    xi: f64,
    std_errors: super::Series<'_>,
    covariance: super::Matrix<'_>,
    log_likelihood: f64,
    aic: f64,
    bic: f64,
    nobs: usize,
    iterations: usize,
    converged: bool,
    message: String,
  ) -> PyResult<Self> {
    super::distfit::check_uncertainty(2, &std_errors, &covariance)?;
    Ok(Self {
      inner: crate::evt::GpdFit {
        sigma,
        xi,
        std_errors: std_errors.as_array().to_owned(),
        covariance: covariance.as_array().to_owned(),
        log_likelihood,
        aic,
        bic,
        nobs,
        iterations,
        converged,
        message,
      },
    })
  }

  #[new]
  fn new<'py>(py: Python<'py>, exceedances: super::Series<'py>) -> pyo3::PyResult<Self> {
    let exceedances = exceedances.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::evt::fit_gpd(exceedances.view()).map_err(stats_error)?,
      })
    })
  }

  /// Standard errors of `[sigma, xi]`.
  fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.std_errors.clone().into_pyarray(py)
  }

  fn covariance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.covariance.clone().into_pyarray(py)
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.sigma
  }

  #[getter]
  fn xi(&self) -> f64 {
    self.inner.xi
  }

  #[getter]
  fn log_likelihood(&self) -> f64 {
    self.inner.log_likelihood
  }

  #[getter]
  fn aic(&self) -> f64 {
    self.inner.aic
  }

  #[getter]
  fn bic(&self) -> f64 {
    self.inner.bic
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn iterations(&self) -> usize {
    self.inner.iterations
  }

  #[getter]
  fn converged(&self) -> bool {
    self.inner.converged
  }

  #[getter]
  fn message(&self) -> &str {
    &self.inner.message
  }
}

/// Peaks-over-threshold tail model of `data` (losses) above `threshold`.
#[pyclass(name = "PotFit", module = "stochastic_rs", dict)]
pub struct PyPotFit {
  inner: crate::evt::PotFit,
}

#[pymethods]
impl PyPotFit {
  fn _gpd(&self) -> PyGpdFit {
    PyGpdFit {
      inner: self.inner.gpd.clone(),
    }
  }

  #[staticmethod]
  fn _from_snapshot(threshold: f64, _gpd: &PyGpdFit, nobs: usize) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::evt::PotFit::from_gpd(threshold, _gpd.inner.clone(), nobs),
    })
  }

  #[new]
  fn new<'py>(py: Python<'py>, data: super::Series<'py>, threshold: f64) -> pyo3::PyResult<Self> {
    let data = data.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::evt::fit_pot(data.view(), threshold).map_err(stats_error)?,
      })
    })
  }

  /// Tail quantile (Value-at-Risk) at level `p`; NaN unless `0 < p < 1`.
  fn quantile(&self, p: f64) -> f64 {
    self.inner.quantile(p)
  }

  /// Expected shortfall at level `p`; NaN unless `0 < p < 1`.
  fn expected_shortfall(&self, p: f64) -> f64 {
    self.inner.expected_shortfall(p)
  }

  /// Standard errors of the GPD `[sigma, xi]`.
  fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.gpd.std_errors.clone().into_pyarray(py)
  }

  #[getter]
  fn threshold(&self) -> f64 {
    self.inner.threshold
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.gpd.sigma
  }

  #[getter]
  fn xi(&self) -> f64 {
    self.inner.gpd.xi
  }

  #[getter]
  fn log_likelihood(&self) -> f64 {
    self.inner.gpd.log_likelihood
  }

  #[getter]
  fn n_exceedances(&self) -> usize {
    self.inner.n_exceedances
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn exceedance_rate(&self) -> f64 {
    self.inner.exceedance_rate
  }

  #[getter]
  fn converged(&self) -> bool {
    self.inner.gpd.converged
  }

  #[getter]
  fn message(&self) -> &str {
    &self.inner.gpd.message
  }
}

/// GEV maximum-likelihood fit to block maxima.
#[pyclass(name = "GevFit", module = "stochastic_rs", dict)]
pub struct PyGevFit {
  inner: crate::evt::GevFit,
}

#[pymethods]
impl PyGevFit {
  #[staticmethod]
  fn _from_snapshot(
    mu: f64,
    sigma: f64,
    xi: f64,
    std_errors: super::Series<'_>,
    covariance: super::Matrix<'_>,
    log_likelihood: f64,
    aic: f64,
    bic: f64,
    nobs: usize,
    iterations: usize,
    converged: bool,
    message: String,
  ) -> PyResult<Self> {
    super::distfit::check_uncertainty(3, &std_errors, &covariance)?;
    Ok(Self {
      inner: crate::evt::GevFit {
        mu,
        sigma,
        xi,
        std_errors: std_errors.as_array().to_owned(),
        covariance: covariance.as_array().to_owned(),
        log_likelihood,
        aic,
        bic,
        nobs,
        iterations,
        converged,
        message,
      },
    })
  }

  #[new]
  fn new<'py>(py: Python<'py>, maxima: super::Series<'py>) -> pyo3::PyResult<Self> {
    let maxima = maxima.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::evt::fit_gev(maxima.view()).map_err(stats_error)?,
      })
    })
  }

  /// Return level exceeded once every `period` blocks on average; NaN unless `period > 1`.
  fn return_level(&self, period: f64) -> f64 {
    self.inner.return_level(period)
  }

  /// Standard errors of `[mu, sigma, xi]`.
  fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.std_errors.clone().into_pyarray(py)
  }

  fn covariance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.covariance.clone().into_pyarray(py)
  }

  #[getter]
  fn mu(&self) -> f64 {
    self.inner.mu
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.sigma
  }

  #[getter]
  fn xi(&self) -> f64 {
    self.inner.xi
  }

  #[getter]
  fn log_likelihood(&self) -> f64 {
    self.inner.log_likelihood
  }

  #[getter]
  fn aic(&self) -> f64 {
    self.inner.aic
  }

  #[getter]
  fn bic(&self) -> f64 {
    self.inner.bic
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn iterations(&self) -> usize {
    self.inner.iterations
  }

  #[getter]
  fn converged(&self) -> bool {
    self.inner.converged
  }

  #[getter]
  fn message(&self) -> &str {
    &self.inner.message
  }
}

/// Maxima of consecutive blocks of `block_size` observations (a trailing
/// partial block is dropped).
#[pyfunction]
pub fn block_maxima<'py>(
  py: Python<'py>,
  data: super::Series<'py>,
  block_size: usize,
) -> PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
  let data = data.as_array().to_owned();
  use numpy::IntoPyArray;
  let values = super::compute(py, || Ok(crate::evt::block_maxima(data.view(), block_size)))?;
  Ok(values.into_pyarray(py))
}

/// Mean excess over each threshold (the mean-residual-life plot); NaN where nothing exceeds the
/// threshold, and at every threshold when `data` holds a NaN.
#[pyfunction]
pub fn mean_excess<'py>(
  py: Python<'py>,
  data: super::Series<'py>,
  thresholds: super::Series<'py>,
) -> PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
  let data = data.as_array().to_owned();
  let thresholds = thresholds.as_array().to_owned();
  use numpy::IntoPyArray;
  let values = super::compute(py, || {
    Ok(crate::evt::mean_excess(data.view(), thresholds.view()))
  })?;
  Ok(values.into_pyarray(py))
}
