use pyo3::prelude::*;

use super::stats_error;

#[pyclass(name = "EngleGranger", module = "stochastic_rs", dict)]
pub struct PyEngleGranger {
  inner: crate::econometrics::cointegration::EngleGrangerTest,
}

#[pymethods]
impl PyEngleGranger {
  /// Engle-Granger 2-step cointegration test for `y_t = α + β x_t + ε_t`.
  #[new]
  fn new<'py>(
    py: Python<'py>,
    y: super::Series<'py>,
    x: super::Series<'py>,
  ) -> pyo3::PyResult<Self> {
    let y = y.as_array().to_owned();
    let x = x.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::cointegration::engle_granger_test(
          y.view(),
          x.view(),
          crate::econometrics::cointegration::EngleGrangerConfig::default(),
        )
        .map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn alpha(&self) -> f64 {
    self.inner.intercept
  }

  #[getter]
  fn beta(&self) -> f64 {
    self.inner.beta
  }

  #[getter]
  fn adf_statistic(&self) -> f64 {
    self.inner.statistic
  }

  #[getter]
  fn critical_values(&self) -> (f64, f64, f64) {
    let cv = self.inner.critical_values.as_ref().unwrap();
    (
      cv.at(0.01).unwrap(),
      cv.at(0.05).unwrap(),
      cv.at(0.10).unwrap(),
    )
  }

  #[getter]
  fn reject_no_cointegration(&self) -> bool {
    self.inner.rejects_null
  }

  fn residuals<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.residuals.clone().into_pyarray(py)
  }
}

#[pyclass(name = "Johansen", module = "stochastic_rs", dict)]
pub struct PyJohansen {
  inner: crate::econometrics::cointegration::JohansenTest,
}

#[pymethods]
impl PyJohansen {
  /// Johansen trace and maximum-eigenvalue tests on a `(t, k)` matrix with
  /// VAR order `lags`.
  #[new]
  #[pyo3(signature = (series, lags=1))]
  fn new<'py>(py: Python<'py>, series: super::Matrix<'py>, lags: usize) -> pyo3::PyResult<Self> {
    let series = series.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::cointegration::johansen_test(series.view(), lags)
          .map_err(stats_error)?,
      })
    })
  }

  fn eigenvalues<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.eigenvalues.clone().into_pyarray(py)
  }

  /// Eigenvectors as columns, normalised `V' S11 V = I`.
  fn eigenvectors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.eigenvectors.clone().into_pyarray(py)
  }

  fn trace_statistics<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.trace_statistics.clone().into_pyarray(py)
  }

  fn max_eig_statistics<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.max_eig_statistics.clone().into_pyarray(py)
  }

  fn trace_critical_5pct<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.trace_critical_5pct.clone().into_pyarray(py)
  }

  fn max_eig_critical_5pct<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.max_eig_critical_5pct.clone().into_pyarray(py)
  }

  #[getter]
  fn rank_trace(&self) -> usize {
    self.inner.rank_trace
  }

  #[getter]
  fn rank_max_eig(&self) -> usize {
    self.inner.rank_max_eig
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}

#[pyclass(name = "Vecm", module = "stochastic_rs", dict)]
pub struct PyVecm {
  inner: crate::econometrics::cointegration::VecmFit,
}

#[pymethods]
impl PyVecm {
  /// Maximum-likelihood VECM of a `(t, k)` matrix at cointegrating rank
  /// `rank` with VAR order `lags` (unrestricted constant).
  #[new]
  #[pyo3(signature = (series, lags=1, rank=1))]
  fn new<'py>(
    py: Python<'py>,
    series: super::Matrix<'py>,
    lags: usize,
    rank: usize,
  ) -> pyo3::PyResult<Self> {
    let series = series.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::cointegration::fit_vecm(series.view(), lags, rank)
          .map_err(stats_error)?,
      })
    })
  }

  /// Cointegrating vectors as columns (`k × rank`), `beta' S11 beta = I`.
  fn beta<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.beta.clone().into_pyarray(py)
  }

  /// Adjustment coefficients (`k × rank`).
  fn alpha<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.alpha.clone().into_pyarray(py)
  }

  /// `alpha @ beta.T` (`k × k`).
  fn pi<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.pi.clone().into_pyarray(py)
  }

  /// Short-run matrices `Gamma_1 … Gamma_{lags-1}`, each `k × k`.
  fn gamma<'py>(&self, py: Python<'py>) -> Vec<pyo3::Bound<'py, numpy::PyArray2<f64>>> {
    use numpy::IntoPyArray;
    self
      .inner
      .gamma
      .iter()
      .map(|g| g.clone().into_pyarray(py))
      .collect()
  }

  fn intercept<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.intercept.clone().into_pyarray(py)
  }

  /// Residuals (`nobs × k`).
  fn residuals<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.residuals.clone().into_pyarray(py)
  }

  /// ML residual covariance (`k × k`).
  fn sigma<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.sigma.clone().into_pyarray(py)
  }

  fn eigenvalues<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.eigenvalues.clone().into_pyarray(py)
  }

  #[getter]
  fn rank(&self) -> usize {
    self.inner.rank
  }

  #[getter]
  fn lags(&self) -> usize {
    self.inner.lags
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}

#[pyclass(name = "Granger", module = "stochastic_rs", dict)]
pub struct PyGranger {
  inner: crate::econometrics::granger::GrangerTest,
}

#[pymethods]
impl PyGranger {
  /// Granger causality of `x` → `y` with `lags` lags at significance `alpha`.
  #[new]
  #[pyo3(signature = (y, x, lags, alpha=0.05))]
  fn new<'py>(
    py: Python<'py>,
    y: super::Series<'py>,
    x: super::Series<'py>,
    lags: usize,
    alpha: f64,
  ) -> pyo3::PyResult<Self> {
    let y = y.as_array().to_owned();
    let x = x.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::granger::granger_causality_test(
          y.view(),
          x.view(),
          lags,
          alpha,
        )
        .map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn f_statistic(&self) -> f64 {
    self.inner.statistic
  }

  #[getter]
  fn p_value(&self) -> Option<f64> {
    self.inner.p_value
  }

  #[getter]
  fn lags(&self) -> usize {
    self.inner.lags
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }

  #[getter]
  fn reject_no_causality(&self) -> bool {
    self.inner.rejects_null
  }
}
