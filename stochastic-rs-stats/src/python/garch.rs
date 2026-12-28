use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::stats_error;
use crate::garch::GarchKind;
use crate::garch::GarchSpec;
use crate::garch::MeanSpec;

fn specification(kind: &str, p: usize, q: usize, mean: &str) -> PyResult<GarchSpec> {
  let spec = match kind.to_ascii_lowercase().as_str() {
    "garch" => GarchSpec::garch(p, q),
    "gjr" | "gjr-garch" | "gjrgarch" => GarchSpec::gjr(p, q),
    "egarch" => GarchSpec::egarch(p, q),
    other => {
      return Err(PyValueError::new_err(format!(
        "kind must be one of garch/gjr/egarch, got '{other}'"
      )));
    }
  };
  let mean = match mean.to_ascii_lowercase().as_str() {
    "constant" => MeanSpec::Constant,
    "zero" => MeanSpec::Zero,
    other => {
      return Err(PyValueError::new_err(format!(
        "mean must be one of constant/zero, got '{other}'"
      )));
    }
  };
  Ok(spec.with_mean(mean))
}

/// Gaussian quasi-maximum likelihood fit of GARCH, GJR-GARCH or EGARCH returns.
#[pyclass(name = "GarchFit", module = "stochastic_rs", dict)]
pub struct PyGarchFit {
  inner: crate::garch::GarchFit,
}

#[pymethods]
impl PyGarchFit {
  #[staticmethod]
  fn _from_snapshot(
    kind: &str,
    p: usize,
    q: usize,
    mean: &str,
    mu: f64,
    omega: f64,
    alpha: super::Series<'_>,
    gamma: super::Series<'_>,
    beta: super::Series<'_>,
    params: super::Series<'_>,
    std_errors: super::Series<'_>,
    robust_std_errors: super::Series<'_>,
    covariance: super::Matrix<'_>,
    robust_covariance: super::Matrix<'_>,
    conditional_variance: super::Series<'_>,
    residuals: super::Series<'_>,
    standardized_residuals: super::Series<'_>,
    log_likelihood: f64,
    aic: f64,
    bic: f64,
    persistence: f64,
    backcast: f64,
    iterations: usize,
    converged: bool,
    message: String,
    nobs: usize,
  ) -> PyResult<Self> {
    let spec = specification(kind, p, q, mean)?;
    let width = params.as_array().len();
    if p == 0
      || alpha.as_array().len() != p
      || beta.as_array().len() != q
      || gamma.as_array().len() != if spec.has_gamma() { p } else { 0 }
      || width != spec.n_params()
    {
      return Err(PyValueError::new_err(
        "GARCH snapshot parameters do not match the specification",
      ));
    }
    for series in [&conditional_variance, &residuals, &standardized_residuals] {
      if series.as_array().len() != nobs {
        return Err(PyValueError::new_err(
          "GARCH snapshot series must have nobs entries",
        ));
      }
    }
    super::distfit::check_uncertainty(width, &std_errors, &covariance)?;
    super::distfit::check_uncertainty(width, &robust_std_errors, &robust_covariance)?;
    Ok(Self {
      inner: crate::garch::GarchFit {
        spec,
        mu,
        omega,
        alpha: alpha.as_array().to_owned(),
        gamma: gamma.as_array().to_owned(),
        beta: beta.as_array().to_owned(),
        params: params.as_array().to_owned(),
        std_errors: std_errors.as_array().to_owned(),
        robust_std_errors: robust_std_errors.as_array().to_owned(),
        covariance: covariance.as_array().to_owned(),
        robust_covariance: robust_covariance.as_array().to_owned(),
        conditional_variance: conditional_variance.as_array().to_owned(),
        residuals: residuals.as_array().to_owned(),
        standardized_residuals: standardized_residuals.as_array().to_owned(),
        log_likelihood,
        aic,
        bic,
        persistence,
        backcast,
        iterations,
        converged,
        message,
        nobs,
      },
    })
  }

  /// Gaussian QMLE; `kind` is "garch", "gjr" or "egarch" (fitted on `alpha >= |gamma|` and
  /// non-increasing `beta >= 0` summing under one); `mean` is "constant" or "zero".
  #[new]
  #[pyo3(signature = (returns, kind="garch", p=1, q=1, mean="constant"))]
  fn new<'py>(
    py: Python<'py>,
    returns: super::Series<'py>,
    kind: &str,
    p: usize,
    q: usize,
    mean: &str,
  ) -> PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      let spec = specification(kind, p, q, mean)?;
      Ok(Self {
        inner: crate::garch::fit_garch(returns.view(), spec).map_err(stats_error)?,
      })
    })
  }

  /// Parameter names in the order of `params()`.
  fn param_names(&self) -> Vec<String> {
    self.inner.spec.param_names()
  }

  /// All parameters, `[mu, omega, alpha…, gamma…, beta…]`.
  fn params<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.params.clone().into_pyarray(py)
  }

  fn alpha<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.alpha.clone().into_pyarray(py)
  }

  /// Asymmetry coefficients; empty for plain GARCH.
  fn gamma<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.gamma.clone().into_pyarray(py)
  }

  fn beta<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.beta.clone().into_pyarray(py)
  }

  /// Inverse-Hessian standard errors, aligned with `params()`.
  fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.std_errors.clone().into_pyarray(py)
  }

  /// Bollerslev-Wooldridge robust standard errors, aligned with `params()`.
  fn robust_std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.robust_std_errors.clone().into_pyarray(py)
  }

  fn covariance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.covariance.clone().into_pyarray(py)
  }

  fn robust_covariance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.robust_covariance.clone().into_pyarray(py)
  }

  fn conditional_variance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.conditional_variance.clone().into_pyarray(py)
  }

  fn residuals<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.residuals.clone().into_pyarray(py)
  }

  fn standardized_residuals<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.standardized_residuals.clone().into_pyarray(py)
  }

  #[getter]
  fn kind(&self) -> &'static str {
    match self.inner.spec.kind {
      GarchKind::Garch => "garch",
      GarchKind::GjrGarch => "gjr",
      GarchKind::Egarch => "egarch",
    }
  }

  #[getter]
  fn mean(&self) -> &'static str {
    match self.inner.spec.mean {
      MeanSpec::Constant => "constant",
      MeanSpec::Zero => "zero",
    }
  }

  #[getter]
  fn p(&self) -> usize {
    self.inner.spec.p
  }

  #[getter]
  fn q(&self) -> usize {
    self.inner.spec.q
  }

  #[getter]
  fn mu(&self) -> f64 {
    self.inner.mu
  }

  #[getter]
  fn omega(&self) -> f64 {
    self.inner.omega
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
  fn persistence(&self) -> f64 {
    self.inner.persistence
  }

  #[getter]
  fn backcast(&self) -> f64 {
    self.inner.backcast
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

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}
