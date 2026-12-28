use pyo3::prelude::*;

use super::stats_error;

/// Heston estimates from either the normalized or pseudo maximum likelihood method.
#[pyclass(name = "HestonMle", module = "stochastic_rs", dict)]
pub struct PyHestonMLE {
  inner: crate::heston_mle::HestonMleFit,
}

#[pymethods]
impl PyHestonMLE {
  #[staticmethod]
  fn _from_snapshot(v0: f64, kappa: f64, theta: f64, sigma: f64, rho: f64) -> Self {
    Self {
      inner: crate::heston_mle::HestonMleFit {
        v0,
        kappa,
        theta,
        sigma,
        rho,
      },
    }
  }

  /// NMLE (Wang et al., 2018) closed-form Heston estimator.
  #[staticmethod]
  fn nmle<'py>(
    py: Python<'py>,
    s: super::Series<'py>,
    v: super::Series<'py>,
    r: f64,
  ) -> PyResult<Self> {
    let s = s.as_array().to_owned();
    let v = v.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::heston_mle::fit_heston_nmle(s.view(), v.view(), r).map_err(stats_error)?,
      })
    })
  }

  /// PMLE (pseudo-maximum likelihood) Heston estimator.
  #[staticmethod]
  fn pmle<'py>(
    py: Python<'py>,
    s: super::Series<'py>,
    v: super::Series<'py>,
    r: f64,
  ) -> PyResult<Self> {
    let s = s.as_array().to_owned();
    let v = v.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::heston_mle::fit_heston_pmle(s.view(), v.view(), r).map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn v0(&self) -> f64 {
    self.inner.v0
  }

  #[getter]
  fn kappa(&self) -> f64 {
    self.inner.kappa
  }

  #[getter]
  fn theta(&self) -> f64 {
    self.inner.theta
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.sigma
  }

  #[getter]
  fn rho(&self) -> f64 {
    self.inner.rho
  }
}

/// NMLE-CEKF (Wang et al. 2018) Heston fit from a price path alone; its four parameters read the
/// filter back, not the path's.
#[pyclass(name = "HestonNmleCekf", module = "stochastic_rs", dict)]
pub struct PyHestonNMLECEKF {
  params: crate::heston_mle::HestonMleFit,
  iterations: usize,
  converged: bool,
  message: String,
}

#[pymethods]
impl PyHestonNMLECEKF {
  #[staticmethod]
  fn _from_snapshot(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    iterations: usize,
    converged: bool,
    message: String,
  ) -> Self {
    Self {
      params: crate::heston_mle::HestonMleFit {
        v0,
        kappa,
        theta,
        sigma,
        rho,
      },
      iterations,
      converged,
      message,
    }
  }

  #[new]
  #[pyo3(signature = (s, r=0.0, delta=None, max_iters=12))]
  fn new<'py>(
    py: Python<'py>,
    s: super::Series<'py>,
    r: f64,
    delta: Option<f64>,
    max_iters: usize,
  ) -> pyo3::PyResult<Self> {
    let s = s.as_array().to_owned();
    super::compute(py, || {
      let default_cfg = crate::heston_nmle_cekf::HestonNmleCekfConfig::default();
      let delta = delta.unwrap_or(default_cfg.delta);
      let cfg = default_cfg
        .with_r(r)
        .with_delta(delta)
        .with_max_iters(max_iters);
      let arr = s.view();
      let fit = crate::heston_nmle_cekf::fit_heston_nmle_cekf(arr, cfg).map_err(stats_error)?;
      Ok(Self {
        params: fit.params,
        iterations: fit.iterations,
        converged: fit.converged,
        message: fit.message,
      })
    })
  }

  #[getter]
  fn v0(&self) -> f64 {
    self.params.v0
  }

  #[getter]
  fn kappa(&self) -> f64 {
    self.params.kappa
  }

  #[getter]
  fn theta(&self) -> f64 {
    self.params.theta
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.params.sigma
  }

  #[getter]
  fn rho(&self) -> f64 {
    self.params.rho
  }

  #[getter]
  fn iterations(&self) -> usize {
    self.iterations
  }

  #[getter]
  fn converged(&self) -> bool {
    self.converged
  }

  /// `converged`, `stopped at the bound of rho`, `iteration cap reached` or `solver failed`.
  #[getter]
  fn message(&self) -> &str {
    &self.message
  }
}
