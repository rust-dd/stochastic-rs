use super::query::detached;
use super::results::PyCgmysvCalibrationResult;
use super::results::PyDoubleHestonCalibrationResult;
use super::results::PyHkdeCalibrationResult;
use super::results::PyLevyCalibrationResult;
use super::results::PyRBergomiCalibrationResult;
use super::results::PySvjCalibrationResult;
use crate::traits::Calibrator;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::calibration_basic::PyMarketSlice;
use super::calibration_basic::quotes;
use super::calibration_basic::quotes_as;
use super::parse_option_type;

/// Fit stochastic volatility and jumps to option price quotes.
#[pyclass(dict, module = "stochastic_rs", name = "SvjCalibrator")]
pub struct PySvjCalibrator {
  inner: crate::calibration::svj::SvjCalibrator,
}

#[pymethods]
impl PySvjCalibrator {
  /// Bates / SVJ joint multi-maturity calibration (Heston + Merton jumps).
  #[new]
  #[pyo3(signature = (slices, s, r, option_type="call", q=None))]
  fn new(
    slices: Vec<PyMarketSlice>,
    s: f64,
    r: f64,
    option_type: &str,
    q: Option<f64>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let quotes = quotes_as(slices, parse_option_type(option_type)?);
      Ok(Self {
        inner: crate::calibration::svj::SvjCalibrator::new(s, r, q.unwrap_or(0.0), quotes),
      })
    })?
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PySvjCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("SVJ calibration failed: {e}")))?;
    let p = &fit.params;
    Ok(PySvjCalibrationResult::from_fit(
      &fit, p.v0, p.kappa, p.theta, p.sigma, p.rho, p.lambda, p.mu_j, p.sigma_j,
    ))
  }
}

/// Fit a two-factor Heston model to option price quotes.
#[pyclass(dict, module = "stochastic_rs", name = "DoubleHestonCalibrator")]
pub struct PyDoubleHestonCalibrator {
  inner: crate::calibration::double_heston::DoubleHestonCalibrator,
}

#[pymethods]
impl PyDoubleHestonCalibrator {
  #[new]
  #[pyo3(signature = (slices, s, r, option_type="call", q=None))]
  fn new(
    slices: Vec<PyMarketSlice>,
    s: f64,
    r: f64,
    option_type: &str,
    q: Option<f64>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      use crate::calibration::double_heston::DoubleHestonCalibrator;
      let quotes = quotes_as(slices, parse_option_type(option_type)?);
      Ok(Self {
        inner: DoubleHestonCalibrator::new(s, r, q.unwrap_or(0.0), quotes),
      })
    })?
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PyDoubleHestonCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("Double-Heston calibration failed: {e}")))?;
    let p = &fit.params;
    Ok(PyDoubleHestonCalibrationResult::from_fit(
      &fit,
      p.first.v0,
      p.first.kappa,
      p.first.theta,
      p.first.sigma,
      p.first.rho,
      p.second.v0,
      p.second.kappa,
      p.second.theta,
      p.second.sigma,
      p.second.rho,
    ))
  }
}

/// Fit a selected Lévy model to option price quotes.
#[pyclass(dict, module = "stochastic_rs", name = "LevyCalibrator")]
pub struct PyLevyCalibrator {
  inner: crate::calibration::levy::LevyCalibrator,
}

#[pymethods]
impl PyLevyCalibrator {
  /// `model`: one of "vg", "nig", "cgmy", "merton_jd", "kou".
  #[new]
  #[pyo3(signature = (slices, s, r, q, model))]
  fn new(slices: Vec<PyMarketSlice>, s: f64, r: f64, q: f64, model: &str) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      use crate::calibration::levy::LevyModelType;
      let mt = match model.to_ascii_lowercase().as_str() {
        "vg" | "variance_gamma" => LevyModelType::VarianceGamma,
        "nig" => LevyModelType::Nig,
        "cgmy" => LevyModelType::Cgmy,
        "merton_jd" | "merton" | "mjd" => LevyModelType::MertonJd,
        "kou" => LevyModelType::Kou,
        o => {
          return Err(PyValueError::new_err(format!(
            "model must be one of vg/nig/cgmy/merton_jd/kou, got '{o}'"
          )));
        }
      };
      Ok(Self {
        inner: crate::calibration::levy::LevyCalibrator::new(mt, s, r, q, quotes(slices)),
      })
    })?
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PyLevyCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("Lévy calibration failed: {e}")))?;
    use crate::traits::CalibrationResult;
    Ok(PyLevyCalibrationResult::new(
      fit.params.values.clone(),
      fit.rmse(),
      fit.converged,
      fit.iterations,
      fit.message,
      fit.max_error,
    ))
  }
}

/// Fit a Heston model with double-exponential jumps to option price quotes.
#[pyclass(dict, module = "stochastic_rs", name = "HkdeCalibrator")]
pub struct PyHkdeCalibrator {
  inner: crate::calibration::hkde::HkdeCalibrator,
}

#[pymethods]
impl PyHkdeCalibrator {
  /// Heston + Kou double-exponential jump joint calibration over multiple maturities.
  #[new]
  #[pyo3(signature = (slices, s, r, option_type="call", q=None))]
  fn new(
    slices: Vec<PyMarketSlice>,
    s: f64,
    r: f64,
    option_type: &str,
    q: Option<f64>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let quotes = quotes_as(slices, parse_option_type(option_type)?);
      Ok(Self {
        inner: crate::calibration::hkde::HkdeCalibrator::new(s, r, q.unwrap_or(0.0), quotes),
      })
    })?
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PyHkdeCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("HKDE calibration failed: {e}")))?;
    let p = &fit.params;
    Ok(PyHkdeCalibrationResult::from_fit(
      &fit, p.v0, p.kappa, p.theta, p.sigma, p.rho, p.lambda, p.p_up, p.eta1, p.eta2,
    ))
  }
}

/// Rough Bergomi calibrator (Wasserstein-1 path matching, projected Adam).
#[pyclass(dict, module = "stochastic_rs", name = "RBergomiCalibrator")]
pub struct PyRBergomiCalibrator {
  inner:
    crate::calibration::rbergomi::RBergomiCalibrator<stochastic_rs_core::simd_rng::Deterministic>,
}

#[pymethods]
impl PyRBergomiCalibrator {
  /// `slices`: list of `(maturity, terminal_samples)` pairs.
  /// Initial guess uses Hurst=0.1, rho=-0.7, eta=2.0, xi0=Constant(0.04).
  #[new]
  #[pyo3(signature = (s0, r, slices, hurst=0.1, rho=-0.7, eta=2.0, xi0=0.04, max_iters=60, paths=1024))]
  fn new(
    s0: f64,
    r: f64,
    slices: Vec<(f64, Vec<f64>)>,
    hurst: f64,
    rho: f64,
    eta: f64,
    xi0: f64,
    max_iters: usize,
    paths: usize,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      use crate::calibration::rbergomi::*;
      let inner_slices: Vec<RBergomiMarketSlice> = slices
        .into_iter()
        .map(|(tau, terminal_samples)| RBergomiMarketSlice {
          tau,
          terminal_samples,
        })
        .collect();
      let params = RBergomiParams::new(hurst, rho, eta, RBergomiXi0::Constant(xi0));
      let config = RBergomiCalibrationConfig {
        n_paths: paths,
        ..RBergomiCalibrationConfig::default()
      };
      let options =
        crate::calibration::CalibrationOptions::default().with_max_iterations(max_iters);
      let inner = RBergomiCalibrator::new(s0, r, 0.0, params, inner_slices, config)
        .with_options(options)
        .with_seed(stochastic_rs_core::simd_rng::Deterministic::new(42));
      Ok(Self { inner })
    })?
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PyRBergomiCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("rBergomi calibration failed: {e}")))?;
    let p = &fit.params;
    let crate::calibration::rbergomi::RBergomiXi0::Constant(xi0) = &p.xi0 else {
      return Err(PyValueError::new_err("expected a constant xi0 calibration"));
    };
    Ok(PyRBergomiCalibrationResult::from_fit(
      &fit,
      p.hurst,
      p.rho,
      p.eta,
      *xi0,
      fit.loss.get(crate::LossMetric::Mse),
    ))
  }
}

/// Fit a CGMY model with stochastic volatility to option price quotes.
#[pyclass(dict, module = "stochastic_rs", name = "CgmysvCalibrator")]
pub struct PyCgmysvCalibrator {
  inner: crate::calibration::cgmysv::CgmysvCalibrator,
}

#[pymethods]
impl PyCgmysvCalibrator {
  /// CGMYSV (Carr-Geman-Madan-Yor + stochastic volatility) calibrator
  /// via Lewis Fourier pricing + Levenberg-Marquardt.
  #[new]
  fn new(slices: Vec<PyMarketSlice>, s: f64, r: f64, q: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::calibration::cgmysv::CgmysvCalibrator::new(s, r, q, quotes(slices)),
    })
  }

  /// Return the fitted parameters, errors and solver diagnostics.
  fn calibrate(&self, py: Python<'_>) -> PyResult<PyCgmysvCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(None))?
      .map_err(|e| PyValueError::new_err(format!("CGMYSV calibration failed: {e}")))?;
    let p = &fit.params;
    Ok(PyCgmysvCalibrationResult::from_fit(
      &fit,
      p.alpha,
      p.lambda_plus,
      p.lambda_minus,
      p.kappa,
      p.eta,
      p.zeta,
      p.rho,
      p.v0,
    ))
  }
}
