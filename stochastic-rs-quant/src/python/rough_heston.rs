//! Rough Heston characteristic functions, Lewis prices and least-squares calibration.

use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyComplex;
use pyo3::types::PyComplexMethods;
use stochastic_rs_distributions::python::value_error_on_panic;

use super::PyMarketSlice;
use super::calibration_basic::quotes;
use super::query::detached;
use super::query::model_methods;
use crate::calibration::CalibrationOptions;
use crate::calibration::RoughHestonCalibrator;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::RoughHeston;
use crate::pricing::fourier::RoughHestonCf;
use crate::pricing::fourier::RoughHestonParams;
use crate::traits::CalibrationResult;
use crate::traits::Calibrator;

fn selector(
  method: &str,
  order: Option<usize>,
  steps: Option<usize>,
  factors: Option<usize>,
  ratio: Option<f64>,
) -> PyResult<RoughHestonCf> {
  let cf = match method.to_ascii_lowercase().as_str() {
    "pade" if steps.is_none() && factors.is_none() && ratio.is_none() => RoughHestonCf::Pade {
      order: order.unwrap_or(4),
    },
    "adams" if order.is_none() && factors.is_none() && ratio.is_none() => RoughHestonCf::Adams {
      steps: steps.unwrap_or(200),
    },
    "lifted" if order.is_none() => RoughHestonCf::Lifted {
      steps: steps.unwrap_or(300),
      factors: factors.unwrap_or(20),
      ratio: ratio.unwrap_or(2.5),
    },
    _ => {
      return Err(PyValueError::new_err(
        "use method='pade' with order, 'adams' with steps, or 'lifted' with steps, factors and ratio",
      ));
    }
  };
  if let Some(reason) = cf.violation() {
    return Err(PyValueError::new_err(reason));
  }
  Ok(cf)
}

fn parameters([v0, kappa, theta, nu, rho, hurst]: [f64; 6]) -> RoughHestonParams {
  RoughHestonParams::new(v0, kappa, theta, nu, rho, hurst)
}

/// Rough Heston Lewis prices. Select Padé (default), fractional Adams or the lifted model.
/// The variance process has vol-of-vol nu and Hurst exponent in (0, 0.5).
#[pyclass(dict, module = "stochastic_rs", name = "RoughHeston", frozen)]
pub struct PyRoughHeston {
  pub(super) inner: RoughHeston,
}

model_methods!(PyRoughHeston, {
  #[new]
  #[pyo3(signature = (v0, kappa, theta, nu, rho, hurst, *, method="pade", order=None, steps=None, factors=None, ratio=None))]
  fn new(
    v0: f64,
    kappa: f64,
    theta: f64,
    nu: f64,
    rho: f64,
    hurst: f64,
    method: &str,
    order: Option<usize>,
    steps: Option<usize>,
    factors: Option<usize>,
    ratio: Option<f64>,
  ) -> PyResult<Self> {
    let cf = selector(method, order, steps, factors, ratio)?;
    value_error_on_panic(|| Self {
      inner: RoughHeston::new(parameters([v0, kappa, theta, nu, rho, hurst]), cf),
    })
  }

  /// Characteristic function of log(S_tau / F_tau). For Padé use -1 <= Im(xi) <= 0.
  fn chf<'py>(
    &self,
    py: Python<'py>,
    tau: f64,
    xi: &Bound<'py, PyComplex>,
  ) -> PyResult<Bound<'py, PyComplex>> {
    let z = Complex64::new(xi.real(), xi.imag());
    let value = detached(py, || self.inner.chf(tau, z))?;
    Ok(PyComplex::from_doubles(py, value.re, value.im))
  }
});

/// Fit the six rough Heston parameters to a collection of mixed call and put slices.
#[pyclass(dict, module = "stochastic_rs", name = "RoughHestonCalibrator", frozen)]
pub struct PyRoughHestonCalibrator {
  inner: RoughHestonCalibrator,
}

#[pymethods]
impl PyRoughHestonCalibrator {
  #[new]
  #[pyo3(signature = (slices, s, r, q, *, method="pade", order=None, steps=None, factors=None, ratio=None, max_iters=None))]
  fn new(
    slices: Vec<PyMarketSlice>,
    s: f64,
    r: f64,
    q: f64,
    method: &str,
    order: Option<usize>,
    steps: Option<usize>,
    factors: Option<usize>,
    ratio: Option<f64>,
    max_iters: Option<usize>,
  ) -> PyResult<Self> {
    let cf = selector(method, order, steps, factors, ratio)?;
    value_error_on_panic(|| {
      let inner = RoughHestonCalibrator::new(s, r, q, quotes(slices)).with_cf(cf);
      Self {
        inner: match max_iters {
          Some(n) => inner.with_options(CalibrationOptions::default().with_max_iterations(n)),
          None => inner,
        },
      }
    })
  }

  /// initial_guess follows (v0, kappa, theta, nu, rho, hurst).
  #[pyo3(signature = (initial_guess=None))]
  fn calibrate(
    &self,
    py: Python<'_>,
    initial_guess: Option<[f64; 6]>,
  ) -> PyResult<PyRoughHestonCalibrationResult> {
    let fit = detached(py, || self.inner.calibrate(initial_guess.map(parameters)))?
      .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyRoughHestonCalibrationResult {
      params: fit.params,
      cf: fit.diagnostics,
      rmse: fit.rmse(),
      converged: fit.converged,
      iterations: fit.iterations,
      message: fit.message,
      max_error: fit.max_error,
    })
  }
}

/// Fitted rough Heston coefficients, characteristic-function settings and solver diagnostics.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "RoughHestonCalibrationResult",
  frozen,
  eq
)]
#[derive(PartialEq)]
pub struct PyRoughHestonCalibrationResult {
  params: RoughHestonParams,
  cf: RoughHestonCf,
  #[pyo3(get)]
  rmse: f64,
  #[pyo3(get)]
  converged: bool,
  #[pyo3(get)]
  iterations: Option<usize>,
  #[pyo3(get)]
  message: Option<String>,
  #[pyo3(get)]
  max_error: Option<f64>,
}

#[pymethods]
impl PyRoughHestonCalibrationResult {
  #[new]
  #[pyo3(signature = (params, rmse, converged, iterations=None, message=None, max_error=None, method="pade", order=None, steps=None, factors=None, ratio=None))]
  fn new(
    params: [f64; 6],
    rmse: f64,
    converged: bool,
    iterations: Option<usize>,
    message: Option<String>,
    max_error: Option<f64>,
    method: &str,
    order: Option<usize>,
    steps: Option<usize>,
    factors: Option<usize>,
    ratio: Option<f64>,
  ) -> PyResult<Self> {
    Ok(Self {
      params: value_error_on_panic(|| parameters(params))?,
      cf: selector(method, order, steps, factors, ratio)?,
      rmse,
      converged,
      iterations,
      message,
      max_error,
    })
  }

  #[getter]
  fn params(&self) -> (f64, f64, f64, f64, f64, f64) {
    (
      self.v0(),
      self.kappa(),
      self.theta(),
      self.nu(),
      self.rho(),
      self.hurst(),
    )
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
  fn nu(&self) -> f64 {
    self.params.nu
  }
  #[getter]
  fn rho(&self) -> f64 {
    self.params.rho
  }
  #[getter]
  fn hurst(&self) -> f64 {
    self.params.hurst
  }
  #[getter]
  fn method(&self) -> &'static str {
    match self.cf {
      RoughHestonCf::Pade { .. } => "pade",
      RoughHestonCf::Adams { .. } => "adams",
      RoughHestonCf::Lifted { .. } => "lifted",
    }
  }
  #[getter]
  fn order(&self) -> Option<usize> {
    match self.cf {
      RoughHestonCf::Pade { order } => Some(order),
      _ => None,
    }
  }
  #[getter]
  fn steps(&self) -> Option<usize> {
    match self.cf {
      RoughHestonCf::Adams { steps } | RoughHestonCf::Lifted { steps, .. } => Some(steps),
      _ => None,
    }
  }
  #[getter]
  fn factors(&self) -> Option<usize> {
    match self.cf {
      RoughHestonCf::Lifted { factors, .. } => Some(factors),
      _ => None,
    }
  }
  #[getter]
  fn ratio(&self) -> Option<f64> {
    match self.cf {
      RoughHestonCf::Lifted { ratio, .. } => Some(ratio),
      _ => None,
    }
  }

  /// Recover the same characteristic function and grid used by the fit.
  fn to_model(&self) -> PyResult<PyRoughHeston> {
    value_error_on_panic(|| PyRoughHeston {
      inner: RoughHeston::new(self.params, self.cf),
    })
  }
}
