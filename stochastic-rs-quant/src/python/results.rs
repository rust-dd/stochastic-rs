//! Named, read-only calibration results with common solver diagnostics.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::calibration::Calibrated;
use crate::traits::CalibrationResult;

pub(super) type FitDiagnostics = (f64, bool, Option<usize>, Option<String>, Option<f64>);

pub(super) fn restore_fit<P>(params: P, diagnostics: FitDiagnostics) -> Calibrated<P> {
  let (rmse, converged, iterations, message, max_error) = diagnostics;
  let mut loss = crate::CalibrationLossScore::default();
  loss.scores.insert(crate::LossMetric::Rmse, rmse);
  let mut fit = Calibrated::new(params, loss, converged);
  fit.iterations = iterations;
  fit.message = message;
  fit.max_error = max_error;
  fit
}

macro_rules! result_class {
  ($class:ident, $name:literal, [$($field:ident),+], $($extra:ident),*) => {
    /// Fitted parameters in model order and the solver's diagnostics.
    #[pyclass(dict, module = "stochastic_rs", name = $name, frozen, get_all, eq)]
    #[derive(PartialEq)]
    pub struct $class {
      $($field: f64,)+
      $($extra: f64,)*
      rmse: f64,
      converged: bool,
      iterations: Option<usize>,
      message: Option<String>,
      max_error: Option<f64>,
    }

    impl $class {
      pub(super) fn from_fit<P: Clone, D>(
        fit: &Calibrated<P, D>,
        $($field: f64,)+
        $($extra: f64,)*
      ) -> Self {
        Self {
          $($field,)+
          $($extra,)*
          rmse: fit.rmse(),
          converged: fit.converged,
          iterations: fit.iterations,
          message: fit.message.clone(),
          max_error: fit.max_error,
        }
      }
    }

    #[pymethods]
    impl $class {
      #[new]
      #[pyo3(signature = (params, rmse, converged, $($extra,)* iterations=None, message=None, max_error=None))]
      fn new(
        params: Vec<f64>,
        rmse: f64,
        converged: bool,
        $($extra: f64,)*
        iterations: Option<usize>,
        message: Option<String>,
        max_error: Option<f64>,
      ) -> PyResult<Self> {
        let &[$($field,)+] = params.as_slice() else {
          return Err(PyValueError::new_err(concat!("expected parameters ", stringify!(($($field),+)))));
        };
        Ok(Self {
          $($field,)+
          $($extra,)*
          rmse,
          converged,
          iterations,
          message,
          max_error,
        })
      }

      /// Parameter tuple, excluding loss and solver diagnostics.
      #[getter]
      fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [$(self.$field,)+])
      }
    }
  };
}

result_class!(PyBsmCalibrationResult, "BsmCalibrationResult", [sigma],);
result_class!(
  PyHestonCalibrationResult,
  "HestonCalibrationResult",
  [v0, kappa, theta, sigma, rho],
);
result_class!(
  PySabrCalibrationResult,
  "SabrCalibrationResult",
  [alpha, beta, nu, rho],
);
result_class!(
  PySabrCapletCalibrationResult,
  "SabrCapletCalibrationResult",
  [alpha, beta, nu, rho],
);
result_class!(
  PySvjCalibrationResult,
  "SvjCalibrationResult",
  [v0, kappa, theta, sigma, rho, lambda_, mu_j, sigma_j],
);
result_class!(
  PyDoubleHestonCalibrationResult,
  "DoubleHestonCalibrationResult",
  [
    v1_0, kappa1, theta1, sigma1, rho1, v2_0, kappa2, theta2, sigma2, rho2
  ],
);
result_class!(
  PyHkdeCalibrationResult,
  "HkdeCalibrationResult",
  [v0, kappa, theta, sigma, rho, lambda_, p_up, eta1, eta2],
);
result_class!(
  PyRBergomiCalibrationResult,
  "RBergomiCalibrationResult",
  [hurst, rho, eta, xi0],
  final_loss
);
result_class!(
  PyCgmysvCalibrationResult,
  "CgmysvCalibrationResult",
  [alpha, lambda_plus, lambda_minus, kappa, eta, zeta, rho, v0],
);
result_class!(
  PyHscmCalibrationResult,
  "HscmCalibrationResult",
  [
    kappa_v, theta_v, sigma_v, v0, kappa_r, mu_r, sigma_r, rho0, rho2
  ],
);
result_class!(
  PyHullWhiteSwaptionCalibrationResult,
  "HullWhiteSwaptionCalibrationResult",
  [mean_reversion, sigma],
);
result_class!(
  PyBlackKarasinskiSwaptionCalibrationResult,
  "BlackKarasinskiSwaptionCalibrationResult",
  [mean_reversion, sigma],
);
result_class!(
  PyG2ppSwaptionCalibrationResult,
  "G2ppSwaptionCalibrationResult",
  [a, b, sigma, eta, rho],
);
result_class!(
  PySviCalibrationResult,
  "SviCalibrationResult",
  [a, b, rho, m, sigma],
);
result_class!(
  PySsviCalibrationResult,
  "SsviCalibrationResult",
  [rho, eta, gamma_],
);

/// Parameters in the selected Lévy model's order and the solver's diagnostics.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "LevyCalibrationResult",
  frozen,
  get_all,
  eq
)]
#[derive(PartialEq)]
pub struct PyLevyCalibrationResult {
  params: Vec<f64>,
  rmse: f64,
  converged: bool,
  iterations: Option<usize>,
  message: Option<String>,
  max_error: Option<f64>,
}

#[pymethods]
impl PyLevyCalibrationResult {
  #[new]
  #[pyo3(signature = (params, rmse, converged, iterations=None, message=None, max_error=None))]
  pub(super) fn new(
    params: Vec<f64>,
    rmse: f64,
    converged: bool,
    iterations: Option<usize>,
    message: Option<String>,
    max_error: Option<f64>,
  ) -> Self {
    Self {
      params,
      rmse,
      converged,
      iterations,
      message,
      max_error,
    }
  }
}
