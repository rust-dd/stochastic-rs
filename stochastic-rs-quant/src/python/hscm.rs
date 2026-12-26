use super::results::PyHscmCalibrationResult;
use crate::traits::Calibrator;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::query::detached;
use super::query::model_methods;
use crate::calibration::HscmParams;

/// Heston with stochastic correlation, priced by Carr-Madan through `ModelPricer`, from
/// `(v0, kappa_v, theta_v, sigma_v, rho0, kappa_r, mu_r, sigma_r, rho2)`.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "HestonStochCorrPricer",
  from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyHestonStochCorrPricer {
  pub inner: crate::pricing::heston_stoch_corr::HestonStochCorrPricer,
}

model_methods!(PyHestonStochCorrPricer, {
  fn _parameters(&self) -> [f64; 9] {
    let m = &self.inner;
    [
      m.v0, m.kappa_v, m.theta_v, m.sigma_v, m.rho0, m.kappa_r, m.mu_r, m.sigma_r, m.rho2,
    ]
  }

  #[new]
  pub fn new(
    v0: f64,
    kappa_v: f64,
    theta_v: f64,
    sigma_v: f64,
    rho0: f64,
    kappa_r: f64,
    mu_r: f64,
    sigma_r: f64,
    rho2: f64,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::heston_stoch_corr::HestonStochCorrPricer::new(
        v0, kappa_v, theta_v, sigma_v, rho0, kappa_r, mu_r, sigma_r, rho2,
      ),
    })
  }
});

/// Market option for HSCM calibration: strike, maturity, observed call price and the rate it was
/// quoted at, which every option given to one `HscmCalibrator` shares.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "HscmMarketOption",
  from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyHscmMarketOption {
  pub inner: crate::OptionQuote,
  pub rate: f64,
}

#[pymethods]
impl PyHscmMarketOption {
  #[new]
  pub fn new(strike: f64, maturity: f64, price: f64, rate: f64) -> Self {
    Self {
      inner: crate::OptionQuote::new(strike, maturity, price, crate::OptionType::Call),
      rate,
    }
  }

  #[getter]
  fn strike(&self) -> f64 {
    self.inner.strike
  }

  #[getter]
  fn maturity(&self) -> f64 {
    self.inner.tau
  }

  #[getter]
  fn price(&self) -> f64 {
    self.inner.price
  }

  #[getter]
  fn rate(&self) -> f64 {
    self.rate
  }
}

/// Heston-stochastic-correlation calibrator (bounded Levenberg–Marquardt, 9 parameters); `initial_guess` overrides the
/// default mild-skew SPX-style start.
#[pyclass(dict, module = "stochastic_rs", name = "HscmCalibrator")]
pub struct PyHscmCalibrator {
  inner: crate::calibration::heston_stoch_corr::HscmCalibrator,
}

#[pymethods]
impl PyHscmCalibrator {
  /// `max_iter` caps solver iterations within a budget of 1,000 residual evaluations.
  /// Every option must carry the same `rate`.
  #[new]
  #[pyo3(signature = (s0, options, max_iter=500))]
  fn new(s0: f64, options: Vec<PyHscmMarketOption>, max_iter: usize) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      use crate::calibration::CalibrationOptions;
      use crate::calibration::heston_stoch_corr::HscmCalibrator;
      let rate = options.first().map_or(0.0, |o| o.rate);
      let quotes = options.iter().map(|o| o.inner).collect();
      let settings = CalibrationOptions::default().with_max_iterations(max_iter);
      let inner = HscmCalibrator::new(s0, rate, 0.0, quotes).with_options(settings);
      if let Some(other) = options.iter().find(|o| o.rate != rate) {
        return Err(PyValueError::new_err(format!(
          "HSCM quotes must share one rate; got {rate} and {}",
          other.rate
        )));
      }
      Ok(Self { inner })
    })?
  }

  /// initial_guess follows (kappa_v, theta_v, sigma_v, v0, kappa_r, mu_r, sigma_r, rho0, rho2).
  #[pyo3(signature = (initial_guess=None))]
  fn calibrate(
    &self,
    py: Python<'_>,
    initial_guess: Option<[f64; 9]>,
  ) -> PyResult<PyHscmCalibrationResult> {
    let fit = detached(py, || {
      self.inner.calibrate(initial_guess.map(HscmParams::new))
    })?
    .map_err(|e| PyValueError::new_err(format!("HSCM calibration failed: {e}")))?;
    let p = &fit.params;
    Ok(PyHscmCalibrationResult::from_fit(
      &fit, p.kappa_v, p.theta_v, p.sigma_v, p.v0, p.kappa_r, p.mu_r, p.sigma_r, p.rho0, p.rho2,
    ))
  }

  /// Calibrate then return the resulting `HestonStochCorrPricer` for direct pricing.
  #[pyo3(signature = (initial_guess=None))]
  fn calibrate_to_model(
    &self,
    py: Python<'_>,
    initial_guess: Option<[f64; 9]>,
  ) -> PyResult<PyHestonStochCorrPricer> {
    use crate::traits::ToModel;
    let res = detached(py, || {
      self.inner.calibrate(initial_guess.map(HscmParams::new))
    })?
    .map_err(|e| PyValueError::new_err(format!("HSCM calibration failed: {e}")))?;
    Ok(PyHestonStochCorrPricer {
      inner: res.to_model(),
    })
  }
}
