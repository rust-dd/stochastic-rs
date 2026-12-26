//! G2++ rate options with a constant shift (Brigo & Mercurio, 2006, §4.2, DOI 10.1007/978-3-540-34604-3).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::instruments::InterestRateOptionKind;
use crate::instruments::SwaptionDirection;
use crate::pricing::G2ppParams;
use crate::pricing::G2ppPricer;

pub(super) fn parse_swaption_direction(direction: &str) -> PyResult<SwaptionDirection> {
  match direction.to_ascii_lowercase().as_str() {
    "payer" | "p" => Ok(SwaptionDirection::Payer),
    "receiver" | "r" => Ok(SwaptionDirection::Receiver),
    other => Err(PyValueError::new_err(format!(
      "direction must be 'payer' or 'receiver', got '{other}'"
    ))),
  }
}

/// Two Gaussian factors starting at zero with constant shift phi. Prices are per unit notional.
/// Times are in years from today. Accruals are the individual coupon year fractions.
#[pyclass(dict, module = "stochastic_rs", name = "G2ppPricer", frozen)]
pub struct PyG2ppPricer {
  inner: G2ppPricer,
}

#[pymethods]
impl PyG2ppPricer {
  /// Use the five G2ppSwaptionCalibrator coefficients in order, followed by its initial_rate.
  #[new]
  fn new(a: f64, b: f64, sigma: f64, eta: f64, rho: f64, phi: f64) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: G2ppPricer::new(G2ppParams::new(a, b, sigma, eta, rho, phi)),
    })
  }

  /// Model discount factor at tau years. A negative or nonfinite time gives NaN.
  fn zero_coupon_price(&self, tau: f64) -> f64 {
    self.inner.zero_coupon_price(tau)
  }

  /// European payer or receiver on a swap starting at tau. Invalid numerical queries give NaN.
  fn price_swaption(
    &self,
    py: Python<'_>,
    direction: &str,
    strike: f64,
    tau: f64,
    coupon_times: Vec<f64>,
    accruals: Vec<f64>,
  ) -> PyResult<f64> {
    let direction = parse_swaption_direction(direction)?;
    super::query::detached(py, || {
      self
        .inner
        .price_swaption(direction, strike, tau, &coupon_times, &accruals)
    })
  }

  /// Cap or floor resetting at start and each earlier payment. Invalid numerical queries give NaN.
  fn price_cap_floor(
    &self,
    py: Python<'_>,
    kind: &str,
    strike: f64,
    start: f64,
    coupon_times: Vec<f64>,
    accruals: Vec<f64>,
  ) -> PyResult<f64> {
    let kind = match kind.to_ascii_lowercase().as_str() {
      "cap" => InterestRateOptionKind::Cap,
      "floor" => InterestRateOptionKind::Floor,
      other => {
        return Err(PyValueError::new_err(format!(
          "kind must be 'cap' or 'floor', got '{other}'"
        )));
      }
    };
    super::query::detached(py, || {
      self
        .inner
        .price_cap_floor(kind, strike, start, &coupon_times, &accruals)
    })
  }
}
