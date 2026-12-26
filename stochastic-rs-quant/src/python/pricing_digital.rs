use pyo3::prelude::*;
use stochastic_rs_distributions::python::value_error_on_panic;

use super::parse_option_type;
use super::query::model_methods;

/// Cash-or-nothing digital paying cash on exercise.
#[pyclass(dict, module = "stochastic_rs", name = "CashOrNothingPricer", frozen)]
pub struct PyCashOrNothingPricer {
  inner: crate::pricing::digital::CashOrNothingPricer,
}

model_methods!(PyCashOrNothingPricer, {
  #[new]
  fn new(cash: f64, sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::digital::CashOrNothingPricer::new(cash, sigma),
    })
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn delta(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.delta(s, k, r, q, tau, side))
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn gamma(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.gamma(s, k, r, q, tau, side))
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn vega(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.vega(s, k, r, q, tau, side))
  }
});

/// Asset-or-nothing digital.
#[pyclass(dict, module = "stochastic_rs", name = "AssetOrNothingPricer", frozen)]
pub struct PyAssetOrNothingPricer {
  inner: crate::pricing::digital::AssetOrNothingPricer,
}

model_methods!(PyAssetOrNothingPricer, {
  #[new]
  fn new(sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::digital::AssetOrNothingPricer::new(sigma),
    })
  }
});

/// Gap option paying against k2 when the query strike triggers exercise.
#[pyclass(dict, module = "stochastic_rs", name = "GapPricer", frozen)]
pub struct PyGapPricer {
  inner: crate::pricing::digital::GapPricer,
}

model_methods!(PyGapPricer, {
  #[new]
  fn new(k2: f64, sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::digital::GapPricer::new(k2, sigma),
    })
  }
});

/// Supershare with the lower trigger as query strike. A put returns NaN.
#[pyclass(dict, module = "stochastic_rs", name = "SuperSharePricer", frozen)]
pub struct PySuperSharePricer {
  inner: crate::pricing::digital::SuperSharePricer,
}

model_methods!(PySuperSharePricer, {
  #[new]
  fn new(x_high: f64, sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::digital::SuperSharePricer::new(x_high, sigma),
    })
  }
});
