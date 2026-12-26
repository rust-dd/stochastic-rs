use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::curves::PyDiscountCurve;
use super::query::Input;
use super::query::Sides;
use super::query::prices;
use crate::traits::ShortRatePricer;

fn bond_prices(
  py: Python<'_>,
  bond: &(impl ShortRatePricer + Sync),
  r_t: Input,
  tau: Input,
) -> PyResult<Py<PyAny>> {
  prices(
    py,
    [
      r_t,
      tau,
      Input::constant(0.0),
      Input::constant(0.0),
      Input::constant(0.0),
    ],
    Sides::call(),
    |r_t, tau, _, _, _, _| bond.zero_coupon_price(r_t, tau),
  )
}

fn check_reversion(theta: f64, sigma: f64) -> PyResult<()> {
  if !(theta.is_finite() && theta > 0.0 && sigma.is_finite() && sigma >= 0.0) {
    return Err(PyValueError::new_err(
      "mean reversion must be positive and volatility nonnegative, both finite",
    ));
  }
  Ok(())
}

/// Vasicek zero-coupon bond with absolute volatility sigma.
#[pyclass(dict, module = "stochastic_rs", name = "VasicekBond", frozen)]
pub struct PyVasicekBond {
  inner: crate::bonds::vasicek::Vasicek,
}

#[pymethods]
impl PyVasicekBond {
  #[new]
  fn new(theta: f64, mu: f64, sigma: f64) -> PyResult<Self> {
    check_reversion(theta, sigma)?;
    if !mu.is_finite() {
      return Err(PyValueError::new_err("mu must be finite"));
    }
    Ok(Self {
      inner: crate::bonds::vasicek::Vasicek::new(theta, mu, sigma),
    })
  }

  /// Discount one unit at tau years for the current short rate r_t.
  fn price(&self, py: Python<'_>, r_t: Input, tau: Input) -> PyResult<Py<PyAny>> {
    bond_prices(py, &self.inner, r_t, tau)
  }
}

/// CIR zero-coupon bond with reversion speed theta and long-run mean mu.
#[pyclass(dict, module = "stochastic_rs", name = "CirBond", frozen)]
pub struct PyCirBond {
  inner: crate::bonds::cir::Cir,
}

#[pymethods]
impl PyCirBond {
  #[new]
  fn new(theta: f64, mu: f64, sigma: f64) -> PyResult<Self> {
    check_reversion(theta, sigma)?;
    if !(mu.is_finite() && mu >= 0.0 && sigma > 0.0) {
      return Err(PyValueError::new_err(
        "mu must be finite and nonnegative and sigma must be positive",
      ));
    }
    Ok(Self {
      inner: crate::bonds::cir::Cir::new(theta, mu, sigma),
    })
  }

  /// Discount one unit at tau years for the current short rate r_t.
  fn price(&self, py: Python<'_>, r_t: Input, tau: Input) -> PyResult<Py<PyAny>> {
    bond_prices(py, &self.inner, r_t, tau)
  }
}

/// Hull–White zero-coupon bond from a discount curve or a projection at a single maturity.
#[pyclass(dict, module = "stochastic_rs", name = "HullWhiteBond", frozen)]
pub struct PyHullWhiteBond {
  inner: crate::bonds::hull_white::HullWhite,
}

#[pymethods]
impl PyHullWhiteBond {
  /// With projections the supplied tau is the only supported horizon.
  #[new]
  fn new(
    alpha: f64,
    sigma: f64,
    t: f64,
    tau: f64,
    p0_at_t: f64,
    p0_at_maturity: f64,
    f0_at_t: f64,
  ) -> PyResult<Self> {
    check_reversion(alpha, sigma)?;
    if !(t.is_finite()
      && t >= 0.0
      && tau.is_finite()
      && tau >= 0.0
      && f0_at_t.is_finite()
      && [p0_at_t, p0_at_maturity]
        .into_iter()
        .all(|p| p.is_finite() && p > 0.0))
    {
      return Err(PyValueError::new_err(
        "use finite projections with nonnegative times and positive discount factors",
      ));
    }
    Ok(Self {
      inner: crate::bonds::hull_white::HullWhite::from_projection(
        alpha,
        sigma,
        t,
        p0_at_t,
        p0_at_maturity,
        f0_at_t,
        tau,
      ),
    })
  }

  /// Retain the curve for repricing at any horizon, with evaluation time t in years.
  #[staticmethod]
  #[pyo3(signature = (curve, alpha, sigma, t=0.0))]
  fn from_curve(curve: &PyDiscountCurve, alpha: f64, sigma: f64, t: f64) -> PyResult<Self> {
    check_reversion(alpha, sigma)?;
    if !(t.is_finite() && t >= 0.0) {
      return Err(PyValueError::new_err("t must be finite and nonnegative"));
    }
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::bonds::hull_white::HullWhite::from_curve(&curve.inner, alpha, sigma, t, 0.0),
    })
  }

  /// Discount one unit at tau years for the current short rate r_t.
  fn price(&self, py: Python<'_>, r_t: Input, tau: Input) -> PyResult<Py<PyAny>> {
    bond_prices(py, &self.inner, r_t, tau)
  }
}
