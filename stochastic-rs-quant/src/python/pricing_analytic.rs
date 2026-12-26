use pyo3::prelude::*;
use stochastic_rs_distributions::python::value_error_on_panic;

use super::parse_option_type;
use super::query::model_methods;
use crate::pricing::bsm::BsmCoc;
use crate::pricing::heston::HestonParams;

/// Black–Scholes–Merton with continuous yield and volatility sigma.
#[pyclass(dict, module = "stochastic_rs", name = "BsmPricer", frozen)]
pub struct PyBsmPricer {
  inner: crate::pricing::bsm::BsmPricer,
}

model_methods!(PyBsmPricer, {
  #[new]
  fn new(sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::bsm::BsmPricer::new(sigma, BsmCoc::Merton1973),
    })
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn delta(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.delta(s, k, r, q, tau, side))
  }

  fn gamma(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
    value_error_on_panic(|| self.inner.gamma(s, k, r, q, tau))
  }

  fn vega(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
    value_error_on_panic(|| self.inner.vega(s, k, r, q, tau))
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn theta(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.theta(s, k, r, q, tau, side))
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn rho(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.rho(s, k, r, q, tau, side))
  }

  fn vanna(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
    value_error_on_panic(|| self.inner.vanna(s, k, r, q, tau))
  }

  #[pyo3(signature = (s, k, r, q, tau, option_type="call"))]
  fn charm(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: &str) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.charm(s, k, r, q, tau, side))
  }

  /// Volatility implied by an observed price.
  #[pyo3(signature = (price, s, k, r, q, tau, option_type="call"))]
  fn implied_volatility(
    &self,
    price: f64,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
    option_type: &str,
  ) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.implied_volatility(price, s, k, r, q, tau, side))
  }
});

/// Heston stochastic volatility with an optional volatility risk premium.
#[pyclass(dict, module = "stochastic_rs", name = "HestonPricer", frozen)]
pub struct PyHestonPricer {
  inner: crate::pricing::heston::HestonPricer,
}

model_methods!(PyHestonPricer, {
  #[new]
  #[pyo3(signature = (v0, kappa, theta, sigma, rho, lambda_=0.0))]
  fn new(v0: f64, kappa: f64, theta: f64, sigma: f64, rho: f64, lambda_: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::heston::HestonPricer::new(HestonParams::new(
        v0, kappa, theta, sigma, rho,
      ))
      .with_vol_risk_premium(lambda_),
    })
  }
});

/// SABR volatility smile with initial volatility alpha and vol-of-vol nu.
#[pyclass(dict, module = "stochastic_rs", name = "SabrPricer", frozen)]
pub struct PySabrPricer {
  inner: crate::pricing::sabr::SabrPricer,
}

model_methods!(PySabrPricer, {
  #[new]
  fn new(alpha: f64, beta: f64, nu: f64, rho: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::sabr::SabrPricer::new(crate::pricing::sabr::SabrParams::new(
        alpha, beta, rho, nu,
      )),
    })
  }
});

/// Merton jump diffusion with a Poisson series of at most m terms.
#[pyclass(dict, module = "stochastic_rs", name = "Merton1976Pricer", frozen)]
pub struct PyMerton1976Pricer {
  inner: crate::pricing::merton_jump::Merton1976Pricer,
}

model_methods!(PyMerton1976Pricer, {
  #[new]
  #[pyo3(signature = (sigma, lambda_, gamma_, m=50))]
  fn new(sigma: f64, lambda_: f64, gamma_: f64, m: usize) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::merton_jump::Merton1976Pricer::new(
        sigma,
        lambda_,
        gamma_,
        m,
        BsmCoc::Merton1973,
      ),
    })
  }
});

/// Quanto prices in domestic currency with a fixed exchange rate.
#[pyclass(dict, module = "stochastic_rs", name = "QuantoPricer", frozen)]
pub struct PyQuantoPricer {
  inner: crate::pricing::quanto::QuantoPricer,
}

model_methods!(PyQuantoPricer, {
  #[new]
  fn new(sigma: f64, r_f: f64, sigma_fx: f64, rho: f64, fixed_rate: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::quanto::QuantoPricer::new(sigma, sigma_fx, rho, r_f, fixed_rate),
    })
  }

  fn forward(&self, s: f64, q: f64, tau: f64) -> f64 {
    self.inner.forward(s, q, tau)
  }
});

/// Bachelier normal volatility in price units per square-root year.
#[pyclass(dict, module = "stochastic_rs", name = "BachelierPricer", frozen)]
pub struct PyBachelierPricer {
  inner: crate::pricing::bachelier::BachelierPricer,
}

model_methods!(PyBachelierPricer, {
  #[new]
  fn new(sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::bachelier::BachelierPricer::new(sigma),
    })
  }

  fn vega(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
    value_error_on_panic(|| self.inner.vega(s, k, r, q, tau))
  }

  /// Volatility implied by an observed price.
  #[pyo3(signature = (price, s, k, r, q, tau, option_type="call"))]
  fn implied_volatility(
    &self,
    price: f64,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
    option_type: &str,
  ) -> PyResult<f64> {
    let side = parse_option_type(option_type)?;
    value_error_on_panic(|| self.inner.implied_volatility(price, s, k, r, q, tau, side))
  }
  fn forward(&self, s: f64, r: f64, q: f64, tau: f64) -> f64 {
    self.inner.forward(s, r, q, tau)
  }
});

/// Heston ADI solver. With a barrier the call is down-and-out and the put is NaN.
#[pyclass(dict, module = "stochastic_rs", name = "HestonAdiPricer", frozen)]
pub struct PyHestonAdiPricer {
  inner: crate::pricing::heston_adi::HestonAdiPricer,
}

model_methods!(PyHestonAdiPricer, {
  #[new]
  #[pyo3(signature = (v0, kappa, theta, sigma, rho, m1=100, m2=50, steps=50, scheme="mcs", damping=true, barrier=None))]
  fn new(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    m1: usize,
    m2: usize,
    steps: usize,
    scheme: &str,
    damping: bool,
    barrier: Option<f64>,
  ) -> PyResult<Self> {
    value_error_on_panic(|| -> PyResult<Self> {
      use crate::pricing::heston_adi::AdiScheme;
      let scheme = match scheme.to_ascii_lowercase().as_str() {
        "douglas" | "do" => AdiScheme::Douglas,
        "cs" | "craig_sneyd" | "craig-sneyd" => AdiScheme::CraigSneyd,
        "mcs" | "modified_craig_sneyd" => AdiScheme::ModifiedCraigSneyd,
        "hv" | "hundsdorfer_verwer" => AdiScheme::HundsdorferVerwer,
        other => {
          return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "scheme must be douglas/cs/mcs/hv, got '{other}'"
          )));
        }
      };
      let mut inner = crate::pricing::heston_adi::HestonAdiPricer::new(HestonParams::new(
        v0, kappa, theta, sigma, rho,
      ))
      .with_grid(m1, m2, steps)
      .with_scheme(scheme)
      .with_damping(damping);
      if let Some(b) = barrier {
        inner = inner.with_barrier(b);
      }
      Ok(Self { inner })
    })?
  }
});
