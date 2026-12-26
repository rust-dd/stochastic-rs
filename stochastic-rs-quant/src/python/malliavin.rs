//! European call Greeks with one explicit simulation budget per model.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::python::value_error_on_panic;
use stochastic_rs_stochastic::mc::McEstimate;

use super::PyMcEstimate;
use super::query::detached;
use crate::pricing::heston::HestonParams;
use crate::pricing::malliavin_greeks::GbmMalliavinGreeks;
use crate::pricing::malliavin_greeks::HestonMalliavinGreeks;

pub(super) fn stream(seed: Option<u64>) -> Deterministic {
  Deterministic::new(seed.unwrap_or_else(|| Unseeded.next_seed()))
}

fn check_grid(n_paths: usize, n_steps: usize) -> PyResult<()> {
  if n_paths == 0 || n_steps < 2 {
    return Err(PyValueError::new_err(
      "use n_paths >= 1 and n_steps >= 2 grid points",
    ));
  }
  Ok(())
}

/// Malliavin delta, gamma, vega and rho for a European call under geometric Brownian motion.
#[pyclass(dict, module = "stochastic_rs", name = "GbmMalliavinGreeks", frozen)]
pub struct PyGbmMalliavinGreeks {
  sigma: f64,
  n_paths: usize,
  n_steps: usize,
  seed: Option<u64>,
}

impl PyGbmMalliavinGreeks {
  fn estimate(
    &self,
    py: Python<'_>,
    [s, k, r, q, tau]: [f64; 5],
    compute: fn(&GbmMalliavinGreeks<Deterministic>) -> McEstimate<f64>,
  ) -> PyResult<PyMcEstimate> {
    detached(py, || {
      let model = GbmMalliavinGreeks::new(self.sigma, s, k, r, q, tau, self.n_paths, self.n_steps)
        .with_seed(stream(self.seed));
      compute(&model).into()
    })
  }
}

#[pymethods]
impl PyGbmMalliavinGreeks {
  #[new]
  #[pyo3(signature = (sigma, n_paths=10_000, n_steps=65, seed=None))]
  fn new(sigma: f64, n_paths: usize, n_steps: usize, seed: Option<u64>) -> PyResult<Self> {
    check_grid(n_paths, n_steps)?;
    if !(sigma.is_finite() && sigma > 0.0) {
      return Err(PyValueError::new_err("sigma must be finite and positive"));
    }
    Ok(Self {
      sigma,
      n_paths,
      n_steps,
      seed,
    })
  }

  /// Sensitivity to the spot.
  fn delta(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, q, tau], GbmMalliavinGreeks::delta)
  }

  /// Second derivative with respect to the spot.
  fn gamma(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, q, tau], GbmMalliavinGreeks::gamma)
  }

  /// Sensitivity per unit of volatility.
  fn vega(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, q, tau], GbmMalliavinGreeks::vega)
  }

  /// Sensitivity per unit of risk-free rate.
  fn rho(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, q, tau], GbmMalliavinGreeks::rho_greek)
  }
}

/// Heston European call Greeks at zero dividend yield, with Monte Carlo standard errors.
#[pyclass(dict, module = "stochastic_rs", name = "HestonMalliavinGreeks", frozen)]
pub struct PyHestonMalliavinGreeks {
  params: HestonParams,
  n_paths: usize,
  n_steps: usize,
  seed: Option<u64>,
}

impl PyHestonMalliavinGreeks {
  fn estimate(
    &self,
    py: Python<'_>,
    [s, k, r, tau]: [f64; 4],
    compute: fn(&HestonMalliavinGreeks<Deterministic>) -> McEstimate<f64>,
  ) -> PyResult<PyMcEstimate> {
    detached(py, || {
      let model = HestonMalliavinGreeks::new(self.params, s, k, r, tau, self.n_paths, self.n_steps)
        .with_seed(stream(self.seed));
      compute(&model).into()
    })
  }
}

#[pymethods]
impl PyHestonMalliavinGreeks {
  #[new]
  #[pyo3(signature = (v0, kappa, theta, sigma, rho, n_paths=10_000, n_steps=65, seed=None))]
  fn new(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    n_paths: usize,
    n_steps: usize,
    seed: Option<u64>,
  ) -> PyResult<Self> {
    check_grid(n_paths, n_steps)?;
    let params = value_error_on_panic(|| HestonParams::new(v0, kappa, theta, sigma, rho))?;
    if kappa < 0.0 {
      return Err(PyValueError::new_err(
        "the Euler scheme requires nonnegative kappa",
      ));
    }
    Ok(Self {
      params,
      n_paths,
      n_steps,
      seed,
    })
  }

  /// Conditional Euler delta.
  fn delta(&self, py: Python<'_>, s: f64, k: f64, r: f64, tau: f64) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, tau], HestonMalliavinGreeks::delta)
  }

  /// Conditional Euler gamma.
  fn gamma(&self, py: Python<'_>, s: f64, k: f64, r: f64, tau: f64) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, tau], HestonMalliavinGreeks::gamma)
  }

  /// Pathwise delta, with a half weight at a strike tie.
  fn delta_pathwise(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, tau], HestonMalliavinGreeks::delta_pathwise)
  }

  /// Localized El-Khatib delta with the pathwise remainder.
  fn delta_el_khatib(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, tau], HestonMalliavinGreeks::delta_el_khatib)
  }

  /// Derivative with respect to initial variance, using common random numbers.
  fn vega_v0(&self, py: Python<'_>, s: f64, k: f64, r: f64, tau: f64) -> PyResult<PyMcEstimate> {
    self.estimate(py, [s, k, r, tau], HestonMalliavinGreeks::vega_v0)
  }
}
