//! Multi-asset European payoffs on the conditional Heston engine.

use numpy::AllowTypeChange;
use numpy::IntoPyArray;
use numpy::PyArray1;
use numpy::PyArrayLike2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;

use super::malliavin::stream;
use super::query::detached;
use crate::pricing::malliavin_thalmaier::AssetParams;
use crate::pricing::malliavin_thalmaier::MtGreeks;
use crate::pricing::malliavin_thalmaier::MtPayoff;
use crate::pricing::malliavin_thalmaier::MultiHestonParams;

/// Call, put, two-asset digital put, basket call or worst-of put for MtGreeks.
#[pyclass(dict, module = "stochastic_rs", name = "MtPayoff", frozen)]
pub struct PyMtPayoff {
  inner: MtPayoff<f64>,
}

#[pymethods]
impl PyMtPayoff {
  /// Use strike and asset for a vanilla, strikes for a digital, or strike and weights for a basket.
  #[new]
  #[pyo3(signature = (kind, strike=None, *, asset=None, strikes=None, weights=None))]
  fn new(
    kind: &str,
    strike: Option<f64>,
    asset: Option<usize>,
    strikes: Option<[f64; 2]>,
    weights: Option<Vec<f64>>,
  ) -> PyResult<Self> {
    let inner = match (kind, strike, asset, strikes, weights) {
      ("call", Some(strike), Some(asset), None, None) => MtPayoff::Call { asset, strike },
      ("put", Some(strike), Some(asset), None, None) => MtPayoff::Put { asset, strike },
      ("digital_put_2d", None, None, Some(strikes), None) => MtPayoff::DigitalPut2D { strikes },
      ("basket_call", Some(strike), None, None, Some(weights)) => {
        if weights.is_empty() || weights.iter().any(|w| !w.is_finite()) {
          return Err(PyValueError::new_err(
            "use one finite basket weight per asset",
          ));
        }
        MtPayoff::BasketCall { weights, strike }
      }
      ("worst_of_put", Some(strike), None, None, None) => MtPayoff::WorstOfPut { strike },
      _ => {
        return Err(PyValueError::new_err(
          "use call/put with strike and asset, digital_put_2d with two strikes, basket_call with strike and weights, or worst_of_put with strike",
        ));
      }
    };
    Ok(Self { inner })
  }
}

impl PyMtPayoff {
  fn checked(&self, n_assets: usize) -> PyResult<&MtPayoff<f64>> {
    let valid = match &self.inner {
      MtPayoff::Call { asset, .. } | MtPayoff::Put { asset, .. } => *asset < n_assets,
      MtPayoff::DigitalPut2D { .. } => n_assets == 2,
      MtPayoff::BasketCall { weights, .. } => weights.len() == n_assets,
      MtPayoff::WorstOfPut { .. } => true,
    };
    if !valid {
      return Err(PyValueError::new_err(
        "payoff does not match the model's asset count",
      ));
    }
    Ok(&self.inner)
  }
}

/// Malliavin–Thalmaier estimator using one row of (s, v0, kappa, theta, sigma, rho) per asset.
#[pyclass(dict, module = "stochastic_rs", name = "MtGreeks", frozen)]
pub struct PyMtGreeks {
  inner: MtGreeks<f64>,
  n_assets: usize,
  seed: Option<u64>,
}

impl PyMtGreeks {
  fn estimate<T: Send>(
    &self,
    py: Python<'_>,
    payoff: &PyMtPayoff,
    f: impl FnOnce(&MtGreeks<f64, Deterministic>, &MtPayoff<f64>) -> T + Send,
  ) -> PyResult<T> {
    let payoff = payoff.checked(self.n_assets)?;
    detached(py, || {
      f(&self.inner.clone().with_seed(stream(self.seed)), payoff)
    })
  }
}

#[pymethods]
impl PyMtGreeks {
  /// Conditional deltas require independent variance noise or deterministic variance for each asset.
  #[new]
  #[pyo3(signature = (assets, cross_corr, r, tau, n_steps, h, n_paths, seed=None))]
  fn new(
    py: Python<'_>,
    assets: PyArrayLike2<'_, f64, AllowTypeChange>,
    cross_corr: PyArrayLike2<'_, f64, AllowTypeChange>,
    r: f64,
    tau: f64,
    n_steps: usize,
    h: f64,
    n_paths: usize,
    seed: Option<u64>,
  ) -> PyResult<Self> {
    let rows = assets.as_array();
    let n_assets = rows.nrows();
    if n_assets < 2 || rows.ncols() != 6 {
      return Err(PyValueError::new_err(
        "provide at least two rows of (s, v0, kappa, theta, sigma, rho)",
      ));
    }
    let assets = rows
      .rows()
      .into_iter()
      .map(|row| AssetParams::new(row[0], row[1], row[2], row[3], row[4], row[5]))
      .collect();
    let params = MultiHestonParams::new(assets, cross_corr.as_array().to_owned(), r, tau, n_steps);
    let inner = detached(py, || MtGreeks::try_new(params, h, n_paths))?
      .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Self {
      inner,
      n_assets,
      seed,
    })
  }

  /// Discounted payoff average.
  fn price(&self, py: Python<'_>, payoff: &PyMtPayoff) -> PyResult<f64> {
    self.estimate(py, payoff, MtGreeks::price)
  }

  /// Conditional weight estimate of the spot sensitivity for one asset.
  fn delta(&self, py: Python<'_>, payoff: &PyMtPayoff, asset: usize) -> PyResult<f64> {
    self
      .estimate(py, payoff, |model, payoff| model.try_delta(payoff, asset))?
      .map_err(|e| PyValueError::new_err(e.to_string()))
  }

  /// Conditional weight estimates in the same order as the asset rows.
  fn all_deltas<'py>(
    &self,
    py: Python<'py>,
    payoff: &PyMtPayoff,
  ) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = self
      .estimate(py, payoff, MtGreeks::try_all_deltas)?
      .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(values.into_pyarray(py))
  }

  /// Central bump of asset_b spot in the delta of asset_a.
  fn cross_gamma(
    &self,
    py: Python<'_>,
    payoff: &PyMtPayoff,
    asset_a: usize,
    asset_b: usize,
  ) -> PyResult<f64> {
    self
      .estimate(py, payoff, |model, payoff| {
        model.try_cross_gamma(payoff, asset_a, asset_b)
      })?
      .map_err(|e| PyValueError::new_err(e.to_string()))
  }

  /// Initial volatility sensitivity using common random numbers.
  fn vega(&self, py: Python<'_>, payoff: &PyMtPayoff, asset: usize) -> PyResult<f64> {
    self.estimate(py, payoff, |model, payoff| model.vega(payoff, asset))
  }

  /// Initial variance sensitivity using common random numbers.
  fn vega_v0(&self, py: Python<'_>, payoff: &PyMtPayoff, asset: usize) -> PyResult<f64> {
    self.estimate(py, payoff, |model, payoff| model.vega_v0(payoff, asset))
  }
}
