//! Python surface of the surrogates and their calibration, in `--features ai` builds only: the
//! published wheels leave candle out.

use ndarray::Array2;
use ndarray::Ix2;
use numpy::IntoPyArray;
use numpy::PyReadonlyArray2;
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use stochastic_rs_core::simd_rng::Deterministic;

use crate::calibration::SurrogateCalibrationResult;
use crate::calibration::SurrogateCalibrator;
use crate::calibration::SurrogateModel;
use crate::volatility::common::StochVolModelSpec;
use crate::volatility::common::StochVolNn;
use crate::volatility::common::TrainConfig;
use crate::volatility::common::TrainReport;

fn err(e: anyhow::Error) -> PyErr {
  PyValueError::new_err(format!("{e:#}"))
}

fn report_dict<'py>(py: Python<'py>, report: &TrainReport) -> PyResult<Bound<'py, PyDict>> {
  let out = PyDict::new(py);
  out.set_item(
    "train_rmse",
    report
      .epochs
      .iter()
      .map(|e| e.train_rmse as f64)
      .collect::<Vec<_>>(),
  )?;
  out.set_item(
    "val_rmse",
    report
      .epochs
      .iter()
      .map(|e| e.val_rmse as f64)
      .collect::<Vec<_>>(),
  )?;
  Ok(out)
}

fn to_f32(x: PyReadonlyArray2<'_, f64>) -> ndarray::Array2<f32> {
  x.as_array().mapv(|v| v as f32)
}

macro_rules! py_surrogate {
  ($py_name:ident, $inner:ty, $name_str:literal) => {
    #[pyclass(name = $name_str, unsendable)]
    pub struct $py_name {
      inner: $inner,
    }

    #[pymethods]
    impl $py_name {
      /// A fresh network on the best available device; `seed` fixes the initial weights (the split
      /// and shuffle seed is `train`'s), `hidden_dim` widens the hidden layers (the paper's is 30).
      #[new]
      #[pyo3(signature = (hidden_dim=None, seed=42))]
      fn new(hidden_dim: Option<usize>, seed: u64) -> PyResult<Self> {
        stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
          let device = crate::device::best_available().map_err(err)?;
          let seed = Deterministic::new(seed);
          let inner = match hidden_dim {
            Some(h) => <$inner>::with_hidden(&device, h, &seed),
            None => <$inner>::new(&device, &seed),
          }
          .map_err(err)?;
          Ok(Self { inner })
        })?
      }

      /// Trains on `(params, surfaces)` rows; returns the per-epoch RMSE
      /// history as a dict.
      #[pyo3(signature = (params, surfaces, epochs=200, batch_size=32, learning_rate=1e-3, test_ratio=0.15, seed=42))]
      #[allow(clippy::too_many_arguments)]
      fn train<'py>(
        &mut self,
        py: Python<'py>,
        params: PyReadonlyArray2<'py, f64>,
        surfaces: PyReadonlyArray2<'py, f64>,
        epochs: usize,
        batch_size: usize,
        learning_rate: f64,
        test_ratio: f64,
        seed: u64,
      ) -> PyResult<Bound<'py, PyDict>> {
        let (p, s) = (to_f32(params), to_f32(surfaces));
        let cfg = TrainConfig::default()
          .with_test_ratio(test_ratio as f32)
          .with_batch_size(batch_size)
          .with_epochs(epochs)
          .with_learning_rate(learning_rate)
          .with_random_seed(Deterministic::new(seed))
          .with_shuffle(true);
        let report = self.inner.train(&p, &s, &cfg).map_err(err)?;
        report_dict(py, &report)
      }

      /// Implied-vol surface at `params`, flat and maturity-major on the model's grid
      /// (`strikes` x `maturities`).
      fn predict_surface<'py>(&self, py: Python<'py>, params: Vec<f64>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let p: Vec<f32> = params.iter().map(|&v| v as f32).collect();
        let out = SurrogateModel::nn(&self.inner).predict_surface(&p).map_err(err)?;
        Ok(ndarray::Array1::from_vec(out.into_iter().map(|v| v as f64).collect()).into_pyarray(py))
      }

      /// Surface and its Jacobian (grid × params) at `params`.
      fn predict_surface_with_jacobian<'py>(
        &self,
        py: Python<'py>,
        params: Vec<f64>,
      ) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let p: Vec<f32> = params.iter().map(|&v| v as f32).collect();
        let (surface, jacobian) = SurrogateModel::nn(&self.inner).predict_surface_with_jacobian(&p).map_err(err)?;
        Ok((
          ndarray::Array1::from_vec(surface.into_iter().map(|v| v as f64).collect()).into_pyarray(py),
          jacobian.mapv(|v| v as f64).into_pyarray(py),
        ))
      }

      fn save(&self, dir: &str) -> PyResult<()> {
        self.inner.save(dir).map_err(err)
      }

      #[staticmethod]
      fn load(dir: &str) -> PyResult<Self> {
        let device = crate::device::best_available().map_err(err)?;
        Ok(Self {
          inner: <$inner>::load(dir, &device).map_err(err)?,
        })
      }

      #[getter]
      fn param_lb(&self) -> Vec<f64> {
        SurrogateModel::nn(&self.inner).spec().param_lb.iter().map(|&v| v as f64).collect()
      }

      #[getter]
      fn param_ub(&self) -> Vec<f64> {
        SurrogateModel::nn(&self.inner).spec().param_ub.iter().map(|&v| v as f64).collect()
      }

      #[getter]
      fn strikes(&self) -> Vec<f64> {
        SurrogateModel::nn(&self.inner).spec().strikes.clone()
      }

      #[getter]
      fn maturities(&self) -> Vec<f64> {
        SurrogateModel::nn(&self.inner).spec().maturities.clone()
      }

      #[getter]
      fn input_dim(&self) -> usize {
        SurrogateModel::nn(&self.inner).spec().input_dim()
      }

      #[getter]
      fn output_dim(&self) -> usize {
        SurrogateModel::nn(&self.inner).spec().output_dim()
      }
    }
  };
}

py_surrogate!(PyHestonNn, crate::volatility::heston::HestonNn, "HestonNn");
py_surrogate!(
  PyRBergomiNn,
  crate::volatility::rbergomi::RBergomiNn,
  "RBergomiNn"
);
py_surrogate!(
  PyOneFactorNn,
  crate::volatility::one_factor::OneFactorNn,
  "OneFactorNn"
);

fn result_dict<'py>(
  py: Python<'py>,
  fit: &SurrogateCalibrationResult,
) -> PyResult<Bound<'py, PyDict>> {
  let out = PyDict::new(py);
  out.set_item("params", fit.params.clone())?;
  out.set_item("rmse", fit.rmse)?;
  out.set_item("max_error", fit.max_error)?;
  out.set_item("converged", fit.converged)?;
  out.set_item("in_bounds", fit.in_bounds)?;
  out.set_item("evaluations", fit.evaluations)?;
  out.set_item("message", fit.message.clone())?;
  Ok(out)
}

/// The market and weights in the network's flat order: as given without axes, else the ascending
/// grid checked against `spec` and reordered, the weights in the grid's row-major layout.
fn network_market(
  spec: &StochVolModelSpec,
  market: PyReadonlyArrayDyn<'_, f64>,
  weights: Option<Vec<f64>>,
  axes: Option<(Vec<f64>, Vec<f64>, f64)>,
) -> PyResult<(Vec<f64>, Option<Vec<f64>>)> {
  let market = market.as_array();
  let Some((strikes, maturities, spot)) = axes else {
    if market.ndim() != 1 {
      return Err(PyValueError::new_err(format!(
        "market has shape {:?}: pass strikes, maturities and spot with a grid",
        market.shape()
      )));
    }
    return Ok((market.iter().copied().collect(), weights));
  };
  let grid = market.into_dimensionality::<Ix2>().map_err(|_| {
    PyValueError::new_err("with strikes, maturities and spot, market is a 2-d grid")
  })?;
  let dim = grid.dim();
  let market = spec
    .network_order(&strikes, &maturities, grid, spot)
    .map_err(err)?;
  let weights = match weights {
    Some(w) => {
      let w = Array2::from_shape_vec(dim, w)
        .map_err(|_| PyValueError::new_err(format!("weights do not fill the {dim:?} grid")))?;
      Some(
        spec
          .network_order(&strikes, &maturities, w.view(), spot)
          .map_err(err)?,
      )
    }
    None => None,
  };
  Ok((market, weights))
}

fn fit_surrogate(
  nn: &StochVolNn,
  market: PyReadonlyArrayDyn<'_, f64>,
  axes: Option<(Vec<f64>, Vec<f64>, f64)>,
  initial: Option<Vec<f64>>,
  weights: Option<Vec<f64>>,
  tolerance: f64,
  patience: usize,
) -> PyResult<SurrogateCalibrationResult> {
  let (market, weights) = network_market(nn.spec(), market, weights, axes)?;
  let mut calibrator = SurrogateCalibrator::new(nn, market).map_err(err)?;
  if let Some(w) = weights {
    calibrator = calibrator.with_weights(w).map_err(err)?;
  }
  let calibrator = calibrator.with_tolerance(tolerance).with_patience(patience);
  calibrator.run(initial).map_err(err)
}

/// Levenberg–Marquardt fit to `market`, flat in the network's order or, given `strikes`,
/// `maturities` and `spot`, the ascending grid `weights` then share; returns the fit as a dict.
#[pyfunction]
#[pyo3(signature = (model, market, initial=None, weights=None, tolerance=1e-10, patience=200, strikes=None, maturities=None, spot=None))]
#[allow(clippy::too_many_arguments)]
pub fn calibrate_surrogate<'py>(
  py: Python<'py>,
  model: &Bound<'py, PyAny>,
  market: PyReadonlyArrayDyn<'py, f64>,
  initial: Option<Vec<f64>>,
  weights: Option<Vec<f64>>,
  tolerance: f64,
  patience: usize,
  strikes: Option<Vec<f64>>,
  maturities: Option<Vec<f64>>,
  spot: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
  let axes = match (strikes, maturities, spot) {
    (None, None, None) => None,
    (Some(strikes), Some(maturities), Some(spot)) => Some((strikes, maturities, spot)),
    _ => {
      return Err(PyValueError::new_err(
        "strikes, maturities and spot are given together or not at all",
      ));
    }
  };
  let fit = if let Ok(m) = model.cast::<PyHestonNn>() {
    let m = m.borrow();
    fit_surrogate(
      SurrogateModel::nn(&m.inner),
      market,
      axes,
      initial,
      weights,
      tolerance,
      patience,
    )
  } else if let Ok(m) = model.cast::<PyRBergomiNn>() {
    let m = m.borrow();
    fit_surrogate(
      SurrogateModel::nn(&m.inner),
      market,
      axes,
      initial,
      weights,
      tolerance,
      patience,
    )
  } else if let Ok(m) = model.cast::<PyOneFactorNn>() {
    let m = m.borrow();
    fit_surrogate(
      SurrogateModel::nn(&m.inner),
      market,
      axes,
      initial,
      weights,
      tolerance,
      patience,
    )
  } else {
    return Err(PyValueError::new_err(
      "model must be a HestonNn, RBergomiNn or OneFactorNn",
    ));
  }?;
  result_dict(py, &fit)
}
