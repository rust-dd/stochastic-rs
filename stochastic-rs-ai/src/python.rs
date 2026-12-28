//! Python surface of the surrogates and their calibration, in `--features ai` builds only: the
//! published wheels leave candle out.

use ndarray::Array2;
use ndarray::Ix2;
use numpy::AllowTypeChange;
use numpy::IntoPyArray;
use numpy::PyArrayLike2;
use numpy::PyArrayLikeDyn;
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

fn to_f32(x: PyArrayLike2<'_, f64, AllowTypeChange>) -> ndarray::Array2<f32> {
  let values = x.as_array();
  if values.is_empty() {
    return Array2::zeros(values.dim());
  }
  values.mapv(|v| v as f32)
}

fn compute<T: Send>(py: Python<'_>, f: impl FnOnce() -> PyResult<T> + Send) -> PyResult<T> {
  py.detach(|| stochastic_rs_distributions::python::value_error_on_panic(f))?
}

macro_rules! py_surrogate {
  ($py_name:ident, $inner:ty, $name_str:literal) => {
    #[doc = concat!($name_str, " neural surrogate for predicting and calibrating volatility surfaces.")]
    #[pyclass(name = $name_str, module = "stochastic_rs", dict)]
    pub struct $py_name {
      inner: $inner,
    }

    #[pymethods]
    impl $py_name {
      /// A fresh network on the best available device; `seed` fixes the initial weights (the split
      /// and shuffle seed is `train`'s), `hidden_dim` widens the hidden layers (the paper's is 30).
      #[new]
      #[pyo3(signature = (hidden_dim=None, seed=42))]
      fn new(py: Python<'_>, hidden_dim: Option<usize>, seed: u64) -> PyResult<Self> {
        compute(py, || {
          let device = crate::device::best_available().map_err(err)?;
          let seed = Deterministic::new(seed);
          let inner = match hidden_dim {
            Some(h) => <$inner>::with_hidden(&device, h, &seed),
            None => <$inner>::new(&device, &seed),
          }
          .map_err(err)?;
          Ok(Self { inner })
        })
      }

      /// Returns per-epoch RMSE. The device data budget (default 64 MiB) excludes weights and
      /// activations. One batch must fit. A failed fit leaves the model unchanged.
      #[pyo3(signature = (params, surfaces, epochs=200, batch_size=32, learning_rate=1e-3, test_ratio=0.15, seed=42, *, device_data_budget_bytes=None))]
      #[allow(clippy::too_many_arguments)]
      fn train<'py>(
        &mut self,
        py: Python<'py>,
        params: PyArrayLike2<'py, f64, AllowTypeChange>,
        surfaces: PyArrayLike2<'py, f64, AllowTypeChange>,
        epochs: usize,
        batch_size: usize,
        learning_rate: f64,
        test_ratio: f64,
        seed: u64,
        device_data_budget_bytes: Option<usize>,
      ) -> PyResult<Bound<'py, PyDict>> {
        if !(0.0..1.0).contains(&test_ratio) {
          return Err(PyValueError::new_err("test_ratio must be in [0,1)"));
        }
        let (p, s) = (to_f32(params), to_f32(surfaces));
        let report = compute(py, || {
          let mut cfg = TrainConfig::default()
            .with_test_ratio(test_ratio as f32)
            .with_batch_size(batch_size)
            .with_epochs(epochs)
            .with_learning_rate(learning_rate)
            .with_random_seed(Deterministic::new(seed));
          if let Some(bytes) = device_data_budget_bytes {
            cfg = cfg.with_device_data_budget_bytes(bytes);
          }
          self.inner.train(&p, &s, &cfg).map_err(err)
        })?;
        report_dict(py, &report)
      }

      /// Implied-vol surface at `params`, flat and maturity-major on the model's grid
      /// (`strikes` x `maturities`).
      fn predict_surface<'py>(&self, py: Python<'py>, params: Vec<f64>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let p: Vec<f32> = params.iter().map(|&v| v as f32).collect();
        let out = compute(py, || SurrogateModel::nn(&self.inner).predict_surface(&p).map_err(err))?;
        Ok(ndarray::Array1::from_vec(out.into_iter().map(|v| v as f64).collect()).into_pyarray(py))
      }

      /// Each parameter row yields one flat surface in the same grid order as predict_surface.
      fn predict_surfaces<'py>(
        &self,
        py: Python<'py>,
        params: PyArrayLike2<'py, f64, AllowTypeChange>,
      ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let params = to_f32(params);
        let surfaces = compute(py, || {
          self.inner.predict_surfaces(&params).map(|rows| rows.mapv(f64::from)).map_err(err)
        })?;
        Ok(surfaces.into_pyarray(py))
      }

      /// Surface and its Jacobian (grid × params) at `params`.
      fn predict_surface_with_jacobian<'py>(
        &self,
        py: Python<'py>,
        params: Vec<f64>,
      ) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let p: Vec<f32> = params.iter().map(|&v| v as f32).collect();
        let (surface, jacobian) = compute(py, || SurrogateModel::nn(&self.inner).predict_surface_with_jacobian(&p).map_err(err))?;
        Ok((
          ndarray::Array1::from_vec(surface.into_iter().map(|v| v as f64).collect()).into_pyarray(py),
          jacobian.mapv(|v| v as f64).into_pyarray(py),
        ))
      }

      fn save(&self, py: Python<'_>, dir: &str) -> PyResult<()> {
        compute(py, || self.inner.save(dir).map_err(err))
      }

      #[staticmethod]
      fn load(py: Python<'_>, dir: &str) -> PyResult<Self> {
        compute(py, || {
        let device = crate::device::best_available().map_err(err)?;
        Ok(Self {
          inner: <$inner>::load(dir, &device).map_err(err)?,
        })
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

/// Fitted model parameters, quote errors and optimizer diagnostics.
#[pyclass(
  name = "SurrogateCalibrationResult",
  module = "stochastic_rs",
  dict,
  frozen,
  get_all
)]
pub struct PySurrogateCalibrationResult {
  params: Vec<f64>,
  rmse: f64,
  max_error: f64,
  converged: bool,
  in_bounds: bool,
  evaluations: usize,
  message: String,
}

#[pymethods]
impl PySurrogateCalibrationResult {
  #[new]
  fn new(
    params: Vec<f64>,
    rmse: f64,
    max_error: f64,
    converged: bool,
    in_bounds: bool,
    evaluations: usize,
    message: String,
  ) -> Self {
    Self {
      params,
      rmse,
      max_error,
      converged,
      in_bounds,
      evaluations,
      message,
    }
  }

  #[getter]
  fn iterations(&self) -> usize {
    self.evaluations
  }
}

/// The market and weights in the network's flat order: as given without axes, else the ascending
/// grid checked against `spec` and reordered, the weights in the grid's row-major layout.
fn network_market(
  spec: &StochVolModelSpec,
  market: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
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

#[allow(clippy::too_many_arguments)]
fn fit_surrogate(
  py: Python<'_>,
  nn: &StochVolNn,
  market: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
  axes: Option<(Vec<f64>, Vec<f64>, f64)>,
  initial: Option<Vec<f64>>,
  weights: Option<Vec<f64>>,
  tolerance: f64,
  patience: usize,
) -> PyResult<SurrogateCalibrationResult> {
  let (market, weights) = network_market(nn.spec(), market, weights, axes)?;
  compute(py, || {
    let mut calibrator = SurrogateCalibrator::new(nn, market).map_err(err)?;
    if let Some(w) = weights {
      calibrator = calibrator.with_weights(w).map_err(err)?;
    }
    let calibrator = calibrator.with_tolerance(tolerance).with_patience(patience);
    calibrator.run(initial).map_err(err)
  })
}

/// Levenberg–Marquardt fit to `market`, flat in the network's order or, given `strikes`,
/// `maturities` and `spot`, the ascending grid `weights` then share.
#[pyfunction]
#[pyo3(signature = (model, market, initial=None, weights=None, tolerance=1e-10, patience=200, strikes=None, maturities=None, spot=None))]
#[allow(clippy::too_many_arguments)]
pub fn calibrate_surrogate<'py>(
  py: Python<'py>,
  model: &Bound<'py, PyAny>,
  market: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
  initial: Option<Vec<f64>>,
  weights: Option<Vec<f64>>,
  tolerance: f64,
  patience: usize,
  strikes: Option<Vec<f64>>,
  maturities: Option<Vec<f64>>,
  spot: Option<f64>,
) -> PyResult<PySurrogateCalibrationResult> {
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
    let m = m.try_borrow()?;
    fit_surrogate(
      py,
      SurrogateModel::nn(&m.inner),
      market,
      axes,
      initial,
      weights,
      tolerance,
      patience,
    )
  } else if let Ok(m) = model.cast::<PyRBergomiNn>() {
    let m = m.try_borrow()?;
    fit_surrogate(
      py,
      SurrogateModel::nn(&m.inner),
      market,
      axes,
      initial,
      weights,
      tolerance,
      patience,
    )
  } else if let Ok(m) = model.cast::<PyOneFactorNn>() {
    let m = m.try_borrow()?;
    fit_surrogate(
      py,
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
  Ok(PySurrogateCalibrationResult {
    params: fit.params,
    rmse: fit.rmse,
    max_error: fit.max_error,
    converged: fit.converged,
    in_bounds: fit.in_bounds,
    evaluations: fit.evaluations,
    message: fit.message,
  })
}
