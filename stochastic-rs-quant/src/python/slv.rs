use ndarray::Array1;
use numpy::IntoPyArray;
use numpy::PyArray1;
use numpy::PyArray2;
use numpy::PyArrayLike1;
use numpy::PyArrayLike2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;

use super::PyMcEstimate;
use super::query::detached;
use super::query::model_methods;
use super::results::restore_fit;
use crate::calibration::Calibrated;
use crate::calibration::heston_slv::HestonSlvCalibrator;
use crate::calibration::heston_slv::HestonSlvFit;
use crate::pricing::heston::HestonParams;
use crate::pricing::slv::FokkerPlanckMethod;
use crate::pricing::slv::HestonSlvParams;
use crate::pricing::slv::HestonSlvPricer;
use crate::pricing::slv::LeverageSurface;
use crate::pricing::slv::ParticleMethod;
use crate::traits::CalibrationResult;
use crate::traits::Calibrator;

fn params_tuple(p: &HestonSlvParams) -> (f64, f64, f64, f64, f64, f64) {
  let h = p.heston;
  (h.kappa, h.theta, h.sigma, h.rho, h.v0, p.eta)
}

/// Leverage values over a grid of spot prices and times.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "LeverageSurface",
  from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyLeverageSurface {
  pub inner: LeverageSurface,
}

impl From<LeverageSurface> for PyLeverageSurface {
  fn from(inner: LeverageSurface) -> Self {
    Self { inner }
  }
}

#[pymethods]
impl PyLeverageSurface {
  /// `values[j, i] = L(spots[i], times[j])`, both axes strictly ascending.
  #[new]
  fn new(
    spots: PyArrayLike1<'_, f64, numpy::AllowTypeChange>,
    times: PyArrayLike1<'_, f64, numpy::AllowTypeChange>,
    values: PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let spots = spots.as_array().to_owned();
      let times = times.as_array().to_owned();
      let values = values.as_array().to_owned();
      if spots.is_empty() || times.is_empty() {
        return Err(PyValueError::new_err("spots and times must not be empty"));
      }
      if spots
        .iter()
        .chain(times.iter())
        .chain(values.iter())
        .any(|x| !x.is_finite())
      {
        return Err(PyValueError::new_err(
          "spots, times and values must be finite",
        ));
      }
      if spots.windows(2).into_iter().any(|w| w[0] >= w[1])
        || times.windows(2).into_iter().any(|w| w[0] >= w[1])
      {
        return Err(PyValueError::new_err(
          "spots and times must be strictly ascending",
        ));
      }
      if values.dim() != (times.len(), spots.len()) {
        return Err(PyValueError::new_err(format!(
          "values must have shape (times, spots) = ({}, {}), got {:?}",
          times.len(),
          spots.len(),
          values.dim()
        )));
      }
      Ok(Self::from(LeverageSurface::new(spots, times, values)))
    })?
  }

  /// `L(s, t)` by bilinear interpolation, the nearest edge held flat outside
  /// the grid.
  fn interpolate(&self, s: f64, t: f64) -> f64 {
    self.inner.interpolate(s, t)
  }

  /// Whether `(s, tau)` lies inside the calibrated box.
  fn covers(&self, s: f64, tau: f64) -> bool {
    self.inner.covers(s, tau)
  }

  fn spot_range(&self) -> (f64, f64) {
    self.inner.spot_range()
  }

  fn horizon(&self) -> f64 {
    self.inner.horizon()
  }

  #[getter]
  fn spots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    self.inner.spots().clone().into_pyarray(py)
  }

  #[getter]
  fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    self.inner.times().clone().into_pyarray(py)
  }

  /// Shape `(times, spots)`.
  #[getter]
  fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
    self.inner.values().clone().into_pyarray(py)
  }
}

/// Monte Carlo valuation with Heston variance and a leverage surface.
#[pyclass(dict, module = "stochastic_rs", name = "HestonSlvPricer")]
pub struct PyHestonSlvPricer {
  inner: HestonSlvPricer<Deterministic>,
}

model_methods!(PyHestonSlvPricer, {
  fn _sampling_options(&self) -> (usize, usize, u64) {
    (
      self.inner.n_paths,
      self.inner.steps_per_year,
      self.inner.seed.current(),
    )
  }

  /// Monte Carlo Heston SLV pricer under `leverage`; with the calibration's `r` and `q` any other
  /// query rate raises, and without them (a hand-built surface) none does.
  #[new]
  #[pyo3(signature = (kappa, theta, sigma, rho, v0, eta, leverage, r=None, q=None, n_paths=100_000, steps_per_year=200, seed=42))]
  fn new(
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    v0: f64,
    eta: f64,
    leverage: PyLeverageSurface,
    r: Option<f64>,
    q: Option<f64>,
    n_paths: usize,
    steps_per_year: usize,
    seed: u64,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      if [kappa, theta, sigma, v0]
        .iter()
        .any(|p| !(p.is_finite() && *p >= 0.0))
      {
        return Err(PyValueError::new_err(
          "kappa, theta, sigma and v0 must be finite and non-negative",
        ));
      }
      if !(0.0..=1.0).contains(&eta) {
        return Err(PyValueError::new_err("eta must lie in [0, 1]"));
      }
      if !(-1.0..=1.0).contains(&rho) {
        return Err(PyValueError::new_err("rho must lie in [-1, 1]"));
      }
      if n_paths == 0 || steps_per_year == 0 {
        return Err(PyValueError::new_err(
          "n_paths and steps_per_year must be positive",
        ));
      }
      let params = HestonSlvParams::new(
        HestonParams::from_array([v0, kappa, theta, sigma, rho]),
        eta,
      );
      let inner = match (r, q) {
        (Some(r), Some(q)) => HestonSlvPricer::new(params, leverage.inner, r, q),
        (None, None) => HestonSlvPricer::unanchored(params, leverage.inner),
        _ => {
          return Err(PyValueError::new_err(
            "pass both r and q to anchor the pricer to the calibration rates, or neither",
          ));
        }
      };
      Ok(Self {
        inner: inner
          .with_paths(n_paths)
          .with_steps_per_year(steps_per_year)
          .with_seed(Deterministic::new(seed)),
      })
    })?
  }

  /// The call price with its Monte Carlo error bar.
  #[pyo3(signature = (s, k, r, q, tau))]
  fn price_call_estimate(
    &self,
    py: Python<'_>,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<PyMcEstimate> {
    detached(py, || {
      self.inner.price_call_estimate(s, k, r, q, tau).into()
    })
  }

  /// `(kappa, theta, sigma, rho, v0, eta)`.
  #[getter]
  fn params(&self) -> (f64, f64, f64, f64, f64, f64) {
    params_tuple(&self.inner.params)
  }

  #[getter]
  fn leverage(&self) -> PyLeverageSurface {
    PyLeverageSurface {
      inner: self.inner.leverage.clone(),
    }
  }

  /// The `(r, q)` the surface was calibrated at, `None` when unanchored.
  #[getter]
  fn calibration_rates(&self) -> Option<(f64, f64)> {
    self.inner.calibration_rates
  }
});

/// Fitted leverage surface, underlying Heston parameters and repricing diagnostics.
#[pyclass(dict, module = "stochastic_rs", name = "HestonSlvCalibrationResult")]
pub struct PyHestonSlvCalibrationResult {
  inner: Calibrated<HestonSlvFit, Option<Calibrated<HestonParams>>>,
}

#[pymethods]
impl PyHestonSlvCalibrationResult {
  #[staticmethod]
  fn _from_snapshot(
    params: (f64, f64, f64, f64, f64, f64),
    leverage: PyLeverageSurface,
    heston: Option<(f64, f64, f64, f64, f64, bool, f64)>,
    rmse: f64,
    max_error: Option<f64>,
    converged: bool,
    rates: (f64, f64),
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      let (kappa, theta, sigma, rho, v0, eta) = params;
      let params = HestonSlvParams::new(
        HestonParams::from_array([v0, kappa, theta, sigma, rho]),
        eta,
      );
      let surface = HestonSlvFit::new(params, leverage.inner, rates.0, rates.1);
      let diagnostics = heston.map(|(v0, kappa, theta, sigma, rho, ok, error)| {
        let parameters = HestonParams::from_array([v0, kappa, theta, sigma, rho]);
        restore_fit(parameters, (error, ok, None, None, None))
      });
      let fit = restore_fit(surface, (rmse, converged, None, None, max_error));
      Self {
        inner: fit.with_diagnostics(diagnostics),
      }
    })
  }

  /// `(kappa, theta, sigma, rho, v0, eta)`.
  fn params(&self) -> (f64, f64, f64, f64, f64, f64) {
    params_tuple(&self.inner.params.params)
  }

  fn leverage(&self) -> PyLeverageSurface {
    PyLeverageSurface {
      inner: self.inner.params.leverage.clone(),
    }
  }

  /// The Heston fit behind the parameters, `(v0, kappa, theta, sigma, rho, converged, rmse)`, or
  /// `None` when they were pinned.
  fn heston(&self) -> Option<(f64, f64, f64, f64, f64, bool, f64)> {
    self.inner.diagnostics.as_ref().map(|fit| {
      let p = &fit.params;
      (
        p.v0,
        p.kappa,
        p.theta,
        p.sigma,
        p.rho,
        fit.converged,
        fit.rmse(),
      )
    })
  }

  #[getter]
  fn rmse(&self) -> f64 {
    self.inner.rmse()
  }

  #[getter]
  fn max_error(&self) -> Option<f64> {
    self.inner.max_error
  }

  #[getter]
  fn converged(&self) -> bool {
    self.inner.converged
  }

  /// The rates the leverage is anchored to.
  #[getter]
  fn rates(&self) -> (f64, f64) {
    (self.inner.params.r, self.inner.params.q)
  }

  /// The Monte Carlo pricer of the calibrated model, anchored to the
  /// calibration rates.
  #[pyo3(signature = (n_paths=100_000, steps_per_year=200, seed=42))]
  fn to_model(
    &self,
    n_paths: usize,
    steps_per_year: usize,
    seed: u64,
  ) -> PyResult<PyHestonSlvPricer> {
    stochastic_rs_distributions::python::value_error_on_panic(|| PyHestonSlvPricer {
      inner: crate::traits::ToModel::to_model(&self.inner)
        .with_paths(n_paths)
        .with_steps_per_year(steps_per_year)
        .with_seed(Deterministic::new(seed)),
    })
  }
}

/// `method` is `"particle"` (tuned by `n_particles`, `seed`, `bandwidth_*`) or `"fokker_planck"`
/// (by `log_spot_nodes`, `variance_nodes`, `inner_iterations`); `steps_per_year` tunes both.
#[pyclass(dict, module = "stochastic_rs", name = "HestonSlvCalibrator")]
pub struct PyHestonSlvCalibrator {
  inner: HestonSlvCalibrator<Deterministic>,
  heston_start: Option<HestonParams>,
}

impl PyHestonSlvCalibrator {
  /// `heston_initial_guess` as a start; `calibrate` reads its Heston part only.
  fn start(&self) -> Option<HestonSlvFit> {
    let c = &self.inner;
    self.heston_start.map(|heston| HestonSlvFit {
      params: HestonSlvParams::new(heston, c.eta),
      leverage: LeverageSurface::new(
        Array1::from_elem(1, c.s()),
        Array1::from_elem(1, 1.0),
        ndarray::Array2::ones((1, 1)),
      ),
      r: c.r(),
      q: c.q(),
    })
  }
}

#[pymethods]
impl PyHestonSlvCalibrator {
  /// `calls[j, i]`: present call at `maturities[j]`, `strikes[i]`; `local_vol` replaces Dupire's;
  /// `heston` pins and `heston_initial_guess` seeds Heston's `(v0, kappa, theta, sigma, rho)`.
  #[new]
  #[pyo3(signature = (s, r, q, strikes, maturities, calls, eta=1.0, heston=None, heston_initial_guess=None, local_vol=None, dupire_eps=1e-6, method="particle", n_particles=100_000, steps_per_year=200, seed=42, bandwidth_factor=1.5, bandwidth_t_min=0.25, log_spot_nodes=201, variance_nodes=100, inner_iterations=2))]
  fn new(
    s: f64,
    r: f64,
    q: f64,
    strikes: Vec<f64>,
    maturities: Vec<f64>,
    calls: PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    eta: f64,
    heston: Option<(f64, f64, f64, f64, f64)>,
    heston_initial_guess: Option<(f64, f64, f64, f64, f64)>,
    local_vol: Option<PyArrayLike2<'_, f64, numpy::AllowTypeChange>>,
    dupire_eps: f64,
    method: &str,
    n_particles: usize,
    steps_per_year: usize,
    seed: u64,
    bandwidth_factor: f64,
    bandwidth_t_min: f64,
    log_spot_nodes: usize,
    variance_nodes: usize,
    inner_iterations: usize,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let heston_params = |(v0, kappa, theta, sigma, rho): (f64, f64, f64, f64, f64)| {
        HestonParams::from_array([v0, kappa, theta, sigma, rho])
      };
      let calls = calls.as_array().to_owned();
      let particle = ParticleMethod::default()
        .with_particles(n_particles)
        .with_steps_per_year(steps_per_year)
        .with_seed(Deterministic::new(seed))
        .with_bandwidth_factor(bandwidth_factor)
        .with_bandwidth_t_min(bandwidth_t_min);
      let mut inner = HestonSlvCalibrator::new(s, r, q, strikes, maturities, calls)
        .with_mixing(eta)
        .with_dupire_eps(dupire_eps)
        .with_particle_method(particle);
      inner = match method.to_ascii_lowercase().as_str() {
        "particle" => inner,
        "fokker_planck" | "fokker-planck" | "pde" => inner.with_fokker_planck(
          FokkerPlanckMethod::default()
            .with_nodes(log_spot_nodes, variance_nodes)
            .with_steps_per_year(steps_per_year)
            .with_inner_iterations(inner_iterations),
        ),
        other => {
          return Err(PyValueError::new_err(format!(
            "method must be 'particle' or 'fokker_planck', got '{other}'"
          )));
        }
      };
      if let Some(pinned) = heston {
        inner = inner.with_heston_params(heston_params(pinned));
      }
      if let Some(lv) = local_vol {
        let lv = lv.as_array().to_owned();
        inner = inner.with_local_vol(lv);
      }
      let heston_start = heston_initial_guess.map(heston_params);
      Ok(Self {
        inner,
        heston_start,
      })
    })?
  }

  fn calibrate(&self, py: Python<'_>) -> PyResult<PyHestonSlvCalibrationResult> {
    let inner = detached(py, || self.inner.calibrate(self.start()))?
      .map_err(|e| PyValueError::new_err(format!("Heston SLV calibration failed: {e}")))?;
    Ok(PyHestonSlvCalibrationResult { inner })
  }

  /// Calibrate and return the pricer of the calibrated model.
  #[pyo3(signature = (n_paths=100_000, steps_per_year=200, seed=42))]
  fn calibrate_to_model(
    &self,
    py: Python<'_>,
    n_paths: usize,
    steps_per_year: usize,
    seed: u64,
  ) -> PyResult<PyHestonSlvPricer> {
    self.calibrate(py)?.to_model(n_paths, steps_per_year, seed)
  }

  /// The strikes of the input grid.
  #[getter]
  fn strikes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    Array1::from_vec(self.inner.strikes.clone()).into_pyarray(py)
  }

  /// The maturities of the input grid.
  #[getter]
  fn maturities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    Array1::from_vec(self.inner.maturities.clone()).into_pyarray(py)
  }
}
