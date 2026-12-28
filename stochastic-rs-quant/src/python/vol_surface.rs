use pyo3::prelude::*;

use super::pricing_fourier::PyBatesFourier;
use super::pricing_fourier::PyHestonFourier;
use super::query::detached;
use super::results::FitDiagnostics;
use super::results::restore_fit;

/// Raw SVI parameters for a total variance smile at one maturity.
#[pyclass(dict, module = "stochastic_rs", name = "SviRawParams")]
pub struct PySviRawParams {
  inner: crate::vol_surface::svi::SviRawParams<f64>,
}

#[pymethods]
impl PySviRawParams {
  #[new]
  fn new(a: f64, b: f64, rho: f64, m: f64, sigma: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::vol_surface::svi::SviRawParams::new(a, b, rho, m, sigma),
    })
  }

  fn total_variance(&self, k: f64) -> f64 {
    self.inner.total_variance(k)
  }

  fn implied_vol(&self, k: f64, tau: f64) -> f64 {
    self.inner.implied_vol(k, tau)
  }

  fn min_variance(&self) -> f64 {
    self.inner.min_variance()
  }

  fn is_admissible(&self) -> bool {
    self.inner.is_admissible()
  }
}

/// Surface SVI parameters for total implied variance across maturities.
#[pyclass(dict, module = "stochastic_rs", name = "SsviParams")]
pub struct PySsviParams {
  inner: crate::vol_surface::ssvi::SsviParams<f64>,
}

#[pymethods]
impl PySsviParams {
  #[new]
  fn new(rho: f64, eta: f64, gamma_: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::vol_surface::ssvi::SsviParams::new(rho, eta, gamma_),
    })
  }

  fn total_variance(&self, k: f64, theta: f64) -> f64 {
    self.inner.total_variance(k, theta)
  }

  fn implied_vol(&self, k: f64, theta: f64, tau: f64) -> f64 {
    self.inner.implied_vol(k, theta, tau)
  }

  fn satisfies_no_butterfly_condition(&self) -> bool {
    self.inner.satisfies_no_butterfly_condition()
  }
}

/// Implied vol surface — built from a `(N_T, N_K)` price grid via FFT
/// inversion.
#[pyclass(dict, module = "stochastic_rs", name = "ImpliedVolSurface")]
pub struct PyImpliedVolSurface {
  inner: crate::vol_surface::implied::ImpliedVolSurface,
}

#[pymethods]
impl PyImpliedVolSurface {
  fn _forwards(&self) -> Vec<f64> {
    self.inner.forwards().to_vec()
  }

  #[staticmethod]
  fn _from_snapshot(
    strikes: Vec<f64>,
    maturities: Vec<f64>,
    _forwards: Vec<f64>,
    ivs: numpy::PyReadonlyArray2<'_, f64>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::vol_surface::implied::ImpliedVolSurface::from_iv_grid(
        strikes,
        maturities,
        _forwards,
        ivs.as_array().to_owned(),
      ),
    })
  }

  /// Heston Fourier model and grid by Carr-Madan FFT; `ValueError` unless both axes strictly
  /// ascend.
  #[staticmethod]
  fn from_heston(
    py: Python<'_>,
    model: &PyHestonFourier,
    s: f64,
    r: f64,
    q: f64,
    strikes: Vec<f64>,
    maturities: Vec<f64>,
  ) -> pyo3::PyResult<Self> {
    detached(py, || Self {
      inner: crate::vol_surface::model_surface::fourier_model_surface_fft(
        &model.inner,
        s,
        r,
        q,
        &strikes,
        &maturities,
      ),
    })
  }

  /// Bates Fourier model and grid by Carr-Madan FFT; `ValueError` unless both axes strictly ascend.
  #[staticmethod]
  fn from_bates(
    py: Python<'_>,
    model: &PyBatesFourier,
    s: f64,
    r: f64,
    q: f64,
    strikes: Vec<f64>,
    maturities: Vec<f64>,
  ) -> pyo3::PyResult<Self> {
    detached(py, || Self {
      inner: crate::vol_surface::model_surface::fourier_model_surface_fft(
        &model.inner,
        s,
        r,
        q,
        &strikes,
        &maturities,
      ),
    })
  }

  fn strikes(&self) -> Vec<f64> {
    self.inner.strikes().to_vec()
  }

  fn maturities(&self) -> Vec<f64> {
    self.inner.maturities().to_vec()
  }

  /// Returns the IV grid as a flattened `(N_T, N_K)` row-major numpy array.
  fn ivs<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.ivs().clone().into_pyarray(py)
  }
}

/// Standalone SVI single-slice calibrator (least-squares fit of a single
/// `SviRawParams` to a `(log_moneyness, total_variance)` slice).
#[pyclass(dict, module = "stochastic_rs", name = "SviCalibrator")]
pub struct PySviCalibrator {
  fit: crate::calibration::Calibrated<crate::vol_surface::svi::SviRawParams<f64>>,
}

#[pymethods]
impl PySviCalibrator {
  fn _diagnostics(&self) -> FitDiagnostics {
    (
      self.rmse(),
      self.converged(),
      self.fit.iterations,
      self.message(),
      self.fit.max_error,
    )
  }

  #[staticmethod]
  fn _from_snapshot(params: (f64, f64, f64, f64, f64), _diagnostics: FitDiagnostics) -> Self {
    let (a, b, rho, m, sigma) = params;
    let params = crate::vol_surface::svi::SviRawParams::new(a, b, rho, m, sigma);
    Self {
      fit: restore_fit(params, _diagnostics),
    }
  }

  #[new]
  fn new(
    py: Python<'_>,
    log_moneyness: Vec<f64>,
    total_variance: Vec<f64>,
  ) -> pyo3::PyResult<Self> {
    detached(py, || Self {
      fit: crate::vol_surface::svi::calibrate_svi(&log_moneyness, &total_variance, None),
    })
  }

  /// Return the fitted parameters and diagnostics without running the fit again.
  fn calibrate(&self) -> super::PySviCalibrationResult {
    let p = &self.fit.params;
    super::PySviCalibrationResult::from_fit(&self.fit, p.a, p.b, p.rho, p.m, p.sigma)
  }

  /// `(a, b, rho, m, sigma)`.
  fn params(&self) -> (f64, f64, f64, f64, f64) {
    let p = &self.fit.params;
    (p.a, p.b, p.rho, p.m, p.sigma)
  }

  /// The Levenberg–Marquardt stop's verdict, `False` too where the projection moved a parameter.
  fn converged(&self) -> bool {
    self.fit.converged
  }

  fn message(&self) -> Option<String> {
    self.fit.message.clone()
  }

  /// Root mean square error in total variance.
  fn rmse(&self) -> f64 {
    crate::traits::CalibrationResult::rmse(&self.fit)
  }

  fn implied_vol(&self, k: f64, tau: f64) -> f64 {
    self.fit.params.implied_vol(k, tau)
  }

  fn total_variance(&self, k: f64) -> f64 {
    self.fit.params.total_variance(k)
  }
}

/// Standalone SSVI joint multi-slice calibrator.
#[pyclass(dict, module = "stochastic_rs", name = "SsviCalibrator")]
pub struct PySsviCalibrator {
  fit: crate::calibration::Calibrated<crate::vol_surface::ssvi::SsviParams<f64>>,
}

#[pymethods]
impl PySsviCalibrator {
  fn _diagnostics(&self) -> FitDiagnostics {
    (
      self.rmse(),
      self.converged(),
      self.fit.iterations,
      self.message(),
      self.fit.max_error,
    )
  }

  #[staticmethod]
  fn _from_snapshot(params: (f64, f64, f64), _diagnostics: FitDiagnostics) -> Self {
    let (rho, eta, gamma) = params;
    let params = crate::vol_surface::ssvi::SsviParams::new(rho, eta, gamma);
    Self {
      fit: restore_fit(params, _diagnostics),
    }
  }

  /// `slices`: list of `(log_moneyness, total_variance, theta_atm)` triplets.
  #[new]
  fn new(py: Python<'_>, slices: Vec<(Vec<f64>, Vec<f64>, f64)>) -> pyo3::PyResult<Self> {
    let slices = slices
      .into_iter()
      .map(|(ks, ws, theta)| crate::vol_surface::ssvi::SsviSlice::new(ks, ws, theta))
      .collect::<Vec<_>>();
    let fit = detached(py, || {
      crate::vol_surface::ssvi::calibrate_ssvi(&slices, None)
    })?
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(Self { fit })
  }

  /// Return the fitted parameters and diagnostics without running the fit again.
  fn calibrate(&self) -> super::PySsviCalibrationResult {
    let p = &self.fit.params;
    super::PySsviCalibrationResult::from_fit(&self.fit, p.rho, p.eta, p.gamma)
  }

  /// `(rho, eta, gamma)`.
  fn params(&self) -> (f64, f64, f64) {
    let p = &self.fit.params;
    (p.rho, p.eta, p.gamma)
  }

  /// The Levenberg–Marquardt stop's verdict, `False` too where the projection moved a parameter.
  fn converged(&self) -> bool {
    self.fit.converged
  }

  fn message(&self) -> Option<String> {
    self.fit.message.clone()
  }

  /// Root mean square error in total variance over every slice.
  fn rmse(&self) -> f64 {
    crate::traits::CalibrationResult::rmse(&self.fit)
  }

  fn implied_vol(&self, k: f64, theta: f64, tau: f64) -> f64 {
    self.fit.params.implied_vol(k, theta, tau)
  }
}

/// Extended SSVI: `(θ, ρ, ψ)` slices calibrated forward within the butterfly and calendar bounds,
/// linear in `(θ, ψ, ρψ)` between maturities.
#[pyclass(dict, module = "stochastic_rs", name = "EssviSurface")]
pub struct PyEssviSurface {
  inner: crate::vol_surface::essvi::EssviSurface<f64>,
}

#[pymethods]
impl PyEssviSurface {
  #[staticmethod]
  fn _from_snapshot(slices: Vec<(f64, f64, f64, f64)>) -> PyResult<Self> {
    use crate::vol_surface::essvi::EssviSlice;
    use crate::vol_surface::essvi::EssviSurface;
    let slices = slices
      .into_iter()
      .map(|(t, theta, rho, psi)| EssviSlice::new(t, theta, rho, psi))
      .collect();
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: EssviSurface::new(slices),
    })
  }

  /// `slices`: one `(log_moneyness, total_variance, theta_atm)` triplet per
  /// maturity, in ascending maturity order.
  #[staticmethod]
  fn calibrate(
    py: Python<'_>,
    maturities: Vec<f64>,
    slices: Vec<(Vec<f64>, Vec<f64>, f64)>,
  ) -> PyResult<Self> {
    let inner_slices: Vec<crate::vol_surface::ssvi::SsviSlice<f64>> = slices
      .into_iter()
      .map(
        |(log_moneyness, total_variance, theta)| crate::vol_surface::ssvi::SsviSlice {
          log_moneyness,
          total_variance,
          theta,
        },
      )
      .collect();
    Ok(Self {
      inner: detached(py, || {
        crate::vol_surface::essvi::try_calibrate_essvi(&inner_slices, &maturities)
      })?
      .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
    })
  }

  /// `(maturity, theta, rho, psi)` per calibrated slice.
  fn slices(&self) -> Vec<(f64, f64, f64, f64)> {
    self
      .inner
      .slices
      .iter()
      .map(|s| (s.maturity, s.theta, s.rho, s.psi))
      .collect()
  }

  fn total_variance(&self, k: f64, tau: f64) -> f64 {
    self.inner.total_variance(k, tau)
  }

  fn implied_vol(&self, k: f64, tau: f64) -> f64 {
    self.inner.implied_vol(k, tau)
  }

  fn is_butterfly_free(&self) -> bool {
    self.inner.is_butterfly_free()
  }

  fn is_calendar_spread_free(&self) -> bool {
    self.inner.is_calendar_spread_free()
  }
}
