use pyo3::prelude::*;

use super::curves::PyDiscountCurve;
use super::survival::survival_input;
use crate::risk::xva;

/// Exposure profile (EPE, ENE and PFE on a date grid) with its adjustments against a discount
/// curve; each `hazard_rate` takes a flat rate or a `SurvivalCurve`.
#[pyclass(dict, module = "stochastic_rs", name = "ExposureProfile")]
pub struct PyExposureProfile {
  inner: xva::ExposureProfile,
}

#[pymethods]
impl PyExposureProfile {
  /// `mtm` is a `(paths, dates)` array of mark-to-market values.
  #[staticmethod]
  #[pyo3(signature = (mtm, times, quantile=0.95))]
  fn from_mtm(
    py: Python<'_>,
    mtm: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    times: Vec<f64>,
    quantile: f64,
  ) -> PyResult<Self> {
    let mtm = mtm.as_array().to_owned();
    Ok(Self {
      inner: super::query::detached(py, || {
        xva::ExposureProfile::try_from_mtm(mtm.view(), times, quantile)
      })?
      .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
    })
  }

  fn times(&self) -> Vec<f64> {
    self.inner.times.clone()
  }

  fn epe(&self) -> Vec<f64> {
    self.inner.epe.clone()
  }

  fn ene(&self) -> Vec<f64> {
    self.inner.ene.clone()
  }

  fn pfe(&self) -> Vec<f64> {
    self.inner.pfe.clone()
  }

  fn peak_epe(&self) -> f64 {
    self.inner.peak_epe()
  }

  fn average_epe(&self) -> f64 {
    self.inner.average_epe()
  }

  /// Unilateral CVA against the counterparty's survival (flat rate or curve).
  fn cva(
    &self,
    py: Python<'_>,
    hazard_rate: &Bound<'_, PyAny>,
    discount: &PyDiscountCurve,
    lgd: f64,
  ) -> PyResult<f64> {
    let hazard_rate = survival_input(hazard_rate)?;
    super::query::detached(py, || {
      xva::cva(&self.inner, &hazard_rate, &discount.inner, lgd)
    })
  }

  /// Unilateral DVA against the bank's own survival (flat rate or curve).
  fn dva(
    &self,
    py: Python<'_>,
    own_hazard_rate: &Bound<'_, PyAny>,
    discount: &PyDiscountCurve,
    lgd_own: f64,
  ) -> PyResult<f64> {
    let own_hazard_rate = survival_input(own_hazard_rate)?;
    super::query::detached(py, || {
      xva::dva(&self.inner, &own_hazard_rate, &discount.inner, lgd_own)
    })
  }

  /// Bilateral CVA: counterparty default weighted by the bank's survival.
  fn bilateral_cva(
    &self,
    py: Python<'_>,
    hazard_rate: &Bound<'_, PyAny>,
    own_hazard_rate: &Bound<'_, PyAny>,
    discount: &PyDiscountCurve,
    lgd: f64,
  ) -> PyResult<f64> {
    let hazard_rate = survival_input(hazard_rate)?;
    let own_hazard_rate = survival_input(own_hazard_rate)?;
    super::query::detached(py, || {
      xva::bilateral_cva(
        &self.inner,
        &hazard_rate,
        &own_hazard_rate,
        &discount.inner,
        lgd,
      )
    })
  }

  /// Symmetric FVA (`FCA − FBA`) for a funding spread.
  fn fva(&self, py: Python<'_>, discount: &PyDiscountCurve, funding_spread: f64) -> PyResult<f64> {
    super::query::detached(py, || {
      xva::fva(&self.inner, &discount.inner, funding_spread)
    })
  }

  fn fca(&self, py: Python<'_>, discount: &PyDiscountCurve, funding_spread: f64) -> PyResult<f64> {
    super::query::detached(py, || {
      xva::fca(&self.inner, &discount.inner, funding_spread)
    })
  }

  fn fba(&self, py: Python<'_>, discount: &PyDiscountCurve, funding_spread: f64) -> PyResult<f64> {
    super::query::detached(py, || {
      xva::fba(&self.inner, &discount.inner, funding_spread)
    })
  }
}

/// Payer swap exposure under Hull–White on a discount curve.
#[pyclass(dict, module = "stochastic_rs", name = "HullWhiteSwapExposure")]
pub struct PyHullWhiteSwapExposure {
  inner: xva::irs::HullWhiteSwapExposure,
  /// No `fixed_rate` was given, so `profile` sets the swap at par on its curve.
  at_par: bool,
}

#[pymethods]
impl PyHullWhiteSwapExposure {
  /// `fixed_rate=None` sets the swap at par on `curve` when `profile` runs.
  #[new]
  #[pyo3(signature = (mean_reversion, sigma, notional, payment_times, accrual=1.0, fixed_rate=None, steps_per_year=52))]
  fn new(
    mean_reversion: f64,
    sigma: f64,
    notional: f64,
    payment_times: Vec<f64>,
    accrual: f64,
    fixed_rate: Option<f64>,
    steps_per_year: usize,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: xva::irs::HullWhiteSwapExposure::new(
        mean_reversion,
        sigma,
        notional,
        fixed_rate.unwrap_or(0.0),
        payment_times,
        accrual,
      )
      .with_steps_per_year(steps_per_year),
      at_par: fixed_rate.is_none(),
    })
  }

  /// Par fixed rate on `curve`.
  fn par_rate(&self, curve: &PyDiscountCurve) -> f64 {
    self.inner.par_rate(&curve.inner)
  }

  /// Exposure profile on the payment dates from `paths` simulated short-rate
  /// paths; a swap built without a fixed rate takes the par rate on `curve`.
  #[pyo3(signature = (curve, paths=10_000, quantile=0.95, seed=None))]
  fn profile(
    &self,
    py: Python<'_>,
    curve: &PyDiscountCurve,
    paths: usize,
    quantile: f64,
    seed: Option<u64>,
  ) -> PyResult<PyExposureProfile> {
    super::query::detached(py, || {
      let mut swap = self.inner.clone();
      if self.at_par {
        swap.fixed_rate = swap.par_rate(&curve.inner);
      }
      let inner = match seed {
        Some(s) => swap.profile(
          &curve.inner,
          paths,
          quantile,
          &stochastic_rs_core::simd_rng::Deterministic::new(s),
        ),
        None => swap.profile(
          &curve.inner,
          paths,
          quantile,
          &stochastic_rs_core::simd_rng::Unseeded,
        ),
      };
      PyExposureProfile { inner }
    })
  }
}
