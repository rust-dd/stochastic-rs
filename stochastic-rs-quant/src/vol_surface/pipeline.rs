//! End-to-end volatility-surface pipeline: market prices, implied vols, SVI per slice, a global
//! SSVI fit, arbitrage checks and local volatility.
//!
//! Reference: Gatheral & Jacquier (2012), arXiv:1204.0646

use ndarray::Array2;
use ndarray::ArrayView2;
use stochastic_rs_distributions::RealExt;

use super::analytics::SmileAnalytics;
use super::implied::ImpliedVolSurface;
use super::model_surface::ModelSurface;
use super::ssvi::SsviSurface;
use super::svi::SviRawParams;
use crate::OptionType;
use crate::calibration::Calibrated;
use crate::traits::ToModel;

/// Result of the full vol-surface pipeline.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VolSurfaceResult {
  /// Implied volatility surface from market data
  pub iv_surface: ImpliedVolSurface,
  /// SVI fit per maturity slice, its Levenberg–Marquardt stop with the parameters
  pub svi_fits: Vec<Calibrated<SviRawParams<f64>>>,
  /// SSVI global surface fit, its stop with the surface
  pub ssvi_fit: Calibrated<SsviSurface<f64>>,
  /// Smile analytics per maturity
  pub analytics: Vec<SmileAnalytics<f64>>,
  /// Butterfly arbitrage check per slice: `(is_free, min_g)`
  pub butterfly_checks: Vec<(bool, f64)>,
  /// Calendar-spread arbitrage: `true` if free
  pub calendar_spread_free: bool,
}

impl VolSurfaceResult {
  /// Invalid observations or a detected violation give `Some(false)`. Otherwise the verdict
  /// is `None` if any grid is empty and `Some(true)` if every slice was checked.
  pub fn is_arbitrage_free(&self) -> Option<bool> {
    if !self.calendar_spread_free
      || self
        .butterfly_checks
        .iter()
        .any(|&(free, g)| !free || g.is_nan() || g < 0.0)
    {
      return Some(false);
    }
    if self.butterfly_checks.is_empty()
      || self
        .butterfly_checks
        .iter()
        .any(|&(_, g)| g == f64::INFINITY)
    {
      return None;
    }
    Some(true)
  }

  /// Compute local volatility surface on a grid from the SSVI fit.
  pub fn local_vol_surface(&self, ks: &[f64], ts: &[f64]) -> Array2<f64> {
    self.ssvi_fit.params.local_vol_surface(ks, ts)
  }
}

/// The IV surface, SVI/SSVI fits, analytics and arbitrage diagnostics of an **undiscounted**
/// `(N_T, N_K)` price grid on ascending axes, one forward per maturity.
pub fn build_surface(
  strikes: Vec<f64>,
  maturities: Vec<f64>,
  forwards: Vec<f64>,
  prices: ArrayView2<f64>,
  option_type: OptionType,
) -> VolSurfaceResult {
  let iv_surface =
    ImpliedVolSurface::from_prices(strikes, maturities, forwards, prices, option_type);

  build_surface_from_iv(&iv_surface)
}

/// The surface of a [`ModelSurface`] at `(s, r, q)` over ascending `strikes` and maturities in
/// years; a Black inversion has no vol for a digital or American `ModelPricer`, hence this bound.
pub fn build_surface_from_model<M: ModelSurface + ?Sized>(
  model: &M,
  s: f64,
  r: f64,
  q: f64,
  strikes: &[f64],
  maturities: &[f64],
) -> VolSurfaceResult {
  let iv_surface = model.vol_surface(s, r, q, strikes, maturities);
  build_surface_from_iv(&iv_surface)
}

/// The volatility surface of a calibration result whose model is a European vanilla call pricer;
/// [`ToModel`] alone also admits a model with no surface, hence the `where` clause.
///
/// ```
/// use stochastic_rs_quant::{OptionQuote, OptionType};
/// use stochastic_rs_quant::calibration::{BsmCalibrator, BsmParams};
/// use stochastic_rs_quant::pricing::bsm::{BsmCoc, BsmPricer};
/// use stochastic_rs_quant::traits::{Calibrator, ModelPricer};
/// use stochastic_rs_quant::vol_surface::build_surface_from_calibration;
///
/// let (s, k, r, tau) = (100.0, 100.0, 0.05, 1.0);
/// let call = BsmPricer::new(0.2, BsmCoc::Bsm1973).price_call(s, k, r, 0.0, tau);
/// let quotes = vec![OptionQuote::new(k, tau, call, OptionType::Call)];
/// let calibrator = BsmCalibrator::new(s, r, 0.0, quotes).with_start(BsmParams::new(0.3));
/// let result = calibrator.calibrate(None).unwrap();
/// let surface = build_surface_from_calibration(&result, s, r, 0.0, &[k], &[tau]);
/// assert_eq!(surface.iv_surface.ivs().dim(), (1, 1));
/// ```
pub fn build_surface_from_calibration<C: ToModel>(
  calibration: &C,
  s: f64,
  r: f64,
  q: f64,
  strikes: &[f64],
  maturities: &[f64],
) -> VolSurfaceResult
where
  C::Model: ModelSurface,
{
  let model = calibration.to_model();
  build_surface_from_model(&model, s, r, q, strikes, maturities)
}

/// Build SVI/SSVI fits and diagnostics from an existing implied vol surface.
pub fn build_surface_from_iv(iv_surface: &ImpliedVolSurface) -> VolSurfaceResult {
  let nt = iv_surface.maturities().len();

  let svi_fits = iv_surface.fit_svi_slices();
  let ssvi_fit = iv_surface.fit_ssvi(None);
  let ssvi_surface = &ssvi_fit.params;

  let analytics: Vec<SmileAnalytics<f64>> = svi_fits
    .iter()
    .zip(iv_surface.maturities().iter())
    .map(|(svi, &tau)| super::analytics::svi_analytics(&svi.params, tau))
    .collect();

  // The union of the slices' log-moneyness grids, for the per-slice butterfly and the smile-wide
  // calendar check (Gatheral & Jacquier 2014, Theorem 4.2).
  let mut calendar_ks: Vec<f64> = Vec::new();
  let butterfly_checks: Vec<(bool, f64)> = (0..nt)
    .map(|j| {
      // NaN marks a missing quote. A supplied vol must have a usable total variance.
      let ivs = iv_surface.ivs().row(j);
      let variances = iv_surface.total_variance().row(j);
      if ivs
        .iter()
        .zip(variances)
        .any(|(&iv, &w)| !iv.is_nan() && (!w.is_finite() || w <= 0.0))
      {
        return (false, f64::NAN);
      }
      let slice = iv_surface.smile_slice(j);
      let ks = slice.log_moneyness();
      calendar_ks.extend_from_slice(ks);
      super::arbitrage::check_butterfly_ssvi(&ssvi_surface.params, slice.atm_total_variance(), ks)
    })
    .collect();

  // De-dupe & sort calendar k-grid for cheaper / deterministic checking.
  calendar_ks.sort_by(RealExt::nan_last);
  calendar_ks.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

  // An empty smile has a placeholder ATM variance of zero. Compare only observed slices,
  // including the pair on either side of a gap.
  let calendar_spread_free = if !super::arbitrage::valid_maturities(iv_surface.maturities()) {
    false
  } else if butterfly_checks.iter().any(|&(_, g)| g == f64::INFINITY) {
    let (thetas, maturities) = butterfly_checks
      .iter()
      .enumerate()
      .filter(|(_, (_, g))| *g != f64::INFINITY)
      .map(|(i, _)| (ssvi_surface.thetas[i], ssvi_surface.maturities[i]))
      .unzip();
    SsviSurface::new(ssvi_surface.params, thetas, maturities).is_calendar_spread_free(&calendar_ks)
  } else {
    ssvi_surface.is_calendar_spread_free(&calendar_ks)
  };

  VolSurfaceResult {
    iv_surface: iv_surface.clone(),
    svi_fits,
    ssvi_fit,
    analytics,
    butterfly_checks,
    calendar_spread_free,
  }
}

#[cfg(test)]
mod tests;
