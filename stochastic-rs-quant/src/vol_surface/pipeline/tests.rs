use ndarray::Array2;

use super::*;
use crate::traits::Calibrator;

fn make_test_prices() -> (Vec<f64>, Vec<f64>, Vec<f64>, Array2<f64>) {
  use stochastic_rs_distributions::special::norm_cdf;

  let s = 100.0;
  let r = 0.05;

  let strikes = vec![85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
  let maturities = vec![0.25, 0.50, 1.0];
  let forwards: Vec<f64> = maturities.iter().map(|&t| s * f64::exp(r * t)).collect();

  let base_vol = 0.20;
  let skew = -0.1;

  let mut prices = Array2::<f64>::zeros((maturities.len(), strikes.len()));
  for (j, &t) in maturities.iter().enumerate() {
    let f = forwards[j];
    for (i, &k) in strikes.iter().enumerate() {
      let moneyness = (k / f).ln();
      let sigma = base_vol + skew * moneyness;
      let d1 = ((f / k).ln() + 0.5 * sigma * sigma * t) / (sigma * t.sqrt());
      let d2 = d1 - sigma * t.sqrt();
      prices[[j, i]] = f * norm_cdf(d1) - k * norm_cdf(d2);
    }
  }

  (strikes, maturities, forwards, prices)
}

#[test]
fn full_pipeline() {
  let (strikes, maturities, forwards, prices) = make_test_prices();

  let result = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );

  assert_eq!(result.svi_fits.len(), 3);
  assert_eq!(result.analytics.len(), 3);
  assert_eq!(result.butterfly_checks.len(), 3);

  for a in &result.analytics {
    assert!(
      a.atm_vol > 0.0 && a.atm_vol.is_finite(),
      "ATM vol should be positive"
    );
    assert!(a.atm_skew.is_finite(), "ATM skew should be finite");
  }

  for fit in &result.svi_fits {
    assert!(fit.params.is_admissible(), "SVI should be admissible");
  }

  assert!(
    result.calendar_spread_free,
    "should be calendar-spread free"
  );
}

#[test]
fn pipeline_local_vol() {
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let result = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );

  let ks: Vec<f64> = (-10..=10).map(|i| i as f64 * 0.05).collect();
  let ts = vec![0.3, 0.5, 0.75];
  let lv = result.local_vol_surface(&ks, &ts);

  assert_eq!(lv.dim(), (3, 21));

  let center_lv = lv[[1, 10]];
  assert!(
    center_lv.is_finite() && center_lv > 0.0,
    "center local vol should be positive: {center_lv}"
  );
}

#[test]
fn build_surface_from_model_heston() {
  use crate::pricing::fourier::HestonFourier;
  use crate::pricing::heston::HestonParams;

  let model = HestonFourier::new(HestonParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
  });
  let strikes: Vec<f64> = (85..=115).step_by(5).map(|k| k as f64).collect();
  let maturities = vec![0.25, 0.5, 1.0];

  let result = build_surface_from_model(&model, 100.0, 0.05, 0.0, &strikes, &maturities);

  assert_eq!(result.svi_fits.len(), 3);
  assert_eq!(result.analytics.len(), 3);
  for a in &result.analytics {
    assert!(a.atm_vol > 0.0 && a.atm_vol.is_finite());
  }
}

#[test]
fn build_surface_from_calibration_heston_multi_maturity() {
  use crate::OptionQuote;
  use crate::OptionType;
  use crate::calibration::heston::HestonCalibrator;
  use crate::pricing::fourier::HestonFourier;
  use crate::pricing::heston::HestonParams;
  use crate::traits::ModelPricer;

  // Generate synthetic prices from known Heston params
  let true_model = HestonFourier::new(HestonParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
  });
  let quotes = [0.25, 0.5, 1.0]
    .into_iter()
    .flat_map(|tau| [90.0, 95.0, 100.0, 105.0, 110.0].map(|k| (k, tau)))
    .map(|(k, tau)| {
      let price = true_model.price_call(100.0, k, 0.05, 0.0, tau);
      OptionQuote::new(k, tau, price, OptionType::Call)
    })
    .collect();

  let cal = HestonCalibrator::new(100.0, 0.05, 0.0, quotes).with_start(HestonParams {
    v0: 0.06,
    kappa: 1.5,
    theta: 0.06,
    sigma: 0.4,
    rho: -0.5,
  });
  let calibration = cal.calibrate(None).unwrap();

  let result = build_surface_from_calibration(
    &calibration,
    100.0,
    0.05,
    0.0,
    &[90., 95., 100., 105., 110.],
    &[0.25, 0.5, 1.0],
  );

  assert_eq!(result.svi_fits.len(), 3);
  for a in &result.analytics {
    assert!(a.atm_vol > 0.0 && a.atm_vol.is_finite());
    assert!(
      a.atm_skew < 0.0,
      "negative rho should produce negative skew"
    );
  }
}

#[test]
fn build_surface_from_calibration_svj_multi_maturity() {
  use crate::OptionQuote;
  use crate::OptionType;
  use crate::calibration::svj::SvjCalibrator;
  use crate::pricing::fourier::BatesFourier;
  use crate::pricing::fourier::SvjParams;
  use crate::traits::ModelPricer;

  let true_model = BatesFourier::new(SvjParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
    lambda: 0.5,
    mu_j: -0.1,
    sigma_j: 0.15,
  });
  let strikes = [90.0, 95.0, 100.0, 105.0, 110.0];
  let quotes = [0.5, 1.0]
    .into_iter()
    .flat_map(|tau| strikes.map(|k| (k, tau)))
    .map(|(k, tau)| {
      let price = true_model.price_call(100.0, k, 0.05, 0.0, tau);
      OptionQuote::new(k, tau, price, OptionType::Call)
    })
    .collect();

  let cal = SvjCalibrator::new(100.0, 0.05, 0.0, quotes);
  let result = cal.calibrate(None).unwrap();
  assert!(result.converged, "SVJ should converge");

  let surface = build_surface_from_calibration(
    &result,
    100.0,
    0.05,
    0.0,
    &[90., 95., 100., 105., 110.],
    &[0.5, 1.0],
  );
  assert_eq!(surface.analytics.len(), 2);
  for a in &surface.analytics {
    assert!(a.atm_vol > 0.0 && a.atm_vol.is_finite());
  }
}

#[test]
fn build_surface_from_calibration_levy_vg() {
  use crate::OptionQuote;
  use crate::OptionType;
  use crate::calibration::levy::LevyCalibrator;
  use crate::calibration::levy::LevyModelType;
  use crate::pricing::fourier::VarianceGammaFourier;
  use crate::traits::ModelPricer;

  let true_model = VarianceGammaFourier {
    sigma: 0.12,
    theta: -0.14,
    nu: 0.2,
  };
  let strikes = [90.0, 95.0, 100.0, 105.0, 110.0];
  let quotes = [0.5, 1.0]
    .into_iter()
    .flat_map(|tau| strikes.map(|k| (k, tau)))
    .map(|(k, tau)| {
      let price = true_model.price_call(100.0, k, 0.05, 0.0, tau);
      OptionQuote::new(k, tau, price, OptionType::Call)
    })
    .collect();

  let cal = LevyCalibrator::new(LevyModelType::VarianceGamma, 100.0, 0.05, 0.0, quotes);
  let result = cal.calibrate(None).unwrap();

  let surface = build_surface_from_calibration(
    &result,
    100.0,
    0.05,
    0.0,
    &[90., 95., 100., 105., 110.],
    &[0.5, 1.0],
  );
  assert_eq!(surface.analytics.len(), 2);
  for a in &surface.analytics {
    assert!(a.atm_vol > 0.0 && a.atm_vol.is_finite());
  }
}

#[test]
fn build_surface_from_model_sabr() {
  use crate::pricing::sabr::SabrParams;
  use crate::pricing::sabr::SabrPricer;

  let model = SabrPricer::new(SabrParams {
    alpha: 0.2,
    beta: 1.0,
    rho: -0.3,
    nu: 0.4,
  });
  let result = build_surface_from_model(
    &model,
    100.0,
    0.05,
    0.0,
    &[90., 95., 100., 105., 110.],
    &[0.25, 0.5, 1.0],
  );
  assert_eq!(result.analytics.len(), 3);
  for a in &result.analytics {
    assert!(a.atm_vol > 0.0 && a.atm_vol.is_finite());
  }
}

#[test]
fn to_model_trait_works_with_pipeline() {
  use crate::pricing::fourier::HestonFourier;
  use crate::pricing::heston::HestonParams;
  use crate::traits::ToModel;

  let model = HestonFourier::new(HestonParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
  });
  // Use HestonParams (implements ToModel) via the trait
  let params = HestonParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
  };
  let pricer = ToModel::to_model(&params);

  let strikes = vec![90.0, 95.0, 100.0, 105.0, 110.0];
  let maturities = vec![0.25, 0.5, 1.0];

  let result = build_surface_from_model(&pricer, 100.0, 0.05, 0.0, &strikes, &maturities);
  assert_eq!(result.svi_fits.len(), 3);

  // Verify prices match direct model
  use crate::traits::ModelPricer;
  let direct = model.price_call(100.0, 100.0, 0.05, 0.0, 1.0);
  let via_trait = pricer.price_call(100.0, 100.0, 0.05, 0.0, 1.0);
  assert!(
    (direct - via_trait).abs() < 1e-10,
    "ToModel should produce identical prices: direct={direct}, trait={via_trait}"
  );
}

#[test]
fn smile_slice_svi_fit() {
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let iv_surface = ImpliedVolSurface::from_prices(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );

  let slice = iv_surface.smile_slice(1);
  let svi = slice.fit_svi(None).params;

  assert!(svi.is_admissible());

  for (&k, &w_mkt) in slice
    .log_moneyness()
    .iter()
    .zip(slice.total_variance().iter())
  {
    let w_model = svi.total_variance(k);
    let rel_err = (w_model - w_mkt).abs() / w_mkt.max(1e-10);
    assert!(
      rel_err < 0.10,
      "SVI fit error too large at k={k}: model={w_model} market={w_mkt} rel_err={rel_err}"
    );
  }
}

/// A surface whose every implied vol failed to invert has no grid to check; it reports `None`.
#[test]
fn all_nan_surface_reports_nothing_checkable() {
  // An undiscounted call worth 1e6 against a forward of 100 is outside the
  // no-arbitrage band, so Black inversion fails at every node.
  let prices = Array2::<f64>::from_elem((2, 3), 1e6);
  let result = build_surface(
    vec![90.0, 100.0, 110.0],
    vec![0.5, 1.0],
    vec![100.0, 100.0],
    prices.view(),
    OptionType::Call,
  );

  let finite = result
    .iv_surface
    .ivs()
    .iter()
    .filter(|v| v.is_finite())
    .count();
  assert_eq!(finite, 0, "every node must have failed to invert");

  // The mechanism, pinned: `min_g` is the untouched `+inf` seed on both
  // slices, and the calendar leg still reports clean.
  for (free, min_g) in &result.butterfly_checks {
    assert!(
      *free && min_g.is_infinite(),
      "vacuous butterfly pass expected"
    );
  }
  assert!(
    result.calendar_spread_free,
    "vacuous calendar pass expected"
  );

  assert_eq!(
    result.is_arbitrage_free(),
    None,
    "nothing checkable must not report a clean surface"
  );
}

/// The guard must not fire on a surface that really was checked.
#[test]
fn checkable_surface_still_answers() {
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let result = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );

  for (_, min_g) in &result.butterfly_checks {
    assert!(min_g.is_finite(), "every slice must have been evaluated");
  }
  assert_eq!(result.is_arbitrage_free(), Some(true));
}

/// The pipeline keeps each slice's and the surface's whole fit, the stop's verdict and words with
/// the parameters, as the fits themselves return it.
#[test]
fn the_pipeline_carries_each_fits_stop() {
  use crate::traits::CalibrationResult;
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let result = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );
  let surface = &result.iv_surface;
  assert_eq!(result.svi_fits.len(), 3);
  for (j, fit) in result.svi_fits.iter().enumerate() {
    let own = surface.smile_slice(j).fit_svi(None);
    assert_eq!((fit.converged, &fit.message), (own.converged, &own.message));
    assert!(
      fit.message.is_some() && fit.rmse() == own.rmse(),
      "slice {j}: {fit:?}"
    );
  }
  let (fit, own) = (&result.ssvi_fit, surface.fit_ssvi(None));
  assert_eq!((fit.converged, &fit.message), (own.converged, &own.message));
  assert!(fit.message.is_some() && fit.rmse() == own.rmse(), "{fit:?}");
}

#[test]
fn an_invalid_butterfly_observation_is_not_a_missing_slice() {
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let mut result = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  );
  result.butterfly_checks[0] = (false, f64::NAN);
  assert_eq!(result.is_arbitrage_free(), Some(false));
  result.butterfly_checks[1] = (true, f64::INFINITY);
  assert_eq!(result.is_arbitrage_free(), Some(false));
}

#[test]
fn an_empty_smile_does_not_supply_zero_variance_to_the_calendar_check() {
  for empty in [0, 1] {
    let (strikes, maturities, forwards, mut prices) = make_test_prices();
    prices.row_mut(empty).fill(1e6);
    let result = build_surface(
      strikes,
      maturities,
      forwards,
      prices.view(),
      OptionType::Call,
    );
    assert_eq!(result.butterfly_checks[empty], (true, f64::INFINITY));
    assert!(result.calendar_spread_free);
    assert_eq!(result.is_arbitrage_free(), None);
  }
}

#[test]
fn supplied_invalid_vols_cannot_be_squared_into_a_clean_smile() {
  let (strikes, maturities, forwards, prices) = make_test_prices();
  let grid = build_surface(
    strikes,
    maturities,
    forwards,
    prices.view(),
    OptionType::Call,
  )
  .iv_surface;
  for bad in [-0.2, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
    let mut ivs = grid.ivs().clone();
    ivs[[0, 0]] = bad;
    let result = build_surface_from_iv(&grid.clone().with_ivs(ivs));
    let (free, g) = result.butterfly_checks[0];
    assert!(!free && g.is_nan());
    assert_eq!(result.is_arbitrage_free(), Some(false));
  }
  let negative = grid.clone().with_ivs(grid.ivs().mapv(|iv| -iv));
  assert!(negative.smile_slice(0).log_moneyness().is_empty());
  assert_eq!(
    build_surface_from_iv(&negative).is_arbitrage_free(),
    Some(false)
  );
}

#[test]
fn an_empty_smile_cannot_hide_an_invalid_maturity() {
  let surface = ImpliedVolSurface::from_iv_grid(
    vec![100.0],
    vec![f64::NAN],
    vec![100.0],
    Array2::from_elem((1, 1), f64::NAN),
  );
  let result = build_surface_from_iv(&surface);
  assert!(!result.calendar_spread_free);
  assert_eq!(result.is_arbitrage_free(), Some(false));
}
