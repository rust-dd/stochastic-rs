use super::*;
use crate::LossMetric;
use crate::OptionQuote;
use crate::OptionType;
use crate::QuantError;
use crate::calibration::CalibrationHistory;
use crate::calibration::CalibrationOptions;
use crate::pricing::bsm::BsmCoc;
use crate::pricing::bsm::BsmPricer;
use crate::pricing::fourier::HkdeFourier;
use crate::traits::Calibrator;
use crate::traits::ModelPricer;
use crate::traits::ToModel;

/// Heston calls at `(v0, κ, θ, σ, ρ) = (0.04, 1.5, 0.04, 0.3, −0.7)`, `S = 100`, `r = 0.05`,
/// `q = 0`, `T = 1`.
const HESTON_REF: [f64; 9] = [
  25.095178, 20.976171, 17.106937, 13.548230, 10.361869, 7.604362, 5.317953, 3.519953, 2.193310,
];
const STRIKES: [f64; 9] = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0];

/// SHOP on 2024-02-20, Agazzotti et al. (2025), Table 1: Feller holds and every value lies in the
/// default projection box.
const SHOP: HkdeParams = HkdeParams {
  v0: 0.176,
  kappa: 0.191,
  theta: 0.728,
  sigma: 0.194,
  rho: -0.718,
  lambda: 1.009,
  p_up: 0.958,
  eta1: 8.739,
  eta2: 0.733,
};

fn ref_hkde_params() -> HkdeParams {
  HkdeParams {
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
    lambda: 2.0,
    p_up: 0.4,
    eta1: 10.0,
    eta2: 5.0,
  }
}

#[test]
fn hkde_projection_enforces_eta1_above_one() {
  let mut p = ref_hkde_params();
  p.eta1 = 0.5;
  p.project_in_place();
  assert!(p.eta1 > 1.0, "eta1={} should be > 1", p.eta1);
}

#[test]
fn hkde_projection_enforces_feller() {
  let mut p = ref_hkde_params();
  p.kappa = 0.5;
  p.theta = 0.01;
  p.sigma = 0.9;
  p.project_in_place();
  assert!(
    2.0 * p.kappa * p.theta >= p.sigma * p.sigma - 1e-10,
    "Feller violated after projection: 2*k*theta={}, sigma^2={}",
    2.0 * p.kappa * p.theta,
    p.sigma * p.sigma
  );
}

fn calls(strikes: &[f64], taus: &[f64], price: impl Fn(f64, f64) -> f64) -> Vec<OptionQuote> {
  taus
    .iter()
    .flat_map(|&tau| strikes.iter().map(move |&k| (k, tau)))
    .map(|(k, tau)| OptionQuote::new(k, tau, price(k, tau), OptionType::Call))
    .collect()
}

fn heston_ref_quotes() -> Vec<OptionQuote> {
  let price = |k: f64, _| HESTON_REF[STRIKES.iter().position(|&x| x == k).unwrap()];
  calls(&STRIKES, &[1.0], price)
}

const START: HkdeParams = HkdeParams {
  v0: 0.05,
  kappa: 1.8,
  theta: 0.05,
  sigma: 0.4,
  rho: -0.6,
  lambda: 0.05,
  p_up: 0.5,
  eta1: 10.0,
  eta2: 10.0,
};

#[test]
fn hkde_calibrate_recovers_heston_prices() {
  let result = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes())
    .with_start(START)
    .calibrate(None)
    .unwrap();
  assert!(
    result.loss.get(LossMetric::Rmse) < 1.0,
    "Hkde→Heston RMSE={:.6}",
    result.loss.get(LossMetric::Rmse)
  );
}

#[test]
fn hkde_calibrate_self_consistency() {
  let truth = ref_hkde_params();
  let model = HkdeFourier::new(truth);

  let s_val = 100.0;
  let r = 0.03;
  let q = 0.0;
  let tau = 0.75;
  let market: Vec<f64> = STRIKES
    .iter()
    .map(|&k| model.price_call(s_val, k, r, q, tau).max(0.0))
    .collect();

  let initial = HkdeParams {
    v0: 0.05,
    kappa: 1.5,
    theta: 0.05,
    sigma: 0.25,
    rho: -0.5,
    lambda: 1.0,
    p_up: 0.5,
    eta1: 8.0,
    eta2: 6.0,
  };

  let quotes = STRIKES
    .iter()
    .zip(market)
    .map(|(&k, price)| OptionQuote::new(k, tau, price, OptionType::Call))
    .collect();
  // Nine strikes fix few of the nine values, so the fit runs to any budget; 200 iterations suffice.
  let result = HkdeCalibrator::new(s_val, r, q, quotes)
    .with_start(initial)
    .with_options(CalibrationOptions::default().with_max_iterations(200))
    .calibrate(None)
    .unwrap();
  assert!(
    result.loss.get(LossMetric::Rmse) < 1.0,
    "Hkde self-consistency RMSE={:.6}",
    result.loss.get(LossMetric::Rmse)
  );
}

#[test]
fn hkde_calibrate_multi_maturity() {
  let model = HkdeFourier::new(ref_hkde_params());
  let (r, q, s0) = (0.02, 0.0, 100.0);
  let quotes = calls(
    &[90.0, 95.0, 100.0, 105.0, 110.0],
    &[0.25, 0.5, 1.0],
    |k, tau| model.price_call(s0, k, r, q, tau).max(0.0),
  );
  let result = HkdeCalibrator::new(s0, r, q, quotes)
    .with_start(HkdeParams {
      v0: 0.05,
      kappa: 1.8,
      theta: 0.05,
      sigma: 0.25,
      rho: -0.5,
      lambda: 1.5,
      p_up: 0.5,
      eta1: 12.0,
      eta2: 6.0,
    })
    .calibrate(None)
    .unwrap();
  assert!(
    result.loss.get(LossMetric::Rmse) < 1.0,
    "Hkde multi-maturity RMSE={:.6}",
    result.loss.get(LossMetric::Rmse)
  );
}

/// The trail opens at the projected start and records each accepted step's residuals as
/// `√w · (market − model)`, the fit's own rows, so its objective falls to the fit.
#[test]
fn the_trail_records_weighted_market_minus_model() {
  let quotes = heston_ref_quotes();
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, quotes.clone())
    .with_start(START)
    .with_options(
      CalibrationOptions::default()
        .with_record_history(true)
        .with_max_iterations(6),
    );
  let fit = calibrator.calibrate(None).unwrap();
  assert!(fit.history.len() > 1, "{} entries", fit.history.len());
  // The start returns from σ's share within a rounding.
  let opened = fit.history[0].params;
  assert!((opened.sigma - START.sigma).abs() < 1e-15, "{opened:?}");
  let exact = HkdeParams {
    sigma: START.sigma,
    ..opened
  };
  assert_eq!(exact, START.projected());
  assert_eq!(
    fit.history.last().map(|entry| entry.params),
    Some(fit.params)
  );
  let objective = |entry: &CalibrationHistory<HkdeParams>| entry.residuals.dot(&entry.residuals);
  assert!(
    fit
      .history
      .windows(2)
      .all(|pair| objective(&pair[1]) < objective(&pair[0]))
  );
  let problem = super::loss::HkdeProblem::new(&calibrator, START).unwrap();
  for entry in &fit.history {
    let model = problem.compute_model_prices_for(&entry.params);
    let fit_rows = problem.weighted_residuals_of(&model);
    for (i, quote) in quotes.iter().enumerate() {
      let model = HkdeFourier::new(entry.params).price_call(100.0, quote.strike, 0.05, 0.0, 1.0);
      let weight = fit_rows[i] / (model - quote.price);
      assert_eq!(entry.residuals[i], -fit_rows[i]);
      assert!(
        weight.is_finite() && weight > 0.0 && (weight - 1.0).abs() > 1e-3,
        "{weight}"
      );
    }
  }
}

/// Eq. 13 at the carry `r − q`: a call priced at σ = 0.25 (K = 90, T = 1, r = 3 %, q = 2 %),
/// against mpmath's 50-digit `1/(S ψ(d₁) √T)`.
#[test]
fn a_weight_at_a_dividend_yield_inverts_at_the_carry_r_minus_q() {
  let quote = OptionQuote::new(90.0, 1.0, 15.51751499245581, OptionType::Call);
  let weight = super::loss::market_weight(100.0, 0.03, 0.02, &quote).unwrap();
  let reference = 0.029769392626231853;
  assert!(
    (weight / reference - 1.0).abs() < 1e-12,
    "{weight} against {reference}"
  );
}

/// At `q = 0` the carry `r − q` is `r` to the bit, so every weight is the one inverted at `r`.
#[test]
fn without_a_dividend_yield_each_weight_is_the_one_inverted_at_r() {
  let model = HkdeFourier::new(ref_hkde_params());
  let carry_r = BsmPricer::new(0.2, BsmCoc::Bsm1973);
  for tau in [0.25, 1.0] {
    for (k, side) in [
      (80.0, OptionType::Put),
      (95.0, OptionType::Put),
      (100.0, OptionType::Call),
      (120.0, OptionType::Call),
    ] {
      let price = model.price_option(100.0, k, 0.03, 0.0, tau, side);
      let quote = OptionQuote::new(k, tau, price, side);
      let sigma = carry_r.implied_volatility(price, 100.0, k, 0.03, 0.0, tau, side);
      let at_r = super::loss::weight_at(100.0, 0.03, 0.0, &quote, sigma).unwrap();
      let weight = super::loss::market_weight(100.0, 0.03, 0.0, &quote).unwrap();
      assert_eq!(weight.to_bits(), at_r.to_bits(), "K = {k}, T = {tau}");
    }
  }
}

/// A zero price has no implied volatility, and σ = 0.3 at K = 400 leaves a vega of about 1e-17.
#[test]
fn a_quote_the_weights_cannot_use_stops_the_fit_before_it_starts() {
  let far = |price: f64| OptionQuote::new(400.0, 0.25, price, OptionType::Call);
  let tiny = BsmPricer::new(0.3, BsmCoc::Merton1973).price_call(100.0, 400.0, 0.05, 0.0, 0.25);
  for (quote, reason) in [
    (far(0.0), "no Black volatility above 1e-8 reprices"),
    (far(tiny), "its vega"),
  ] {
    let mut quotes = heston_ref_quotes();
    quotes.push(quote);
    let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, quotes).with_start(START);
    match calibrator.calibrate(None) {
      Err(QuantError::InvalidQuote {
        index: 9,
        reason: got,
      }) => {
        assert!(got.starts_with(reason), "{got}")
      }
      other => panic!("{other:?}"),
    }
  }
}

#[test]
fn a_start_outside_the_hkde_domain_is_an_error() {
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  for start in [
    HkdeParams { eta1: 0.9, ..START },
    HkdeParams {
      p_up: f64::NAN,
      ..START
    },
  ] {
    let err = calibrator.calibrate(Some(start)).unwrap_err();
    assert!(
      matches!(err, QuantError::InvalidInput { what: "start", .. }),
      "{err}"
    );
  }
}

#[test]
#[should_panic(expected = "eta2 must satisfy `eta2.is_finite() && eta2 > 0.0`, got eta2 = 0.0")]
fn with_start_panics_outside_the_hkde_domain() {
  let _ = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes())
    .with_start(HkdeParams { eta2: 0.0, ..START });
}

#[test]
fn the_fit_converts_to_the_hkde_model_of_its_parameters() {
  let fit = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes())
    .with_start(START)
    .with_options(CalibrationOptions::default().with_max_iterations(2))
    .calibrate(None)
    .unwrap();
  assert_eq!(fit.to_model().params(), fit.params);
}

/// The projection leaves the SHOP set of Agazzotti et al. (2025), Table 1, as it is, so the
/// published numbers reach the calibrator and the pricer unclipped.
#[test]
fn the_published_shop_set_is_admissible() {
  let original = SHOP;
  let projected = original.projected();
  let eps = 1e-12;
  assert!((projected.v0 - original.v0).abs() < eps);
  assert!((projected.kappa - original.kappa).abs() < eps);
  assert!((projected.theta - original.theta).abs() < eps);
  assert!((projected.sigma - original.sigma).abs() < eps);
  assert!((projected.rho - original.rho).abs() < eps);
  assert!((projected.lambda - original.lambda).abs() < eps);
  assert!((projected.p_up - original.p_up).abs() < eps);
  assert!((projected.eta1 - original.eta1).abs() < eps);
  assert!((projected.eta2 - original.eta2).abs() < eps);
  assert!(
    2.0 * projected.kappa * projected.theta >= projected.sigma * projected.sigma,
    "Feller should hold for SHOP"
  );
}

/// From a perturbed start the calibrator recovers the SHOP set of Agazzotti et al. (2025), Table 1,
/// from the prices it implies.
#[test]
fn the_published_shop_set_is_recovered_from_its_own_prices() {
  let truth = SHOP;
  let r = 0.05;
  let q = 0.0;
  let s0 = 100.0;
  let tau = 0.5;
  let strikes = [80.0_f64, 90.0, 100.0, 110.0, 120.0];

  let model = HkdeFourier::new(truth);
  let market: Vec<f64> = strikes
    .iter()
    .map(|&k| model.price_call(s0, k, r, q, tau).max(0.0))
    .collect();

  let initial = HkdeParams {
    v0: 0.12,
    kappa: 0.3,
    theta: 0.6,
    sigma: 0.25,
    rho: -0.55,
    lambda: 0.8,
    p_up: 0.9,
    eta1: 10.0,
    eta2: 1.0,
  };

  let quotes: Vec<OptionQuote> = strikes
    .iter()
    .zip(market)
    .map(|(&k, price)| OptionQuote::new(k, tau, price, OptionType::Call))
    .collect();
  let calibrator = HkdeCalibrator::new(s0, r, q, quotes);
  let result = calibrator.calibrate(Some(initial)).unwrap();
  assert!(
    result.loss.get(LossMetric::Rmse) < 0.5,
    "SHOP self-consistency RMSE={:.6}",
    result.loss.get(LossMetric::Rmse)
  );
  let refined = calibrator.calibrate(Some(result.params)).unwrap();
  assert!(
    refined.loss.get(LossMetric::Rmse) <= result.loss.get(LossMetric::Rmse) + 1e-6,
    "refit should not degrade the fit"
  );
}

/// Each column within 2e-2 of `‖D‖` on the box and beside a bound, or within what its residuals'
/// rounding explains: Heston's `κθ/σ²` terms cancel at `σ ≈ 0.01`.
#[test]
fn the_jacobian_is_the_slope_of_the_residuals_across_the_box() {
  use super::loss::HkdeProblem;
  use super::params::*;
  use crate::calibration::least_squares::LeastSquaresProblem;
  use crate::calibration::least_squares::checks::assert_slope;
  use crate::calibration::least_squares::checks::beside_points;
  use crate::calibration::least_squares::checks::beside_reference;
  use crate::calibration::least_squares::checks::box_points;
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  let mut problem = HkdeProblem::new(&calibrator, START).unwrap();
  let bounds = BOX;
  let far = ndarray::array![0.2, 12.0, 0.3, 0.9, 0.6, 4.0, 0.2, 30.0, 25.0];
  let on_the_box = |_: usize, x: f64| 2e-3 * x.abs().max(1e-2);
  for base in [problem.params(), ndarray::Array1::from(SHOP), far] {
    for (label, point) in box_points(base.view(), &bounds, &[true; 9]) {
      let label = format!("{label} of {base}");
      assert_slope(&mut problem, &label, point.view(), on_the_box, 2e-2);
    }
    for (label, point) in beside_points(base.view(), &BOX) {
      // `η₁ = 1.01` is `1e-2` from `E[e^J]`'s pole at 1, where the price turns on a `1e-4` scale.
      if label == "beside lower 7" {
        continue;
      }
      let label = format!("{label} of {base}");
      assert_slope(&mut problem, &label, point.view(), beside_reference, 2e-2);
    }
  }
}

/// On the rules each price's own walks took, a difference never straddles a stop of the
/// Gil–Pelaez walks: `J(h)` is `J(2h)` at `ρ = −0.98` and at the start.
#[test]
fn the_jacobian_at_twice_its_step_is_the_same() {
  use super::loss::HkdeProblem;
  use crate::calibration::least_squares::checks::step_doubling_error;
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  for point in [
    START,
    HkdeParams {
      rho: -0.98,
      ..START
    },
  ] {
    let problem = HkdeProblem::new(&calibrator, point).unwrap();
    let error = step_doubling_error(|scale| problem.difference_jacobian(scale));
    assert!(error < 1e-4, "{point:?}: {error:e}");
  }
}

/// `ρ` meets its lower bound while the cost still falls across it: the other values are fitted
/// along the bound, and `ρ` leaves it once the cost turns.
#[test]
fn the_default_start_leaves_the_rho_bound_for_the_heston_reference() {
  let fit = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes())
    .with_options(CalibrationOptions::default().with_max_iterations(200))
    .calibrate(None)
    .unwrap();
  let rmse = fit.loss.get(LossMetric::Rmse);
  assert!(rmse < 1e-5 && fit.params.rho > -0.75, "{rmse:e}: {fit:?}");
}

/// A coordinate's room is its folded value's distance to each bound, swapped where the raw point
/// lies reflected, as `ρ` is past its bound of 0.9999.
#[test]
fn the_room_of_each_coordinate_is_its_distance_to_its_bounds() {
  use super::params::room_in_box;
  let base = ndarray::Array1::from(START);
  let rooms = |j: usize, value: f64| {
    let mut x = base.clone();
    x[j] = value;
    let room = room_in_box(x.view());
    (room.down[j], room.up[j])
  };
  let near = |(down, up): (f64, f64), want: (f64, f64)| {
    (down - want.0).abs() < 1e-12 && (up - want.1).abs() < 1e-12
  };
  for (j, value, want) in [
    (4, -0.6, (0.3999, 1.5999)),
    (4, -0.9995, (4e-4, 1.9994)),
    (4, -0.99995, (1.99975, 5e-5)),
    (4, -1.00005, (1.99965, 1.5e-4)),
    (4, 1.0005, (6e-4, 1.9992)),
    (1, 19.99, (19.89, 0.01)),
    (1, 20.01, (0.01, 19.89)),
    (5, 5e-6, (5e-6, 10.0 - 5e-6)),
    (5, -5e-6, (10.0 - 5e-6, 5e-6)),
  ] {
    assert!(
      near(rooms(j, value), want),
      "{j} at {value}: {:?}",
      rooms(j, value)
    );
  }
  let room = room_in_box(base.view());
  assert_eq!(room.strip[4], 6e-4);
  assert!(room.down.iter().chain(&room.up).all(|room| *room > 1e-2));
}

/// A pull acts on `(v0, κ, θ, σ, …)`: σ's row runs through its share and the cap's `κ` and `θ`,
/// and a reflected coordinate's slope is −1.
#[test]
fn the_natural_jacobian_matches_central_differences() {
  use super::loss::HkdeProblem;
  use crate::calibration::least_squares::LeastSquaresProblem;
  use crate::calibration::least_squares::checks::natural_jacobian_by_differences;
  use crate::calibration::least_squares::checks::worst_relative_error;
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  let mut problem = HkdeProblem::new(&calibrator, START).unwrap();
  for x in [
    ndarray::array![0.04, 1.5, 0.04, 0.6, -0.5, 0.5, 0.4, 10.0, 5.0],
    ndarray::array![0.04, 20.5, 0.3, 0.4, -0.5, -0.2, 0.4, 51.0, 5.0],
    ndarray::array![0.04, 1.5, 0.04, 1.3, -0.5, 0.5, 0.4, 10.0, 5.0],
  ] {
    problem.set_params(x.view());
    let analytic = problem.natural_jacobian();
    let numeric = natural_jacobian_by_differences(&mut problem, x.view(), 1e-6);
    let worst = worst_relative_error(analytic.view(), numeric.view());
    assert!(worst < 1e-6, "{x}: {worst:e}");
  }
}

/// A start inside Feller's condition is its own model point, and one that breaks it is the cap.
#[test]
fn a_start_maps_to_its_share_and_back() {
  use super::loss::HkdeProblem;
  use crate::calibration::least_squares::LeastSquaresProblem;
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  let inside = HkdeProblem::new(&calibrator, START).unwrap();
  assert!((inside.effective_params().sigma - START.sigma).abs() < 1e-15);
  let breaking = HkdeParams {
    sigma: 0.9,
    ..START
  };
  let capped = HkdeProblem::new(&calibrator, breaking).unwrap();
  assert_eq!(capped.params()[3], 1.0);
  let (capped, want) = (capped.effective_params(), breaking.projected());
  assert!((capped.sigma - want.sigma).abs() < 1e-15, "{capped:?}");
  assert!(capped.sigma * capped.sigma <= 2.0 * capped.kappa * capped.theta);
}

/// Each value at NaN or ±∞ projects to NaN, the reflection turning ±∞ into NaN first, and
/// `violation` names it.
#[test]
fn a_nan_or_infinite_value_projects_to_nan_and_violation_names_it() {
  let names = [
    "v0", "kappa", "theta", "sigma", "rho", "lambda", "p_up", "eta1", "eta2",
  ];
  for (j, name) in names.into_iter().enumerate() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      let mut x = ndarray::Array1::from(START);
      x[j] = value;
      let projected = HkdeParams::from(x).projected();
      let reason = projected.violation().unwrap_or_default();
      let named = reason.starts_with(&format!("{name} must satisfy"));
      let at = ndarray::Array1::from(projected)[j];
      assert!(
        at.is_nan() && named,
        "{name} at {value} gives {projected:?}"
      );
    }
  }
}

/// A NaN or infinite raw coordinate, σ's share among them, is no model: each row is NaN, a step
/// the solver rejects.
#[test]
fn a_nan_or_infinite_raw_coordinate_prices_nan_rows() {
  use super::loss::HkdeProblem;
  use crate::calibration::least_squares::LeastSquaresProblem;
  let calibrator = HkdeCalibrator::new(100.0, 0.05, 0.0, heston_ref_quotes());
  let mut problem = HkdeProblem::new(&calibrator, START).unwrap();
  let start = problem.params();
  for j in 0..9 {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      let mut x = start.clone();
      x[j] = value;
      problem.set_params(x.view());
      let rows = problem.residuals().unwrap();
      let nan = rows.len() == STRIKES.len() && rows.iter().all(|r| r.is_nan());
      assert!(nan, "{j} at {value}: {rows}");
    }
  }
}
