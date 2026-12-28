use candle_core::Device;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::volatility::common::TrainConfig;
use crate::volatility::common::synthetic_surface_dataset;
use crate::volatility::grid;
use crate::volatility::heston;
use crate::volatility::rbergomi;

fn trained_heston(seed: u64) -> HestonNn {
  let (params, surfaces) = synthetic_surface_dataset(
    &heston::PARAM_LB,
    &heston::PARAM_UB,
    256,
    heston::OUTPUT_DIM,
    seed,
  );
  let mut model = HestonNn::new(&Device::Cpu, &Deterministic::new(7)).unwrap();
  let cfg = TrainConfig {
    epochs: 30,
    random_seed: Deterministic::new(seed),
    ..TrainConfig::default()
  };
  model.train(&params, &surfaces, &cfg).unwrap();
  model
}

fn box_point(lb: &[f32], ub: &[f32], fractions: &[f64]) -> Vec<f64> {
  lb.iter()
    .zip(ub)
    .zip(fractions)
    .map(|((&l, &u), &f)| l as f64 + f * (u as f64 - l as f64))
    .collect()
}

#[test]
fn cloned_calibrators_share_only_the_borrowed_model() {
  let model = HestonNn::with_hidden(&Device::Cpu, 4, &Deterministic::new(7)).unwrap();
  let original = SurrogateCalibrator::new(&model, vec![0.2; heston::OUTPUT_DIM])
    .unwrap()
    .with_initial(vec![0.1; heston::INPUT_DIM])
    .unwrap();
  let mut copy = original.clone();
  assert!(std::ptr::eq(copy.model, original.model));
  copy.market[0] = 0.3;
  copy.weights[0] = 2.0;
  copy.initial.as_mut().unwrap()[0] = 0.5;
  assert_eq!(original.market[0], 0.2);
  assert_eq!(original.weights[0], 1.0);
  assert_eq!(original.initial.unwrap()[0], 0.1);
}

/// The reverse-mode Jacobian agrees with central finite differences of the
/// plain prediction (both in parameter / implied-vol units).
#[test]
fn network_jacobian_matches_finite_differences() {
  let model = trained_heston(3);
  let theta = box_point(
    &heston::PARAM_LB,
    &heston::PARAM_UB,
    &[0.4, 0.6, 0.3, 0.7, 0.5],
  );
  let theta32: Vec<f32> = theta.iter().map(|&v| v as f32).collect();
  let (surface, jacobian) = model.nn().predict_surface_with_jacobian(&theta32).unwrap();
  assert_eq!(surface.len(), heston::OUTPUT_DIM);
  assert_eq!(jacobian.dim(), (heston::OUTPUT_DIM, heston::INPUT_DIM));
  let plain = model
    .predict_surface(&[theta32[0], theta32[1], theta32[2], theta32[3], theta32[4]])
    .unwrap();
  assert!(
    surface
      .iter()
      .zip(&plain)
      .all(|(a, b)| (a - b).abs() < 1e-6)
  );
  let scale = jacobian.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
  for j in 0..heston::INPUT_DIM {
    let h = 1e-3 * (heston::PARAM_UB[j] - heston::PARAM_LB[j]);
    let mut up = theta32.clone();
    let mut down = theta32.clone();
    up[j] += h;
    down[j] -= h;
    let f_up = model.nn().predict_surface(&up).unwrap();
    let f_down = model.nn().predict_surface(&down).unwrap();
    for k in 0..heston::OUTPUT_DIM {
      let fd = (f_up[k] - f_down[k]) / (2.0 * h);
      assert!(
        (jacobian[(k, j)] - fd).abs() < 2e-2 * scale + 1e-3,
        "k {k} j {j}: autodiff {} vs fd {fd}",
        jacobian[(k, j)]
      );
    }
  }
}

/// Fitting the surrogate to its own surface at a known parameter point recovers that point.
#[test]
fn self_consistent_calibration_recovers_the_parameters() {
  let model = trained_heston(5);
  let truth = box_point(
    &heston::PARAM_LB,
    &heston::PARAM_UB,
    &[0.35, 0.55, 0.6, 0.4, 0.65],
  );
  let truth32: Vec<f32> = truth.iter().map(|&v| v as f32).collect();
  let target: Vec<f64> = model
    .nn()
    .predict_surface(&truth32)
    .unwrap()
    .iter()
    .map(|&v| v as f64)
    .collect();
  let calibrator = SurrogateCalibrator::new(&model, target).unwrap();
  let result = calibrator.calibrate(None).unwrap();
  assert!(result.converged, "{}", result.message);
  assert!(result.in_bounds);
  assert!(result.rmse < 1e-6, "rmse {}", result.rmse);
  assert!(result.max_error < 1e-5);
  for (j, (fitted, expected)) in result.params.iter().zip(&truth).enumerate() {
    let range = (heston::PARAM_UB[j] - heston::PARAM_LB[j]) as f64;
    assert!(
      (fitted - expected).abs() < 2e-3 * range,
      "parameter {j}: {fitted} vs {expected}"
    );
  }
  assert_eq!(result.iterations(), Some(result.evaluations));
  assert!(result.evaluations > 0);
}

/// A tolerance of 1e3 has Levenberg–Marquardt report convergence after its first trial, with a
/// descent step still open.
#[test]
fn a_surrogate_fit_stopped_short_of_a_stationary_point_is_not_converged() {
  let model = trained_heston(5);
  let truth = box_point(
    &heston::PARAM_LB,
    &heston::PARAM_UB,
    &[0.35, 0.55, 0.6, 0.4, 0.65],
  );
  let truth32: Vec<f32> = truth.iter().map(|&v| v as f32).collect();
  let target: Vec<f64> = model
    .nn()
    .predict_surface(&truth32)
    .unwrap()
    .iter()
    .map(|&v| v as f64)
    .collect();
  let calibrator = SurrogateCalibrator::new(&model, target)
    .unwrap()
    .with_tolerance(1e3);
  // A uniform power-of-two weight leaves the step unchanged, even when
  // it puts the weighted errors below the network's accuracy.
  for weight in [1.0, 2.0_f64.powi(-30)] {
    let weights = vec![weight; calibrator.market.len()];
    let weighted = calibrator.clone().with_weights(weights).unwrap();
    let result = weighted.calibrate(None).unwrap();
    assert!(result.rmse > 1e-4, "rmse {}", result.rmse);
    assert_eq!(
      (result.converged, result.message.as_str()),
      (false, "not stationary")
    );
  }
}

/// An exact fit rests on the f32 network's rounding, about `7e-8` of the surface, and that
/// noise's angle to the Jacobian fails the first-order check.
#[test]
fn an_exact_surrogate_fit_is_converged_on_the_networks_rounding_noise() {
  for seed in [5, 7, 8] {
    let model = trained_heston(seed);
    let truth = box_point(&heston::PARAM_LB, &heston::PARAM_UB, &[0.4; 5]);
    let truth32: Vec<f32> = truth.iter().map(|&v| v as f32).collect();
    let target: Vec<f64> = model
      .nn()
      .predict_surface(&truth32)
      .unwrap()
      .iter()
      .map(|&v| v as f64)
      .collect();
    let calibrator = SurrogateCalibrator::new(&model, target).unwrap();
    let result = calibrator.calibrate(None).unwrap();
    assert!(result.rmse < 1e-7, "seed {seed}: rmse {}", result.rmse);
    assert_eq!(
      (result.converged, result.message()),
      (true, Some("converged")),
      "seed {seed}: rmse {}",
      result.rmse
    );
  }
}

/// The typed Heston bridge maps the surrogate order `[v0, ρ, σ, θ, κ]` onto
/// `HestonParams` and hands the fitted parameters to the Fourier pricer.
#[test]
fn heston_bridge_maps_the_parameter_order_and_builds_the_pricer() {
  let model = trained_heston(7);
  let truth = HestonParams::new(0.02, 3.0, 0.05, 0.4, -0.6);
  let as_surrogate = heston_params_to_surrogate(&truth);
  assert_eq!(as_surrogate, vec![0.02, -0.6, 0.4, 0.05, 3.0]);
  assert_eq!(heston_params_from_surrogate(&as_surrogate), truth);
  let target: Vec<f64> = model
    .nn()
    .predict_surface(&as_surrogate.iter().map(|&v| v as f32).collect::<Vec<_>>())
    .unwrap()
    .iter()
    .map(|&v| v as f64)
    .collect();
  let calibrator = HestonSurrogateCalibrator::new(&model, target).unwrap();
  let result = calibrator.calibrate(Some(truth)).unwrap();
  assert!(result.converged() && result.rmse() < 1e-6);
  assert!((result.params().kappa() - 3.0).abs() < 0.05);
  assert_eq!(result.to_model().params(), result.params);
}

/// A fit past the training box's floor answers `Err` naming the parameter, where its `to_model`
/// would panic.
#[test]
fn a_heston_fit_outside_the_domain_is_an_err_naming_the_parameter() {
  let fit = |v: Vec<f64>| SurrogateCalibrationResult {
    params: v,
    rmse: 0.0,
    max_error: 0.0,
    converged: true,
    in_bounds: false,
    evaluations: 1,
    message: String::new(),
  };
  let ok = fitted_heston_params(&fit(vec![0.02, -0.6, 0.4, 0.05, 3.0])).unwrap();
  assert_eq!(ok.kappa(), 3.0);
  for (v, name) in [
    (vec![-0.001, -0.6, 0.4, 0.05, 3.0], "v0"),
    (vec![0.02, -1.2, 0.4, 0.05, 3.0], "rho"),
    (vec![0.02, -0.6, -0.1, 0.05, 3.0], "sigma"),
    (vec![0.02, -0.6, 0.4, -0.01, 3.0], "theta"),
    (vec![0.02, -0.6, 0.4, 0.05, f64::NAN], "kappa"),
  ] {
    let err = fitted_heston_params(&fit(v)).unwrap_err().to_string();
    assert!(
      err.contains(&format!("{name} must satisfy")),
      "{name}: {err}"
    );
  }
}

/// The rough Bergomi bridge maps `[ξ₀, η, ρ, H]` onto a flat-ξ₀
/// `RBergomiParams`, both ways.
#[test]
fn rbergomi_bridge_round_trips_the_parameter_order() {
  let params = RBergomiParams::new(0.1, -0.7, 1.9, RBergomiXi0::Constant(0.04));
  let v = rbergomi_params_to_surrogate(&params);
  assert_eq!(v, vec![0.04, 1.9, -0.7, 0.1]);
  let back = rbergomi_params_from_surrogate(&v);
  assert_eq!(back.hurst, 0.1);
  assert_eq!(back.rho, -0.7);
  assert_eq!(back.eta, 1.9);
  assert!(matches!(back.xi0, RBergomiXi0::Constant(x) if x == 0.04));
  let (p, s) = synthetic_surface_dataset(
    &rbergomi::PARAM_LB,
    &rbergomi::PARAM_UB,
    96,
    rbergomi::OUTPUT_DIM,
    2,
  );
  let mut model = RBergomiNn::new(&Device::Cpu, &Deterministic::new(7)).unwrap();
  let cfg = TrainConfig {
    epochs: 5,
    ..TrainConfig::default()
  };
  model.train(&p, &s, &cfg).unwrap();
  let target: Vec<f64> = model
    .nn()
    .predict_surface(&v.iter().map(|&x| x as f32).collect::<Vec<_>>())
    .unwrap()
    .iter()
    .map(|&x| x as f64)
    .collect();
  let theta: [f32; rbergomi::INPUT_DIM] = std::array::from_fn(|j| v[j] as f32);
  let surface = model
    .predict_implied_vol_surface(&theta, 1.0, &[1.0; grid::MATURITIES.len()])
    .unwrap();
  let from_surface = RBergomiSurrogateCalibrator::from_surface(&model, &surface, 1.0).unwrap();
  assert_eq!(
    from_surface.inner.market, target,
    "ascending columns need no reordering"
  );
  let result = RBergomiSurrogateCalibrator::new(&model, target)
    .unwrap()
    .calibrate(Some(params))
    .unwrap();
  assert!(result.rmse() < 1e-5, "{}", result.rmse());
  let _pricer: RBergomiPricer = result.to_model();
}

/// The Heston network's columns descend in strike, so its ascending surface recovers θ only through
/// `from_surface`; the same grid read as a flat vector calibrates to the mirrored smile.
#[test]
fn an_ascending_surface_recovers_theta_and_its_flat_reading_does_not() {
  let model = trained_heston(5);
  let truth = box_point(
    &heston::PARAM_LB,
    &heston::PARAM_UB,
    &[0.35, 0.55, 0.6, 0.4, 0.65],
  );
  let theta: [f32; heston::INPUT_DIM] = std::array::from_fn(|j| truth[j] as f32);
  let forwards = [100.0; grid::MATURITIES.len()];
  let surface = model
    .predict_implied_vol_surface(&theta, 100.0, &forwards)
    .unwrap();
  let calibrator = HestonSurrogateCalibrator::from_surface(&model, &surface, 100.0).unwrap();
  let network: Vec<f64> = model
    .predict_surface(&theta)
    .unwrap()
    .iter()
    .map(|&v| f64::from(v))
    .collect();
  assert_eq!(calibrator.inner.market, network);
  let recovered =
    |params: &[f64]| {
      params.iter().zip(&truth).enumerate().all(|(j, (p, t))| {
        (p - t).abs() < 2e-3 * (heston::PARAM_UB[j] - heston::PARAM_LB[j]) as f64
      })
    };
  let fit = calibrator.calibrate(None).unwrap();
  assert!(fit.converged() && fit.rmse() < 1e-6, "rmse {}", fit.rmse());
  assert!(
    recovered(&heston_params_to_surrogate(&fit.params)),
    "{:?}",
    fit.params
  );
  let flat = surface.ivs().iter().copied().collect::<Vec<f64>>();
  let misread = SurrogateCalibrator::new(&model, flat)
    .unwrap()
    .calibrate(None)
    .unwrap();
  assert!(!recovered(&misread.params), "{:?}", misread.params);
}

#[test]
fn a_surface_off_the_grid_names_the_axis_the_index_and_both_values() {
  let model = HestonNn::new(&Device::Cpu, &Deterministic::new(7)).unwrap();
  let maturities = grid::MATURITIES.to_vec();
  let strikes: Vec<f64> = heston::STRIKES.iter().rev().map(|k| k * 100.0).collect();
  let surface = |strikes: Vec<f64>, maturities: Vec<f64>| {
    let shape = (maturities.len(), strikes.len());
    ImpliedVolSurface::from_iv_grid(
      strikes,
      maturities,
      vec![100.0; shape.0],
      Array2::from_elem(shape, 0.2),
    )
  };
  let on_grid =
    SurrogateCalibrator::from_surface(&model, &surface(strikes.clone(), maturities.clone()), 100.0);
  assert!(on_grid.is_ok());
  let mut wrong_strikes = strikes.clone();
  wrong_strikes[2] *= 1.01;
  let mut wrong_maturities = maturities.clone();
  wrong_maturities[5] = 1.6;
  for (bad, axis, got, want) in [
    (
      surface(wrong_strikes.clone(), maturities.clone()),
      "strikes[2]",
      wrong_strikes[2],
      strikes[2],
    ),
    (
      surface(strikes.clone(), wrong_maturities),
      "maturities[5]",
      1.6,
      1.5,
    ),
  ] {
    let message = format!(
      "{:#}",
      SurrogateCalibrator::from_surface(&model, &bad, 100.0).unwrap_err()
    );
    assert!(
      message.contains(axis)
        && message.contains(&format!("{got:?}"))
        && message.contains(&format!("{want:?}")),
      "{message}"
    );
  }
  assert!(
    SurrogateCalibrator::from_surface(&model, &surface(strikes, maturities), f64::NAN).is_err()
  );
}

#[test]
fn input_validation_rejects_mismatched_shapes() {
  let model = trained_heston(9);
  assert!(SurrogateCalibrator::new(&model, vec![0.2; 10]).is_err());
  let calibrator = SurrogateCalibrator::new(&model, vec![0.2; heston::OUTPUT_DIM]).unwrap();
  assert!(calibrator.with_weights(vec![1.0; 3]).is_err());
  let calibrator = SurrogateCalibrator::new(&model, vec![0.2; heston::OUTPUT_DIM]).unwrap();
  assert!(calibrator.with_initial(vec![0.0; 2]).is_err());
  let nan = {
    let mut m = vec![0.2; heston::OUTPUT_DIM];
    m[3] = f64::NAN;
    m
  };
  assert!(SurrogateCalibrator::new(&model, nan).is_err());
  let _ = Array2::<f32>::zeros((1, 1));
}

#[test]
fn residuals_and_jacobian_borrow_one_prediction_until_the_next_point() {
  let model = trained_heston(5);
  let fit = SurrogateCalibrator::new(&model, vec![0.2; heston::OUTPUT_DIM]).unwrap();
  let (lb, ub) = fit.bounds();
  let weights = std::array::from_fn::<_, { heston::OUTPUT_DIM }, _>(|k| k as f64 / 31.0);
  let mut problem = Problem {
    model: &model,
    market: &fit.market,
    weights: &weights,
    lb,
    ub,
    x: Array1::zeros(heston::INPUT_DIM),
    cache: OnceCell::new(),
  };

  for point in [0.0, 0.75, -0.5, 0.0] {
    problem.set_params(Array1::from_elem(heston::INPUT_DIM, point).view());
    assert!(problem.cache.get().is_none());
    let (surface, jacobian) = model
      .nn()
      .predict_surface_with_jacobian(&problem.theta())
      .unwrap();
    let residuals = problem.residuals().unwrap();
    let cached = problem.evaluate().unwrap();
    assert!(std::ptr::eq(cached, problem.evaluate().unwrap()));
    assert_eq!(cached.0, surface);
    assert_eq!(cached.1, jacobian);
    let scaled = problem.jacobian().unwrap();
    for (k, &weight) in weights.iter().enumerate() {
      assert_eq!(residuals[k], weight * (f64::from(surface[k]) - 0.2));
      for j in 0..heston::INPUT_DIM {
        let span = problem.ub[j] - problem.lb[j];
        assert_eq!(
          scaled[[k, j]],
          weight * f64::from(jacobian[[k, j]]) * 0.5 * span
        );
      }
    }

    problem.set_params(Array1::from_elem(heston::INPUT_DIM, f64::NAN).view());
    assert!(problem.evaluate().is_none());
    assert!(problem.cache.get().is_none());
  }
}

#[test]
fn masking_requires_at_least_one_observed_quote_before_solving() -> Result<()> {
  let model = HestonNn::with_hidden(&Device::Cpu, 4, &Deterministic::new(7))?;
  let calibrator = SurrogateCalibrator::new(&model, vec![0.2; heston::OUTPUT_DIM])?;
  let mut weights = vec![0.0; heston::OUTPUT_DIM];
  assert!(calibrator.clone().with_weights(weights.clone()).is_err());
  weights[3] = 0.1;
  calibrator.with_weights(weights)?;
  Ok(())
}
