use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::LossMetric;
use crate::QuantError;
use crate::calibration::CalibrationOptions;
use crate::traits::CalibrationResult;
use crate::traits::Calibrator;

#[test]
fn test_empirical_wasserstein_1_matches_simple_case() {
  let a = vec![1.0, 2.0, 3.0];
  let b = vec![2.0, 3.0, 4.0];
  let w1 = empirical_wasserstein_1(&a, &b);
  assert!((w1 - 1.0).abs() < 1e-12);
}

fn slices(maturities: &[f64]) -> Vec<RBergomiMarketSlice> {
  let truth = RBergomiParams {
    hurst: 0.12,
    rho: -0.72,
    eta: 1.6,
    xi0: RBergomiXi0::Constant(0.04),
  };
  let slice = |(i, &tau): (usize, &f64)| RBergomiMarketSlice {
    tau,
    terminal_samples: simulate_rbergomi_terminal_samples(
      &truth,
      100.0,
      0.01,
      0.0,
      tau,
      512,
      96,
      12,
      &Deterministic::new(7_777 + i as u64),
    ),
  };
  maturities.iter().enumerate().map(slice).collect()
}

fn start() -> RBergomiParams {
  RBergomiParams {
    hurst: 0.30,
    rho: -0.10,
    eta: 0.80,
    xi0: RBergomiXi0::Constant(0.02),
  }
}

fn config() -> RBergomiCalibrationConfig {
  RBergomiCalibrationConfig {
    n_paths: 512,
    steps_per_year: 96,
    msoe_terms: 12,
    learning_rate: 0.08,
    finite_diff_eps: 5e-3,
    adam_beta1: 0.9,
    adam_beta2: 0.99,
    adam_eps: 1e-8,
    stop_loss: None,
    improvement_tol: 1e-5,
  }
}

#[test]
fn test_rbergomi_calibration_reduces_loss_on_synthetic_data() {
  let options = CalibrationOptions::default()
    .with_max_iterations(12)
    .with_record_history(true);
  let calibrator = RBergomiCalibrator::new(
    100.0,
    0.01,
    0.0,
    start(),
    slices(&[0.25, 0.5, 1.0]),
    config(),
  )
  .with_seed(Deterministic::new(123_456))
  .with_options(options);
  let fit = calibrator.calibrate(None).unwrap();
  let first = &fit.history[0];
  assert_eq!(first.iteration, 0);
  assert_eq!(first.params.hurst, start().projected().hurst);
  assert_eq!(first.residuals.len(), 3);
  let initial = first.loss.get(LossMetric::Mse);
  let w1 = fit.loss.get(LossMetric::Mse);
  assert!(w1 <= initial, "W1 {w1} against {initial} at the start");
  assert_eq!(fit.rmse(), w1.abs().sqrt());
  assert!(fit.iterations.is_some_and(|n| n <= 12));
  assert!(fit.params.hurst > 0.0 && fit.params.hurst < 0.5);
  assert!(fit.params.rho.abs() < 1.0 && fit.params.eta > 0.0);
  assert!(matches!(fit.params.xi0, RBergomiXi0::Constant(x) if x > 0.0));
  let replay = calibrator.calibrate(None).unwrap();
  assert_eq!(
    replay.history.len(),
    fit.history.len(),
    "one trail per call"
  );
}

#[test]
fn the_start_and_the_slices_are_data() {
  let calibrator = RBergomiCalibrator::new(100.0, 0.01, 0.0, start(), slices(&[0.5]), config());
  let bad_start = RBergomiParams {
    hurst: 0.7,
    ..start()
  };
  let err = calibrator.calibrate(Some(bad_start)).unwrap_err();
  assert!(
    matches!(
      err,
      QuantError::InvalidInput {
        what: "RBergomiParams.hurst",
        ..
      }
    ),
    "{err}"
  );
  let mut empty = calibrator.clone();
  empty.market_slices.clear();
  assert_eq!(
    empty.calibrate(None).unwrap_err(),
    QuantError::InsufficientData {
      what: "market slices",
      needed: 1,
      got: 0
    }
  );
  let mut nan = calibrator;
  nan.market_slices[0].terminal_samples[3] = f64::NAN;
  assert!(matches!(
    nan.calibrate(None).unwrap_err(),
    QuantError::InvalidInput {
      what: "RBergomiMarketSlice.terminal_samples",
      ..
    }
  ));
}

/// One short slice on few paths: a stop needs a step or two, not a converged fit.
fn quick(config: RBergomiCalibrationConfig) -> RBergomiCalibrator {
  let config = RBergomiCalibrationConfig {
    n_paths: 256,
    steps_per_year: 48,
    ..config
  };
  RBergomiCalibrator::new(100.0, 0.01, 0.0, start(), slices(&[0.25]), config)
}

#[test]
fn converged_is_a_stop_on_the_fits_own_criterion_and_the_message_names_it() {
  let loose = RBergomiCalibrationConfig {
    improvement_tol: 1e9,
    ..config()
  };
  let fit = quick(loose).calibrate(None).unwrap();
  assert!(fit.converged, "{:?}", fit.message);
  assert_eq!(
    fit.message.as_deref(),
    Some("improvement below improvement_tol")
  );
  let reached = RBergomiCalibrationConfig {
    stop_loss: Some(1e9),
    ..config()
  };
  let fit = quick(reached).calibrate(None).unwrap();
  assert!(fit.converged, "{:?}", fit.message);
  assert_eq!(fit.message.as_deref(), Some("loss reached stop_loss"));
  let strict = RBergomiCalibrationConfig {
    improvement_tol: 0.0,
    ..config()
  };
  let capped = CalibrationOptions::default().with_max_iterations(1);
  let fit = quick(strict).with_options(capped).calibrate(None).unwrap();
  assert!(!fit.converged, "{:?}", fit.message);
  let cap = stochastic_rs_stats::optim::SolverStop::IterationCap.words();
  assert_eq!(fit.message.as_deref(), Some(cap));
}

/// A loop no step of which lowers the loss has stalled short of both its criteria.
#[test]
fn a_stalled_loop_and_a_capped_one_say_the_fits_shared_words() {
  use stochastic_rs_stats::optim::SolverStop;

  use super::calibrator::Exit;
  assert_eq!(Exit::NoDescent.message(), "no numerical progress");
  assert_eq!(Exit::NoDescent.message(), SolverStop::NoProgress.words());
  assert_eq!(Exit::Cap.message(), SolverStop::IterationCap.words());
}

#[test]
fn a_knob_adam_cannot_read_is_unsupported() {
  let capped = || CalibrationOptions::default().with_max_iterations(1);
  let pull = crate::calibration::Regularization::uniform(vec![0.0; 4], 1.0);
  for (options, what) in [
    (capped().with_tolerance(1e-6), "tolerance"),
    (capped().with_patience(5), "patience"),
    (
      capped().with_loss_metrics(&[LossMetric::Mae]),
      "loss_metrics",
    ),
    (capped().with_regularization(pull), "regularization"),
  ] {
    let err = quick(config())
      .with_options(options)
      .calibrate(None)
      .unwrap_err();
    assert_eq!(err, QuantError::Unsupported { what });
  }
}

#[test]
#[should_panic(
  expected = "config.n_paths must satisfy `config.n_paths > 0`, got config.n_paths = 0"
)]
fn a_zero_path_count_panics() {
  let config = RBergomiCalibrationConfig {
    n_paths: 0,
    ..config()
  };
  let _ = RBergomiCalibrator::new(100.0, 0.01, 0.0, start(), Vec::new(), config);
}

/// `scipy.stats.wasserstein_distance` 1.17 is the oracle: the integral of `|F⁻¹ − G⁻¹|` over the
/// two empirical quantile functions, for equal sizes the module doc's order-statistic mean.
#[test]
fn wasserstein_1_is_the_distance_between_the_two_empirical_measures() {
  for (x, y, want) in [
    (vec![0.0, 10.0], vec![1.0, 9.0], 1.0),
    (
      vec![3.0, -1.0, 4.0, 1.5, 9.0],
      vec![2.0, 7.0, 1.0, 8.0, -2.5],
      1.4,
    ),
    (vec![0.0, 1.0, 3.0], vec![5.0, 6.0], 4.166666666666667),
    (
      vec![1.0, 2.0, 4.0, 8.0],
      vec![0.5, 1.5, 2.5, 3.5, 5.0, 13.0],
      1.5,
    ),
    (vec![2.0], vec![1.0, 2.0, 6.0], 1.6666666666666667),
  ] {
    let (got, swapped) = (
      empirical_wasserstein_1(&x, &y),
      empirical_wasserstein_1(&y, &x),
    );
    assert!((got - want).abs() < 1e-14, "{x:?}, {y:?}: {got} vs {want}");
    assert!((swapped - want).abs() < 1e-14, "{y:?}, {x:?}: {swapped}");
  }
}

#[test]
fn wasserstein_1_is_nan_for_a_sample_that_is_not_finite_or_is_missing() {
  let finite = [1.0, 9.0];
  for bad in [
    vec![0.0, f64::NAN, 10.0],
    vec![0.0, -f64::NAN, 10.0],
    vec![0.0, f64::INFINITY],
    vec![f64::NEG_INFINITY, 0.0],
    vec![],
  ] {
    assert!(empirical_wasserstein_1(&bad, &finite).is_nan(), "{bad:?}");
    assert!(empirical_wasserstein_1(&finite, &bad).is_nan(), "{bad:?}");
  }
}

#[test]
fn the_calibrator_holds_its_slices_in_maturity_order() {
  let calibrator = RBergomiCalibrator::new(
    100.0,
    0.01,
    0.0,
    start(),
    slices(&[0.5, 0.25, 1.0]),
    config(),
  );
  let taus = calibrator
    .market_slices()
    .iter()
    .map(|slice| slice.tau)
    .collect::<Vec<f64>>();
  assert_eq!(taus, [0.25, 0.5, 1.0]);
}

/// A single leg with its own signed history and direct curve lookups.
fn reference_terminal(
  params: &RBergomiParams,
  engine: &simulation::MsoeEngine,
  seed: u64,
  sign: f64,
) -> f64 {
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  let stream = Deterministic::new(seed);
  let mut normal = SimdNormal::new(0.0, 1.0).seeded(&stream);
  let mut history = ndarray::Array1::<f64>::zeros(engine.terms());
  let mut z = ndarray::Array1::zeros(engine.dim());
  let mut xi = ndarray::Array1::zeros(engine.dim());
  let mut spot = 100.0;
  let mut variance = params.xi0.value(0.0);
  let orth = (1.0 - params.rho * params.rho).sqrt();
  for (i, &moment) in engine.second_moment.iter().enumerate() {
    for v in &mut z {
      *v = normal.sample();
    }
    engine.transform(z.as_slice().unwrap(), xi.as_slice_mut().unwrap());
    let perp = normal.sample() * engine.dt.sqrt();
    let shock = params.rho * (sign * xi[0]) + orth * (sign * perp);
    spot *= ((0.03 - 0.01 - 0.5 * variance) * engine.dt + variance.sqrt() * shock).exp();
    let mut past = 0.0;
    for (k, &y) in history.iter().enumerate() {
      past += engine.weights[k] * y;
    }
    let driver = sign * xi[engine.dim() - 1] + (2.0 * params.hurst).sqrt() * past;
    let forward = params.xi0.value((i + 1) as f64 * engine.dt);
    variance =
      (forward * (params.eta * driver - 0.5 * params.eta * params.eta * moment).exp()).max(XI0_MIN);
    for (k, y) in history.iter_mut().enumerate() {
      *y = engine.decay[k] * (*y + sign * xi[k + 1]);
    }
  }
  spot
}

#[test]
fn mirrored_paths_replay_each_signed_history_and_keep_common_random_numbers() {
  use stochastic_rs_core::simd_rng::SeedExt;

  for (steps, terms, xi0) in [
    (2, 2, RBergomiXi0::Constant(0.04)),
    (
      16,
      5,
      RBergomiXi0::PiecewiseConstant {
        maturities: vec![0.0, 0.25, 0.5, 1.0],
        values: vec![0.04, 0.08, 0.015],
      },
    ),
    (
      37,
      12,
      RBergomiXi0::NelsonSiegel {
        beta0: 0.035,
        beta1: -0.02,
        beta2: 0.03,
        tau: 0.2,
      },
    ),
  ] {
    let params = RBergomiParams {
      rho: -0.72,
      eta: 1.5,
      hurst: 0.12,
      xi0,
    };
    let engine = simulation::MsoeEngine::new(params.hurst, 1.0 / steps as f64, 1.0, steps, terms);
    let stream = Deterministic::new(73);
    let singles = stream.clone();
    let pairs = stream.clone();
    let pool = |n| {
      rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
    };
    let one = pool(1);
    let many = pool(4);
    for _ in 0..2 {
      let seed = stream.next_seed();
      let paths = one.install(|| {
        simulate_rbergomi_terminal_samples(
          &params, 100.0, 0.03, 0.01, 1.0, 131, steps, terms, &singles,
        )
      });
      let mirrored = many.install(|| {
        simulate_rbergomi_antithetic_pairs(
          &params,
          (100.0, 0.03, 0.01, 1.0),
          131,
          steps,
          terms,
          &pairs,
        )
      });
      for (i, (&spot, &[up, down])) in paths.iter().zip(&mirrored).enumerate() {
        let path_seed = seed.wrapping_add(0xD134_2543_DE82_EF95_u64.wrapping_mul(i as u64 + 1));
        assert_eq!(spot.to_bits(), up.to_bits());
        for (sign, actual) in [(1.0, up), (-1.0, down)] {
          let expected = reference_terminal(&params, &engine, path_seed, sign);
          assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "i={i} sign={sign} steps={steps}"
          );
        }
      }
    }
  }
}

#[test]
fn non_finite_trials_have_no_terminal_law_or_wasserstein_loss() {
  let mut cfg = config();
  cfg.n_paths = 4;
  cfg.steps_per_year = 4;
  cfg.msoe_terms = 2;
  let market = [0.25, 0.5].map(|tau| RBergomiMarketSlice {
    tau,
    terminal_samples: vec![95.0, 105.0],
  });
  let cal = RBergomiCalibrator::new(100.0, 0.01, 0.0, start(), market.to_vec(), cfg)
    .with_seed(Deterministic::new(7));
  for xi0 in [
    RBergomiXi0::Constant(0.04),
    RBergomiXi0::PiecewiseConstant {
      maturities: vec![0.0, 1.0, 2.0],
      values: vec![0.02, 0.08],
    },
    RBergomiXi0::NelsonSiegel {
      beta0: 0.04,
      beta1: 0.01,
      beta2: 0.01,
      tau: 0.5,
    },
  ] {
    let p = RBergomiParams { xi0, ..start() };
    assert!(cal.loss(&p).0.is_finite());
    for axis in 0..p.flattened_len() {
      for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = p.flatten();
        x[axis] = bad;
        let mut trial = p.clone();
        trial.assign_flattened(&x);
        let (loss, by_tenor) = cal.loss(&trial);
        assert!(loss.is_nan(), "{trial:?} gave {loss}");
        assert_eq!(by_tenor.len(), 2);
        assert!(by_tenor.iter().all(|(_, v)| v.is_nan()));
        let pairs = simulate_rbergomi_antithetic_pairs(
          &trial,
          (100.0, 0.01, 0.0, 0.5),
          3,
          4,
          2,
          &Deterministic::new(7),
        );
        assert_eq!(pairs.len(), 3);
        assert!(pairs.iter().flatten().all(|v| v.is_nan()));
      }
    }
  }
}

#[test]
fn a_nan_in_a_forward_variance_curve_survives_its_floor() {
  let curve = RBergomiXi0::Constant(f64::NAN);
  assert!(curve.value(0.0).is_nan());
  let curve = RBergomiXi0::NelsonSiegel {
    beta0: 0.1,
    beta1: 0.2,
    beta2: 0.1,
    tau: f64::NAN,
  };
  assert!(curve.value(0.5).is_nan());
}

#[test]
fn an_invalid_live_model_still_uses_one_path_seed() {
  let draw = |seed: &Deterministic, eta| {
    let params = RBergomiParams { eta, ..start() };
    simulate_rbergomi_terminal_samples(&params, 100.0, 0.01, 0.0, 0.5, 4, 4, 2, seed)
  };
  let a = Deterministic::new(73);
  let b = Deterministic::new(73);
  assert!(draw(&a, f64::NAN).iter().all(|v| v.is_nan()));
  assert!(draw(&b, 0.4).iter().all(|v| v.is_finite()));
  assert_eq!(draw(&a, 0.4), draw(&b, 0.4));
}

#[test]
fn a_bad_fou_estimate_cannot_supply_a_finite_start() {
  let fit = (f64::INFINITY, f64::NAN, f64::NAN, 1.0).into();
  let params = RBergomiParams::seed_from_fou(fit);
  assert!(params.hurst.is_nan());
  assert!(params.eta.is_nan());
  assert!(params.xi0.value(0.0).is_nan());
}
