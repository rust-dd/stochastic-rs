use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::*;

#[test]
fn ukf_tracks_linear_random_walk() {
  let n = 200usize;
  let mut dist = SimdNormal::<f64>::new(0.0, 0.5).seeded(&Deterministic::new(1));
  let mut steps = vec![0.0_f64; n];
  dist.fill_slice(&mut steps);
  let mut obs_noise = SimdNormal::<f64>::new(0.0, 0.3).seeded(&Deterministic::new(2));
  let mut obs_eps = vec![0.0_f64; n];
  obs_noise.fill_slice(&mut obs_eps);
  let mut x_true = vec![0.0_f64; n];
  for i in 1..n {
    x_true[i] = x_true[i - 1] + steps[i];
  }
  let observations: Vec<f64> = (0..n).map(|i| x_true[i] + obs_eps[i]).collect();

  let mut state = UkfState {
    mean: Array1::from(vec![0.0_f64]),
    covariance: Array2::from_shape_vec((1, 1), vec![1.0_f64]).unwrap(),
  };
  let q = Array2::from_shape_vec((1, 1), vec![0.25_f64]).unwrap();
  let r = Array2::from_shape_vec((1, 1), vec![0.09_f64]).unwrap();
  let transition = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
  let measurement = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
  let mut errs = 0.0_f64;
  for t in 0..n {
    let y = Array1::from(vec![observations[t]]);
    state = unscented_kalman_step(
      &state,
      transition,
      measurement,
      q.view(),
      r.view(),
      y.view(),
      UkfTuning::default(),
    )
    .unwrap();
    errs += (state.mean[0] - x_true[t]).abs();
  }
  let mean_err = errs / n as f64;
  assert!(mean_err < 0.5, "mean error {mean_err}");
}

#[test]
fn ukf_handles_two_dimensional_state() {
  let mut state = UkfState {
    mean: Array1::from(vec![0.0_f64, 0.0]),
    covariance: Array2::from_shape_vec((2, 2), vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
  };
  let q = Array2::from_shape_vec((2, 2), vec![0.1_f64, 0.0, 0.0, 0.1]).unwrap();
  let r = Array2::from_shape_vec((1, 1), vec![0.5_f64]).unwrap();
  let transition = |x: ArrayView1<f64>| Array1::from(vec![x[0] + x[1], x[1]]);
  let measurement = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
  for t in 0..50 {
    let y = Array1::from(vec![t as f64 * 0.5]);
    state = unscented_kalman_step(
      &state,
      transition,
      measurement,
      q.view(),
      r.view(),
      y.view(),
      UkfTuning::default(),
    )
    .unwrap();
    assert!(state.mean.iter().all(|v| v.is_finite()));
  }
}

#[test]
fn three_observations_of_two_states_match_the_linear_update() {
  let prior = UkfState::new(Array1::zeros(2), Array2::eye(2));
  let state = unscented_kalman_step(
    &prior,
    |x| x.to_owned(),
    |x| ndarray::array![x[0], x[1], x[0] + x[1]],
    Array2::zeros((2, 2)).view(),
    Array2::eye(3).view(),
    ndarray::array![1.0, 2.0, 3.0].view(),
    UkfTuning::default().with_alpha(1.0),
  )
  .unwrap();
  // With unit prior and noise, the posterior precision is I + HᵀH and Hᵀy is [4, 5].
  let mean = ndarray::array![7.0, 11.0] / 8.0;
  let covariance = ndarray::array![[3.0, -1.0], [-1.0, 3.0]] / 8.0;
  let tolerance = 32.0 * f64::EPSILON;
  assert!((&state.mean - mean).iter().all(|v| v.abs() < tolerance));
  assert!(
    (&state.covariance - covariance)
      .iter()
      .all(|v| v.abs() < tolerance)
  );
}

#[test]
fn a_nonlinear_innovation_uses_fresh_sigma_points_in_order() {
  let prior = UkfState::new(ndarray::array![2.0], ndarray::array![[4.0]]);
  let calls = std::cell::Cell::new(0);
  let check = |x: f64| {
    let i = calls.get();
    let spread = 4.5_f64.sqrt();
    let expected = [2.0, 4.0, 0.0, 3.0, 3.0 + spread, 3.0 - spread][i];
    assert!((x - expected).abs() < 8.0 * f64::EPSILON);
    calls.set(i + 1);
  };
  let state = unscented_kalman_step(
    &prior,
    |x| {
      check(x[0]);
      ndarray::array![x[0] + 1.0]
    },
    |x| {
      check(x[0]);
      ndarray::array![x[0].powi(2)]
    },
    ndarray::array![[0.5]].view(),
    ndarray::array![[1.0]].view(),
    ndarray::array![18.0].view(),
    UkfTuning::default().with_alpha(1.0),
  )
  .unwrap();
  // For X ~ N(3, 4.5), E[X²] = 13.5, Var(X²) + R = 203.5, Cov(X, X²) = 27.
  let gain = 27.0 / 203.5;
  assert_eq!(calls.get(), 6);
  assert!((state.mean[0] - (3.0 + gain * 4.5)).abs() < 32.0 * f64::EPSILON);
  assert!((state.covariance[[0, 0]] - (4.5 - gain * 27.0)).abs() < 32.0 * f64::EPSILON);
  assert!(spd_cholesky_lower(state.covariance.view()).is_some());
}

#[test]
fn a_prior_covariance_without_a_cholesky_factor_is_singular() {
  let prior = UkfState {
    mean: Array1::from(vec![0.0_f64, 0.0]),
    covariance: Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 1.0]).unwrap(),
  };
  let q = Array2::<f64>::eye(2);
  let r = Array2::<f64>::eye(1);
  let y = Array1::from(vec![0.0_f64]);
  let identity = |x: ArrayView1<f64>| x.to_owned();
  let first = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
  let err = unscented_kalman_step(
    &prior,
    identity,
    first,
    q.view(),
    r.view(),
    y.view(),
    UkfTuning::default(),
  )
  .unwrap_err();
  assert_eq!(err, StatsError::Singular("prior covariance"));
}

#[test]
fn a_tuning_outside_its_range_panics_in_the_predicate_form() {
  let default = UkfTuning::default();
  let cases = [
    (
      UkfTuning {
        alpha: f64::NAN,
        ..default
      },
      "tuning.alpha must satisfy `tuning.alpha.is_finite()`, got tuning.alpha = NaN",
    ),
    (
      UkfTuning {
        alpha: 0.0,
        ..default
      },
      "tuning.alpha must satisfy `tuning.alpha > 0.0`, got tuning.alpha = 0.0",
    ),
    (
      UkfTuning {
        beta: f64::INFINITY,
        ..default
      },
      "tuning.beta must satisfy `tuning.beta.is_finite()`, got tuning.beta = inf",
    ),
    (
      UkfTuning {
        kappa: f64::NAN,
        ..default
      },
      "tuning.kappa must satisfy `tuning.kappa.is_finite()`, got tuning.kappa = NaN",
    ),
    (
      UkfTuning {
        kappa: -2.0,
        ..default
      },
      "n + tuning.kappa must satisfy `n + tuning.kappa > 0.0`, got n + tuning.kappa = 0.0, n = 2",
    ),
    (
      UkfTuning {
        alpha: 1e-9,
        ..default
      },
      "n + lambda must satisfy `(n + lambda).is_finite() && n + lambda > 0.0`, got n + lambda = 0.0, lambda = -2.0, n = 2",
    ),
    (
      UkfTuning {
        alpha: 1e155,
        ..default
      },
      "n + lambda must satisfy `(n + lambda).is_finite() && n + lambda > 0.0`, got n + lambda = inf, lambda = inf, n = 2",
    ),
  ];
  for (tuning, message) in cases {
    let payload = std::panic::catch_unwind(|| {
      let prior = UkfState {
        mean: Array1::from(vec![0.0_f64, 0.0]),
        covariance: Array2::<f64>::eye(2),
      };
      let identity = |x: ArrayView1<f64>| x.to_owned();
      let first = |x: ArrayView1<f64>| Array1::from(vec![x[0]]);
      let (q, r) = (Array2::<f64>::eye(2), Array2::<f64>::eye(1));
      let y = Array1::from(vec![0.5_f64]);
      let _ = unscented_kalman_step(
        &prior,
        identity,
        first,
        q.view(),
        r.view(),
        y.view(),
        tuning,
      );
    })
    .expect_err("the step accepted an invalid tuning");
    let text = payload
      .downcast_ref::<String>()
      .cloned()
      .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
      .expect("a text panic payload");
    assert_eq!(text, message);
  }
}

#[test]
fn a_singular_innovation_covariance_is_singular() {
  let prior = UkfState {
    mean: Array1::from(vec![0.0_f64]),
    covariance: Array2::from_shape_vec((1, 1), vec![1.0]).unwrap(),
  };
  let q = Array2::<f64>::zeros((1, 1));
  let r = Array2::<f64>::zeros((1, 1));
  let y = Array1::from(vec![0.0_f64]);
  let identity = |x: ArrayView1<f64>| x.to_owned();
  let constant = |_: ArrayView1<f64>| Array1::from(vec![1.0_f64]);
  let err = unscented_kalman_step(
    &prior,
    identity,
    constant,
    q.view(),
    r.view(),
    y.view(),
    UkfTuning::default(),
  )
  .unwrap_err();
  assert_eq!(err, StatsError::Singular("innovation covariance"));
}

#[test]
fn additive_process_noise_matches_the_scalar_kalman_update() {
  let prior = UkfState::new(ndarray::array![0.0], ndarray::array![[1.0]]);
  for q in [0.0, 1.0, 3.0] {
    let state = unscented_kalman_step(
      &prior,
      |x| x.to_owned(),
      |x| x.to_owned(),
      ndarray::array![[q]].view(),
      ndarray::array![[1.0]].view(),
      ndarray::array![1.0].view(),
      UkfTuning::default(),
    )
    .unwrap();
    let expected = (1.0 + q) / (2.0 + q);
    assert!((state.mean[0] - expected).abs() < 16.0 * f64::EPSILON);
    assert!((state.covariance[[0, 0]] - expected).abs() < 16.0 * f64::EPSILON);
  }
}

#[test]
fn correlated_process_noise_updates_an_unobserved_state() {
  let prior = UkfState::new(Array1::zeros(2), Array2::eye(2));
  let state = unscented_kalman_step(
    &prior,
    |x| x.to_owned(),
    |x| ndarray::array![x[0]],
    ndarray::array![[2.0, 1.0], [1.0, 1.0]].view(),
    ndarray::array![[1.0]].view(),
    ndarray::array![4.0].view(),
    UkfTuning::default().with_alpha(1.0),
  )
  .unwrap();
  // P⁻Hᵀ = [3, 1]ᵀ and S = 4, so the covariance correction is [3, 1]ᵀ[3, 1] / 4.
  let expected = ndarray::array![[0.75, 0.25], [0.25, 1.75]];
  assert!(
    (&state.mean - ndarray::array![3.0, 1.0])
      .iter()
      .all(|v| v.abs() < 1e-14)
  );
  assert!(
    (&state.covariance - expected)
      .iter()
      .all(|v| v.abs() < 1e-14)
  );
}

#[test]
fn a_deterministic_transition_can_collapse_the_predicted_variance() {
  let prior = UkfState::new(Array1::zeros(1), Array2::eye(1));
  let state = unscented_kalman_step(
    &prior,
    |_| ndarray::array![5.0],
    |x| x.to_owned(),
    Array2::zeros((1, 1)).view(),
    Array2::eye(1).view(),
    ndarray::array![9.0].view(),
    UkfTuning::default().with_alpha(1.0),
  )
  .unwrap();
  assert_eq!(state.mean[0], 5.0);
  assert_eq!(state.covariance[[0, 0]], 0.0);
}

#[test]
fn an_indefinite_prediction_cannot_supply_measurement_points() {
  let prior = UkfState::new(Array1::zeros(2), Array2::eye(2));
  let err = unscented_kalman_step(
    &prior,
    |x| x.to_owned(),
    |_| panic!("invalid prediction reached the measurement"),
    ndarray::array![[0.0, 2.0], [2.0, 0.0]].view(),
    Array2::eye(1).view(),
    ndarray::array![0.0].view(),
    UkfTuning::default(),
  )
  .unwrap_err();
  assert_eq!(err, StatsError::Singular("predicted covariance"));
}
