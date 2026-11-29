use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::diffusion::fou::Fou;

use super::*;
use crate::traits::ProcessExt;

fn bounded_problem() -> WhittleProblem {
  WhittleProblem {
    pgram: vec![0.1; 16],
    gamma: vec![0.1; 32],
    m: 72,
    n: 32,
    psi: 1e-5,
    k_trunc: 20,
    j_max: 5,
    lower: vec![0.005, 0.01],
    upper: vec![0.495, 12.0],
  }
}

#[test]
fn bounded_whittle_cost_and_gradient_use_feasible_parameters() {
  let problem = bounded_problem();
  for (outside, boundary) in [
    (vec![0.6, 1.0], vec![0.495, 1.0]),
    (vec![-0.1, 1.0], vec![0.005, 1.0]),
    (vec![0.3, 15.0], vec![0.3, 12.0]),
  ] {
    assert_eq!(problem.eval(&outside), problem.eval(&boundary));
    let expected = problem.gradient(&boundary).unwrap();
    assert!(expected.iter().any(|value| value.abs() > 1e-6));
    assert_eq!(problem.gradient(&outside).unwrap(), expected);
  }
}

#[test]
fn bounded_whittle_refinement_returns_feasible_parameters_and_cost() {
  let problem = bounded_problem();
  for initial in [[0.2, 1.0], [0.6, 15.0], [-0.1, -1.0]] {
    let (at, cost, _) = run_lbfgs(&problem, &initial);
    assert!((problem.lower[0]..=problem.upper[0]).contains(&at[0]));
    assert!((problem.lower[1]..=problem.upper[1]).contains(&at[1]));
    assert!(cost.is_finite());
    assert_eq!(cost, problem.eval(&at));
  }
}

fn simulate_log_rv(true_h: f64, m: usize, n_days: usize, delta: f64, seed: u64) -> Vec<f64> {
  simulate_log_rv_from(true_h, m, n_days, delta, (seed, 0x7717))
}

/// Log RV of `m` returns a day on a fractional OU log variance, from a seed for each.
fn simulate_log_rv_from(
  true_h: f64,
  m: usize,
  n_days: usize,
  delta: f64,
  (seed, returns): (u64, u64),
) -> Vec<f64> {
  let fou = Fou::new(
    true_h,
    0.001,
    -3.2,
    1.0,
    n_days + 1,
    Some(-3.2),
    Some(n_days as f64 * delta),
    Deterministic::new(seed),
  );
  let log_vol_sq: Array1<f64> = fou.sample();
  let mut log_rv = vec![0.0_f64; n_days];
  let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(returns));
  for day in 0..n_days {
    let sigma = log_vol_sq[day].exp().sqrt();
    let dt = delta / m as f64;
    let mut rv = 0.0;
    for _ in 0..m {
      let z = normals.sample();
      rv += (sigma * dt.sqrt() * z).powi(2);
    }
    log_rv[day] = rv.max(1e-20).ln();
  }
  log_rv
}

/// Log RV of `m` returns a day at the day's first value of a fractional OU log variance sampled
/// on the returns' grid.
fn simulate_held_log_rv(true_h: f64, m: usize, n_days: usize, delta: f64, seed: u64) -> Vec<f64> {
  let fou = Fou::new(
    true_h,
    0.001,
    -3.2,
    1.0,
    n_days * m + 1,
    Some(-3.2),
    Some(n_days as f64 * delta),
    Deterministic::new(seed),
  );
  let log_variance: Array1<f64> = fou.sample();
  let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(0x7717 + seed));
  let dt = delta / m as f64;
  let day = |day: usize| {
    let squares = (0..m).map(|_| normals.sample().powi(2)).sum::<f64>();
    (log_variance[day * m].exp() * dt * squares).ln()
  };
  (0..n_days).map(day).collect()
}

#[test]
fn estimate_h_from_simulated_rv() {
  let true_h = 0.3_f64;
  let log_rv = simulate_log_rv(true_h, 72, 500, 1.0 / 250.0, 42);
  let result = Whittle::new(72, 1.0 / 250.0)
    .fit(ArrayView1::from(&log_rv))
    .unwrap();
  assert!(
    (result.hurst - true_h).abs() < 0.1,
    "H={:.3}, true={true_h}",
    result.hurst
  );
}

#[test]
fn rough_vs_smooth_distinguished() {
  let whittle = Whittle::new(72, 1.0 / 250.0);
  let log_rv_rough = simulate_log_rv(0.1, 72, 500, 1.0 / 250.0, 77);
  let log_rv_smooth = simulate_log_rv(0.45, 72, 500, 1.0 / 250.0, 88);
  let h_rough = whittle.fit(ArrayView1::from(&log_rv_rough)).unwrap().hurst;
  let h_smooth = whittle.fit(ArrayView1::from(&log_rv_smooth)).unwrap().hurst;
  assert!(
    h_rough < h_smooth,
    "rough H={h_rough:.3} should be < smooth H={h_smooth:.3}"
  );
}

/// `fit` is the estimator's one entry; the `HurstEstimator` trait is for path self-similarity,
/// not latent volatility.
#[test]
fn fit_reports_the_fukasawa_estimate_and_rejects_short_or_non_finite_data() {
  let whittle = Whittle::new(72, 1.0 / 250.0);
  let short = Array1::<f64>::linspace(-1.0, 1.0, 10);
  assert_eq!(
    whittle.fit(short.view()).unwrap_err(),
    StatsError::InsufficientData {
      needed: 30,
      got: 10
    }
  );
  let mut with_nan = Array1::<f64>::linspace(-1.0, 1.0, 40);
  with_nan[5] = f64::NAN;
  assert!(matches!(
    whittle.fit(with_nan.view()),
    Err(StatsError::InvalidObservation { index: 5, .. })
  ));
  let log_rv = simulate_log_rv(0.1, 72, 400, 1.0 / 250.0, 3);
  let fit = whittle.fit(ArrayView1::from(&log_rv)).unwrap();
  assert!(
    (fit.hurst - 0.1).abs() < 0.08 && fit.eta > 0.0 && fit.nobs == 400,
    "{fit:?}"
  );
}

fn panic_text(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
  let payload =
    std::panic::catch_unwind(f).expect_err("the call accepted an invalid configuration");
  payload
    .downcast_ref::<String>()
    .cloned()
    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
    .expect("a text panic payload")
}

/// A struct literal's field out of range is `InvalidParameter` from `fit`, as the other
/// estimators' fields are; `new`'s arguments panic.
#[test]
fn a_field_out_of_range_is_invalid_parameter_and_an_argument_panics() {
  let log_rv = Array1::<f64>::linspace(-1.0, 1.0, 40);
  let psi = |psi| Whittle {
    psi,
    ..Whittle::new(72, 1.0 / 250.0)
  };
  let cases = [
    (
      Whittle {
        m: 0,
        ..Whittle::default()
      },
      "m",
      0.0,
      "m >= 1",
    ),
    (
      Whittle {
        delta: f64::INFINITY,
        ..Whittle::default()
      },
      "delta",
      f64::INFINITY,
      "0.0 < delta < inf",
    ),
    (
      Whittle {
        delta: 0.0,
        ..Whittle::default()
      },
      "delta",
      0.0,
      "0.0 < delta < inf",
    ),
    (psi(0.0), "psi", 0.0, "0.0 < psi < pi"),
    (
      psi(std::f64::consts::PI),
      "psi",
      std::f64::consts::PI,
      "0.0 < psi < pi",
    ),
  ];
  for (whittle, name, value, constraint) in cases {
    assert_eq!(
      whittle.fit(log_rv.view()).unwrap_err(),
      StatsError::InvalidParameter {
        name,
        value,
        constraint
      }
    );
  }
  for whittle in [
    Whittle {
      delta: f64::NAN,
      ..Whittle::default()
    },
    psi(f64::NAN),
  ] {
    assert!(matches!(
      whittle.fit(log_rv.view()),
      Err(StatsError::InvalidParameter { value, .. }) if value.is_nan()
    ));
  }
  assert_eq!(
    panic_text(|| {
      let _ = Whittle::new(0, 1.0 / 250.0);
    }),
    "m must satisfy `m >= 1`, got m = 0"
  );
  assert_eq!(
    panic_text(|| {
      let _ = Whittle::new(72, -1.0);
    }),
    "delta must satisfy `delta > 0.0`, got delta = -1.0"
  );
}

#[test]
fn a_non_finite_objective_is_a_numerical_error() {
  let log_rv = Array1::from_iter((0..40).map(|i| if i % 2 == 0 { 1e308 } else { -1e308 }));
  assert_eq!(
    Whittle::new(72, 1.0 / 250.0)
      .fit(log_rv.view())
      .unwrap_err(),
    StatsError::Numerical {
      stage: "whittle objective"
    }
  );
}

/// The noise term alone fits this sawtooth on a trend, so `ν` rests on the low end of its box:
/// L-BFGS-B stops there on a tolerance, and the fit names the bound.
#[test]
fn an_estimate_on_the_low_end_of_nu_names_the_bound() {
  let (delta, low) = (1.0 / 250.0_f64, 0.01);
  let log_rv =
    Array1::from_iter((0..300).map(|i| ((i * 37 % 101) as f64 / 101.0 - 0.5) + 0.01 * i as f64));
  let fit = Whittle::new(1, delta).fit(log_rv.view()).unwrap();
  assert_eq!(fit.eta, low / delta.powf(fit.hurst));
  assert!(!fit.converged, "{fit:?}");
  assert_eq!(fit.message, "stopped at the bound of nu");
}

/// On this path the corrections lift the refined objective above the grid's uncorrected one, for
/// which rc.5 kept the grid's point, `H = 0.21`, as converged: the refined point is the estimate.
#[test]
fn the_refined_point_is_kept_whatever_the_grid_reads() {
  let (m, delta) = (72, 1.0 / 250.0);
  let log_rv = simulate_log_rv_from(0.2, m, 250, delta, (22, 0x7717 + 22));
  let fit = Whittle::new(m, delta)
    .fit(ArrayView1::from(&log_rv))
    .unwrap();
  assert!(fit.converged, "{fit:?}");
  assert_eq!(fit.message, "converged");
  assert!((fit.hurst - 0.2117).abs() < 5e-4, "{fit:?}");
}

/// At an estimate the periodogram over the fitted density has mean one: the sum over the
/// frequencies is a log-likelihood in the density's own normalisation, with no further factor.
#[test]
fn the_periodogram_over_the_fitted_density_has_unit_mean() {
  let (m, delta) = (72, 1.0 / 250.0);
  let log_rv = simulate_log_rv_from(0.2, m, 250, delta, (22, 0x7717 + 22));
  let fit = Whittle::new(m, delta)
    .fit(ArrayView1::from(&log_rv))
    .unwrap();
  let y = (1..250).map(|i| log_rv[i] - log_rv[i - 1]);
  let y = y.collect::<Vec<_>>();
  let v = fit.eta * delta.powf(fit.hurst);
  let ratios = periodogram(&y, y.len() / 2)
    .into_iter()
    .enumerate()
    .map(|(j, i)| {
      let lambda = 2.0 * PI * (j + 1) as f64 / y.len() as f64;
      i / spectral_density(lambda, fit.hurst, v, m, 500)
    });
  let ratios = ratios.collect::<Vec<_>>();
  let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
  assert!((mean - 1.0).abs() < 0.02, "{mean}");
}

/// A log variance with `H = 0.6` is smoother than the box admits: the estimate is the box's upper
/// end, which the fit names whatever a step off it gains.
#[test]
fn an_estimate_on_an_end_of_the_box_names_the_bound() {
  let (m, delta) = (72, 1.0 / 250.0);
  let log_rv = simulate_held_log_rv(0.6, m, 1000, delta, 2);
  let fit = Whittle::new(m, delta)
    .fit(ArrayView1::from(&log_rv))
    .unwrap();
  assert_eq!(fit.hurst, 0.495);
  assert!(!fit.converged, "{fit:?}");
  assert_eq!(fit.message, "stopped at the bound of hurst");
}

/// A search that ends on its iteration cap or without progress is worded as it stopped, with no
/// walk beside it; a converged one off its optimum on a bound names the bound.
#[test]
fn a_search_that_did_not_converge_keeps_its_word() {
  let problem = bounded_problem();
  let names = ["hurst", "nu"];
  for (search, words) in [
    (SolverStop::IterationCap, "iteration cap reached"),
    (SolverStop::NoProgress, "no numerical progress"),
  ] {
    let (stop, gain) = verdict(&problem, &[0.2, 1.0], search);
    assert_eq!(stop.message(&names), words);
    assert_eq!(gain, None);
  }
  let (at, _, _) = run_lbfgs(&problem, &[0.2, 1.0]);
  let (stop, gain) = verdict(&problem, &[at[0], 12.0], SolverStop::Converged);
  assert_eq!(stop.message(&names), "stopped at the bound of nu");
  assert!(gain.is_some_and(|best| best[1] < 12.0));
}
