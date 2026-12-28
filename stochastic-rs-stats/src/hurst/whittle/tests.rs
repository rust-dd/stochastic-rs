use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::diffusion::fou::Fou;

use super::*;
use crate::traits::ProcessExt;

fn bounded_problem() -> WhittleProblem {
  WhittleProblem::new(&Array1::from_elem(32, 0.1), Whittle::new(72, 1.0 / 250.0))
}

#[test]
fn bounded_whittle_cost_and_gradient_use_feasible_parameters() {
  let problem = bounded_problem();
  assert_eq!(problem.lower, [0.001, 0.1 * 0.004_f64.powf(0.99)]);
  assert_eq!(problem.upper, [0.99, 10.0 * 0.004_f64.powf(0.001)]);
  for (outside, boundary) in [
    (vec![1.1, 1.0], vec![0.99, 1.0]),
    (vec![-0.1, 1.0], vec![0.001, 1.0]),
    (vec![0.3, 15.0], vec![0.3, problem.upper[1]]),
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

/// Euler returns at each intraday variance of the fractional OU path in §3.1.
fn simulate_log_rv(true_h: f64, m: usize, n_days: usize, delta: f64, seed: u64) -> Array1<f64> {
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
  let log_variance = fou.sample();
  let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(0x7717 + seed));
  let dt = delta / m as f64;
  Array1::from_shape_fn(n_days, |day| {
    (day * m..(day + 1) * m)
      .map(|t| {
        let z = normals.sample();
        log_variance[t].exp() * dt * z * z
      })
      .sum::<f64>()
      .ln()
  })
}

/// For H = 1/2, adjacent integrated Brownian increments have covariance 1/6 and variance 2/3.
#[test]
fn averaged_brownian_spectrum() {
  for lambda in [0.1_f64, 1.0, PI] {
    let expected = (2.0 + lambda.cos()) / (6.0 * PI);
    let g = Spectrum::new(0.5, 500).signal(&Frequency::new(lambda, 2.0 * (lambda / 2.0).sin()));
    assert!(
      (g - expected).abs() < 1e-12,
      "lambda={lambda}, {g} vs {expected}"
    );
  }
}

/// mpmath (55 digits), §3.2's direct finite sum and two tail integrals, before ν² and noise.
#[test]
fn paxson_pair_and_tail_match_the_direct_sum() {
  for (h, lambda, k, expected) in [
    (0.05, PI, 1, 0.023763078428459634),
    (0.05, PI, 3, 0.02279984482111577),
    (0.05, PI, 500, 0.02279015412321166),
    (0.99, 2.34, 3, 0.0017621744064089034),
    (0.014, 1e-7, 500, 1.08196999493905e-9),
  ] {
    let signal = Spectrum::new(h, k).signal(&Frequency::new(lambda, 2.0 * (lambda / 2.0).sin()));
    assert!((signal / expected - 1.0).abs() < 5e-14, "{h} {k} {signal}");
  }
}

/// mpmath (55 digits), eq. (16) with the direct lag autocovariances. At ψ = 0.01 the
/// nonconstant periodogram and noise terms are large enough to check separately.
#[test]
fn both_low_frequency_terms_match_the_lag_sum() {
  let y = ndarray::array![0.375, -0.875, 0.5, 0.0625];
  let h = 0.014;
  for (psi, log, ratio) in [
    (1e-5, -2.7579762033230698e-5, 0.11217193428529358),
    (0.01, -0.01688822011021019, 0.1360832402598396),
  ] {
    let series = periodogram_series(&y, psi, 20);
    let (a1, a2) = corrections(&series, psi, h, 72)(0.91_f64.powi(2) * c_h(h));
    assert!((a1 / log - 1.0).abs() < 1e-13, "{a1}");
    assert!((a2 / ratio - 1.0).abs() < 1e-13, "{a2}");
  }
}

fn reference_log_rv(n: usize) -> Array1<f64> {
  Array1::from_shape_fn(n + 1, |i| (17 * i * i % 101) as f64 / 101.0)
}

#[test]
fn shifted_fft_nodes_match_direct_sums_for_odd_and_even_lengths() {
  for n in [31, 32, 127] {
    let log_rv = reference_log_rv(n);
    let y = Array1::from_shape_fn(n, |i| log_rv[i + 1] - log_rv[i]);
    let problem = WhittleProblem::new(&y, Whittle::new(72, 0.004));
    for p in problem.nodes.iter() {
      let lambda = p.frequency.lambda;
      let transform = y
        .iter()
        .enumerate()
        .map(|(i, &v)| Complex64::from_polar(v, i as f64 * lambda))
        .sum::<Complex64>();
      let direct = transform.norm_sqr() / (TAU * n as f64);
      let tolerance = 8.0 * n as f64 * f64::EPSILON * (1.0 + direct);
      assert!((p.periodogram - direct).abs() <= tolerance, "{n}, {lambda}");
    }
  }
}

/// scipy.integrate.quad on [0, π], using the algebraic weight λ^(2H−1) in I/g, the direct DFT
/// and scipy.special.zeta for both infinite alias sums. Includes the part below the first bin.
#[test]
fn the_continuous_contrast_matches_independent_quadrature() {
  for (n, h, v, expected) in [
    (31, 0.01, 0.7, 7.616724065446656),
    (31, 0.05, 0.7, -1.2260524389423397),
    (32, 0.5, 0.2, -1.3462913886300478),
    (32, 0.87, 0.15, -1.2044265668979957),
  ] {
    let log_rv = reference_log_rv(n);
    let y = Array1::from_shape_fn(n, |i| log_rv[i + 1] - log_rv[i]);
    let problem = WhittleProblem::new(&y, Whittle::new(72, 0.004));
    let value = problem.eval(&[h, v]);
    assert!((value - expected).abs() < 2e-10, "{h} {value}");
  }
}

/// Averages over the five intraday paths. Sampling error is larger for smooth paths because
/// ν = δ^H shrinks relative to the observation noise.
#[test]
fn averaged_log_variance_recovers_rough_and_smooth_hurst_exponents() {
  let config = Whittle::new(72, 0.004);
  for (h, tolerance) in [(0.05, 0.045), (0.1, 0.055), (0.3, 0.07), (0.7, 0.13)] {
    let fits = (1..=5).map(|seed| {
      let rv = simulate_log_rv(h, config.m, 1000, config.delta, seed);
      config.fit(rv.view()).unwrap().hurst
    });
    let mean = fits.sum::<f64>() / 5.0;
    assert!((mean - h).abs() < tolerance, "truth = {h}, mean = {mean}");
  }
}

/// Differentiating U_n in log ν² weights I/g by the signal fraction. Below the split
/// the noise fraction is bounded by √ε, so this part of the score is ψ/(2π) − A² to that order.
#[test]
fn the_weighted_periodogram_over_the_fitted_density_has_unit_mean() {
  let config = Whittle::new(72, 0.004);
  let log_rv = reference_log_rv(31);
  let fit = config.fit(log_rv.view()).unwrap();
  let y = Array1::from_shape_fn(31, |i| log_rv[i + 1] - log_rv[i]);
  let problem = WhittleProblem::new(&y, config);
  let v = fit.eta * config.delta.powf(fit.hurst);
  let spectrum = Spectrum::new(fit.hurst, config.k_trunc);
  let (_, a2) = corrections(&problem.series, problem.psi, fit.hurst, config.m)(v * v * spectrum.ch);
  let (mut weighted, mut weight) = (a2, problem.psi / TAU);
  for p in problem.nodes.iter() {
    let signal = v * v * spectrum.signal(&p.frequency);
    let g = signal + p.noise;
    let w = p.weight * signal / g;
    weight += w;
    weighted += w * p.periodogram / g;
  }
  assert!((weighted / weight - 1.0).abs() < 1e-6, "{fit:?}");
}

/// At this corner the noise dominates at the default cutoff. The reciprocal expansion there
/// would give a negative A². Moving the split and integrating the rest preserves the contrast.
#[test]
fn a_noise_dominated_first_bin_is_insensitive_to_the_split() {
  let y = Array1::from_elem(32, 0.1);
  let contrast = |psi| {
    let config = Whittle {
      psi,
      ..Whittle::default()
    };
    let problem = WhittleProblem::new(&y, config);
    problem.eval(&problem.lower)
  };
  let reference = contrast(1e-70);
  assert!(reference > 0.0 && reference.is_finite());
  for psi in [1e-5, 0.1, 3.0] {
    assert!((contrast(psi) / reference - 1.0).abs() < 1e-11);
  }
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
  let log_rv = reference_log_rv(31);
  assert_eq!(whittle.fit(log_rv.view()).unwrap().nobs, log_rv.len());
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

/// With little measurement noise, this path's best scale is below the reparametrized box.
#[test]
fn an_estimate_on_the_low_end_of_nu_names_the_bound() {
  let delta = 1.0 / 250.0_f64;
  let low = 0.1 * delta.powf(0.99);
  let log_rv = reference_log_rv(31) * 0.0003;
  let fit = Whittle::new(1_000_000_000, delta)
    .fit(log_rv.view())
    .unwrap();
  assert_eq!(fit.eta, low / delta.powf(fit.hurst), "{fit:?}");
  assert!(!fit.converged, "{fit:?}");
  assert_eq!(fit.message, "stopped at the bound of nu");
}

/// scipy.optimize.minimize (Nelder–Mead) on the independently integrated contrast above.
#[test]
fn refinement_returns_the_continuous_minimum_and_its_value() {
  let fit = Whittle::new(72, 0.004)
    .fit(reference_log_rv(31).view())
    .unwrap();
  assert!(fit.converged, "{fit:?}");
  assert_eq!(fit.message, "converged");
  assert!((fit.hurst - 0.17566610053947).abs() < 1e-6, "{fit:?}");
  assert!((fit.eta - 1.2140990221699106).abs() < 1e-5, "{fit:?}");
  assert!(
    (fit.neg_log_lik + 1.4489481657522674).abs() < 2e-10,
    "{fit:?}"
  );
}

/// scipy.integrate.quad gives U_n = −0.52575486 at the upper H bound for this trend.
#[test]
fn an_estimate_on_an_end_of_the_box_names_the_bound() {
  let log_rv =
    Array1::from_iter((0..300).map(|i| (i * 37 % 101) as f64 / 101.0 - 0.5 + 0.01 * i as f64));
  let fit = Whittle::default().fit(log_rv.view()).unwrap();
  assert_eq!(fit.hurst, 0.99, "{fit:?}");
  assert!(
    (fit.neg_log_lik + 0.5257548615164945).abs() < 2e-10,
    "{fit:?}"
  );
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
  let (stop, gain) = verdict(&problem, &[at[0], problem.upper[1]], SolverStop::Converged);
  assert_eq!(stop.message(&names), "stopped at the bound of nu");
  assert!(gain.is_some_and(|best| best[1] < problem.upper[1]));
}
