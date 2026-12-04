//! What a fit says where its estimate is a limit of its family, on normal samples.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::skew_t::SimdSkewT;
use stochastic_rs_stats::distfit::fit_skew_t;
use stochastic_rs_stats::garch::GarchSpec;
use stochastic_rs_stats::garch::fit_garch;
use stochastic_rs_stats::gmm_cir::fit_cir_gmm;
use stochastic_rs_stats::qmle::DiffusionKind;
use stochastic_rs_stats::qmle::fit_diffusion_qmle;

fn draws(seed: u64, n: usize) -> Vec<f64> {
  let mut z = vec![0.0; n];
  SimdNormal::<f64>::new(0.0, 1.0)
    .seeded(&Deterministic::new(seed))
    .fill_slice(&mut z);
  z
}

fn normals(seed: u64) -> Array1<f64> {
  Array1::from(draws(seed, 500))
}

fn garch(seed: u64) -> (bool, String) {
  let fit = fit_garch(normals(seed).view(), GarchSpec::garch(1, 1)).unwrap();
  (fit.converged, fit.message)
}

/// White noise whose `α̂` is `4.9e-15`: the constant-variance law fits as well.
#[test]
fn a_garch_fit_with_no_arch_effect_stops_at_the_bound_of_alpha() {
  assert_eq!(garch(2), (false, "stopped at the bound of alpha[1]".into()));
}

/// White noise whose `β̂` is `2.5e-13`: the ARCH(1) law fits as well.
#[test]
fn a_garch_fit_with_no_memory_stops_at_the_bound_of_beta() {
  assert_eq!(garch(3), (false, "stopped at the bound of beta[1]".into()));
}

#[test]
fn a_garch_fit_inside_its_region_converges() {
  assert_eq!(garch(1), (true, "converged".into()));
}

#[test]
fn a_skew_t_fit_of_a_normal_sample_does_not_identify_eta() {
  let fit = fit_skew_t(normals(1).view()).unwrap();
  assert_eq!(
    (fit.converged, fit.message.as_str()),
    (false, "eta is not identified")
  );
}

/// Sixty values near `1.5e308`, whose sum overflows, carry no tail to tell `η` by.
#[test]
fn a_skew_t_fit_of_sixty_values_near_the_largest_double_does_not_identify_eta() {
  let x = Array1::from_iter((0..60).map(|j| 1.5e308 * (0.9 + 0.1 * ((j * 37) % 61) as f64 / 61.0)));
  let fit = fit_skew_t(x.view()).unwrap();
  assert_eq!(
    (fit.converged, fit.message.as_str()),
    (false, "eta is not identified")
  );
}

/// Hansen's law at `η = 6`, `λ = −0.3`, shifted and scaled: an interior fit, four errors wide.
#[test]
fn a_skew_t_fit_of_its_own_law_converges_within_four_standard_errors() {
  let mut z = vec![0.0; 2_000];
  SimdSkewT::<f64>::new(6.0, -0.3)
    .seeded(&Deterministic::new(31))
    .fill_slice(&mut z);
  let fit = fit_skew_t(Array1::from_iter(z.iter().map(|z| 0.2 + 0.5 * z)).view()).unwrap();
  assert_eq!((fit.converged, fit.message.as_str()), (true, "converged"));
  let pairs = [
    (fit.mu, 0.2),
    (fit.sigma, 0.5),
    (fit.eta, 6.0),
    (fit.lambda, -0.3),
  ];
  for (i, (got, truth)) in pairs.into_iter().enumerate() {
    let off = (got - truth).abs() / fit.std_errors[i];
    assert!(off < 4.0, "parameter {i} is {off} errors off");
  }
}

/// An integrated path (`α + β = 1`): the unit-persistence law fits as well as the estimate.
#[test]
fn a_garch_fit_of_an_integrated_path_stops_at_the_bound_of_persistence() {
  let mut variance = 1.0_f64;
  let path = draws(6, 500).into_iter().map(|z| {
    let r = variance.sqrt() * z;
    variance = 0.02 + 0.1 * r * r + 0.9 * variance;
    r
  });
  let fit = fit_garch(path.collect::<Array1<f64>>().view(), GarchSpec::garch(1, 1)).unwrap();
  let persistence = "stopped at the bound of persistence";
  assert_eq!((fit.converged, fit.message.as_str()), (false, persistence));
}

/// A Cauchy sample has no variance: `η̂` runs to 2 with `σ̂` growing, a ridge no one axis shows.
#[test]
fn a_skew_t_fit_of_a_cauchy_sample_stops_at_the_bound_of_eta() {
  let cauchy = draws(1, 500)
    .chunks(2)
    .map(|z| z[0] / z[1])
    .collect::<Array1<f64>>();
  let fit = fit_skew_t(cauchy.view()).unwrap();
  assert_eq!(
    (fit.converged, fit.message.as_str()),
    (false, "stopped at the bound of eta")
  );
}

/// A slow CIR path (`θ = 0.02`, 1,000 points, splitmix64 from 9,024): four years
/// that show no reversion, where `θ̂` runs to zero and the data tell `θμ` alone.
fn slow_cir() -> Array1<f64> {
  let mut state = 9_024_u64;
  let mut uniform = || {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
  };
  let mut normal =
    || (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
  let (mut x, h) = (0.05_f64, 1.0 / 2520.0);
  let step = |_| {
    for _ in 0..10 {
      x = (x + 0.02 * (0.05 - x) * h + 0.1 * (x.max(0.0) * h).sqrt() * normal()).max(1e-8);
    }
    x
  };
  (0..1_000).map(step).collect()
}

#[test]
fn a_cir_fit_of_a_path_without_reversion_does_not_identify_mu() {
  let path = slow_cir();
  let qmle = fit_diffusion_qmle(path.view(), 1.0 / 252.0, DiffusionKind::Cir).unwrap();
  let gmm = fit_cir_gmm(path.view(), 1.0 / 252.0).unwrap();
  assert_eq!(
    (qmle.converged, qmle.message.as_str()),
    (false, "mu is not identified")
  );
  assert_eq!(
    (gmm.converged, gmm.message.as_str()),
    (false, "mu is not identified")
  );
}

/// EGARCH(1,q) at `α = 0.15`, `γ = −0.08`, the log-variance about zero.
fn egarch_path(seed: u64, n: usize, beta: [f64; 2]) -> Array1<f64> {
  let (mut last, mut before) = (0.0_f64, 0.0_f64);
  let step = |z: f64| {
    let r = (0.5 * last).exp() * z;
    let news = 0.15 * (z.abs() - (2.0 / std::f64::consts::PI).sqrt()) - 0.08 * z;
    (before, last) = (last, news + beta[0] * last + beta[1] * before);
    r
  };
  draws(seed, n).into_iter().map(step).collect()
}

fn egarch(sample: Array1<f64>, q: usize) -> stochastic_rs_stats::garch::GarchFit {
  fit_garch(sample.view(), GarchSpec::egarch(1, q)).unwrap()
}

/// White noise has no news curve: one of its slopes runs to zero.
#[test]
fn an_egarch_fit_of_white_noise_stops_at_the_bound_of_a_slope() {
  let fit = egarch(Array1::from(draws(3, 250)), 1);
  let slope = "stopped at the bound of alpha[1] + gamma[1]";
  assert_eq!((fit.converged, fit.message.as_str()), (false, slope));
}

/// White noise whose likelihood is highest at `α < |γ|`: the fit ends on that slope's bound.
#[test]
fn an_egarch_fit_once_outside_straumann_and_mikoschs_region_stops_at_the_bound_of_a_slope() {
  let fit = egarch(Array1::from(draws(4, 250)), 1);
  assert_eq!(fit.message, "stopped at the bound of alpha[1] - gamma[1]");
  assert!(fit.params[2] >= fit.params[3].abs() && (0.0..1.0).contains(&fit.params[4]));
}

#[test]
fn an_egarch_fit_of_its_own_law_converges_inside_the_region() {
  let fit = egarch(egarch_path(2, 2_000, [0.95, 0.0]), 1);
  assert_eq!((fit.converged, fit.message.as_str()), (true, "converged"));
  let truth = [0.15, -0.08, 0.95];
  for (i, truth) in truth.into_iter().enumerate() {
    let off = (fit.params[2 + i] - truth).abs() / fit.std_errors[2 + i];
    assert!(off < 4.0, "parameter {i} is {off} errors off");
  }
}

/// Two lags of the log-variance, `β = (0.6, 0.3)`: `β̂₁ ≥ β̂₂ ≥ 0`, their sum under one.
#[test]
fn an_egarch_fit_with_two_variance_lags_converges_inside_the_region() {
  let fit = egarch(egarch_path(1, 2_000, [0.6, 0.3]), 2);
  assert_eq!((fit.converged, fit.message.as_str()), (true, "converged"));
  let (alpha, gamma, betas) = (fit.params[2], fit.params[3], [fit.params[4], fit.params[5]]);
  let ordered = betas[0] >= betas[1] && betas[1] >= 0.0 && betas[0] + betas[1] < 1.0;
  assert!(alpha >= gamma.abs() && ordered);
}

/// A GJR path (250 points, splitmix64 from 531): the pin toward `β = 0` passes
/// an interior maximum at `β ≈ 0.08`, `0.05` above the fit at the bound.
#[test]
fn a_search_restarts_from_a_better_fit_on_a_limits_path() {
  let mut state = 531_u64;
  let mut uniform = || {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
  };
  let mut normal =
    || (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
  let mut h = 1e-4_f64;
  let step = |_| {
    let r = h.sqrt() * normal();
    h = 1e-4 * 0.04 + (0.03 + if r < 0.0 { 0.10 } else { 0.0 }) * r * r + 0.88 * h;
    r
  };
  let path = (0..250).map(step).collect::<Array1<f64>>();
  let fit = fit_garch(path.view(), GarchSpec::gjr(1, 1)).unwrap();
  assert!(
    fit.log_likelihood > 797.69,
    "{} [{}]",
    fit.log_likelihood,
    fit.message
  );
}

/// Standard normals from splitmix64 by Box–Muller.
fn mixed(seed: u64, n: usize) -> Vec<f64> {
  let mut state = seed;
  let mut uniform = || {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
  };
  let normal = |_| (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
  (0..n).map(normal).collect()
}

/// The top Lyapunov exponent of EGARCH(1,2)'s inverted recursion along the fitted path: the
/// log-variance's Jacobian has the first row `(β₁ − ½(γz + α|z|), β₂)` over `(1, 0)`.
fn exponent(fit: &stochastic_rs_stats::garch::GarchFit) -> f64 {
  let (alpha, gamma, beta) = (fit.params[2], fit.params[3], [fit.params[4], fit.params[5]]);
  let (mut v, mut sum) = ([1.0_f64, 0.0], 0.0);
  for z in &fit.standardized_residuals {
    let slope = beta[0] - 0.5 * (gamma * z + alpha * z.abs());
    let next = [slope * v[0] + beta[1] * v[1], v[0]];
    let norm = next[0].hypot(next[1]);
    sum += norm.ln();
    v = [next[0] / norm, next[1] / norm];
  }
  sum / fit.standardized_residuals.len() as f64
}

/// Two samples of EGARCH(1,2) at `β = (0.6, 0.3)` whose likelihood is higher at `β₂` near
/// one over `β₁` near zero, where the inverted recursion expands.
#[test]
fn an_egarch_fit_with_two_variance_lags_keeps_them_ordered_and_contracting() {
  for seed in [16_u64, 27] {
    let level = 1e-4_f64.ln();
    let (mut last, mut before) = (level, level);
    let step = |z: f64| {
      let r = (0.5 * last).exp() * z;
      let news = 0.15 * (z.abs() - (2.0 / std::f64::consts::PI).sqrt()) - 0.08 * z;
      (before, last) = (last, level * 0.1 + news + 0.6 * last + 0.3 * before);
      r
    };
    let path = mixed(seed + 700, 250)
      .into_iter()
      .map(step)
      .collect::<Array1<f64>>();
    let fit = egarch(path, 2);
    let (first, second) = (fit.params[4], fit.params[5]);
    assert!(
      first >= second && second >= 0.0,
      "seed {seed}: {first}, {second}"
    );
    assert!(exponent(&fit) <= 0.0, "seed {seed}: {}", exponent(&fit));
  }
}

/// Two white-noise samples with a second maximum `0.301` and `0.130` above the one a
/// single descent from the best start reaches.
#[test]
fn a_garch_fit_descends_from_every_persistence_level() {
  for (seed, single) in [(18_u64, 6_399.359_270_958), (50, 6_394.212_803_119)] {
    let noise = mixed(seed, 2_000)
      .into_iter()
      .map(|z| 1e-2 * z)
      .collect::<Array1<f64>>();
    let fit = fit_garch(noise.view(), GarchSpec::garch(1, 1)).unwrap();
    assert!(
      fit.log_likelihood > single + 0.12,
      "seed {seed}: {}",
      fit.log_likelihood
    );
  }
}

/// EGARCH(2,1) at `α = (0.10, 0.05)`, `γ = (−0.05, −0.02)`, `β = 0.95`.
fn egarch21(seed: u64, n: usize) -> stochastic_rs_stats::garch::GarchFit {
  let level = 1e-4_f64.ln();
  let news = |a: f64, g: f64, z: f64| a * (z.abs() - (2.0 / std::f64::consts::PI).sqrt()) + g * z;
  let (mut log_h, mut before) = (level, 0.0_f64);
  let step = |z: f64| {
    let r = (0.5 * log_h).exp() * z;
    log_h = level * 0.05 + news(0.10, -0.05, z) + news(0.05, -0.02, before) + 0.95 * log_h;
    before = z;
    r
  };
  let path = mixed(seed + 1000, n)
    .into_iter()
    .map(step)
    .collect::<Array1<f64>>();
  fit_garch(path.view(), GarchSpec::egarch(2, 1)).unwrap()
}

/// GJR(1,2) at `α = 0.03`, `γ = 0.10`, `β = (0.58, 0.30)`, 250 points.
fn gjr12(seed: u64) -> stochastic_rs_stats::garch::GarchFit {
  let (mut last, mut before) = (1e-4_f64, 1e-4_f64);
  let step = |e: f64| {
    let r = last.sqrt() * e;
    let news = (0.03 + if r < 0.0 { 0.10 } else { 0.0 }) * r * r;
    let omega = 1e-4 * (1.0 - 0.03 - 0.05 - 0.88);
    (before, last) = (last, omega + news + 0.58 * last + 0.30 * before);
    r
  };
  let path = mixed(seed + 900, 250)
    .into_iter()
    .map(step)
    .collect::<Array1<f64>>();
  fit_garch(path.view(), GarchSpec::gjr(1, 2)).unwrap()
}

/// Three samples whose likelihood rises across `α₁ + γ₁ = 0`, the first of four slopes.
#[test]
fn an_egarch_fit_with_two_news_lags_reads_the_first_slopes_bound() {
  for seed in [14_u64, 16, 44] {
    let fit = egarch21(seed, 250);
    let slope = "stopped at the bound of alpha[1] + gamma[1]";
    assert_eq!(
      (fit.converged, fit.message.as_str()),
      (false, slope),
      "seed {seed}"
    );
  }
}

/// A sample whose `α̂₁` is zero, the first of four weights.
#[test]
fn a_gjr_fit_with_two_variance_lags_reads_the_first_weights_bound() {
  let fit = gjr12(36);
  let bound = "stopped at the bound of alpha[1]";
  assert_eq!((fit.converged, fit.message.as_str()), (false, bound));
}

/// How far each fit is short of the log-likelihood beside it, which is at most the `1e-6` two
/// searches of one maximum agree within.
fn reaches<const N: usize>(fits: [(stochastic_rs_stats::garch::GarchFit, f64); N]) {
  let short = fits.map(|(fit, reached)| reached - fit.log_likelihood);
  assert!(
    short.iter().all(|short| *short <= 1e-6),
    "short by {short:?}"
  );
}

/// Two samples on which a search ends with `α₁` and `β₂` both at zero, a corner of the chart,
/// while the likelihood rises with `α₁` alone: by `4.6` a unit on the second.
#[test]
fn a_gjr_fit_leaves_a_corner_its_likelihood_rises_from() {
  reaches([
    (gjr12(17), 739.741_043_169_627_9),
    (gjr12(38), 865.962_887_328_566_6),
  ]);
}

/// A sample on which three of four slopes end at zero and the likelihood rises with `α₂ − γ₂`.
#[test]
fn an_egarch_fit_with_two_news_lags_leaves_a_corner_its_likelihood_rises_from() {
  reaches([(egarch21(5, 2_000), 6_525.189_428_362_585)]);
}

/// White noise on which a weight rests at zero after the others moved, the likelihood by then
/// rising with it: GJR's `α + γ` (seed 44), and an EGARCH slope (seed 19; seed 30, 2,000 points).
#[test]
fn a_fit_of_white_noise_leaves_a_bound_its_likelihood_rises_from() {
  let noise = |seed: u64, n: usize, scale: f64| {
    let scaled = mixed(seed, n).into_iter().map(|z| scale * z);
    scaled.collect::<Array1<f64>>()
  };
  let gjr = fit_garch(
    noise(544, 250, 1e-4_f64.sqrt()).view(),
    GarchSpec::gjr(1, 1),
  )
  .unwrap();
  let scale = (0.5 * 1e-4_f64.ln()).exp();
  reaches([
    (gjr, 803.232_169_987_153_2),
    (egarch(noise(619, 250, scale), 1), 799.595_660_427_965_1),
    (egarch(noise(630, 2_000, scale), 1), 6_344.829_926_108_22),
  ]);
}

/// GARCH(1,2) at `α = 0.08`, `β = (0.6, 0.3)`, 250 points.
fn garch12(seed: u64) -> stochastic_rs_stats::garch::GarchFit {
  let omega = 1e-4 * (1.0 - 0.08 - 0.9);
  let (mut last, mut before) = (1e-4_f64, 1e-4_f64);
  let step = |e: f64| {
    let r = last.sqrt() * e;
    (before, last) = (last, omega + 0.08 * r * r + 0.6 * last + 0.3 * before);
    r
  };
  let path = mixed(seed + 800, 250)
    .into_iter()
    .map(step)
    .collect::<Array1<f64>>();
  fit_garch(path.view(), GarchSpec::garch(1, 2)).unwrap()
}

/// EGARCH(1,1) at `(α, γ, β)` about a log-variance of `ln 1e-4`; white noise where all are zero.
fn egarch11(
  seed: u64,
  n: usize,
  [alpha, gamma, beta]: [f64; 3],
) -> stochastic_rs_stats::garch::GarchFit {
  let level = 1e-4_f64.ln();
  let mut log_h = level;
  let step = |z: f64| {
    let r = (0.5 * log_h).exp() * z;
    let news = alpha * (z.abs() - (2.0 / std::f64::consts::PI).sqrt());
    log_h = level * (1.0 - beta) + news + gamma * z + beta * log_h;
    r
  };
  let path = mixed(seed + 600, n).into_iter().map(step);
  egarch(path.collect::<Array1<f64>>(), 1)
}

/// Samples whose maximum lies at a persistence under `0.6`, below every level the groups start
/// at: EGARCH(1,1) on its law (seed 16) and on white noise (seeds 18, 39; 42 at 2,000 points).
#[test]
fn an_egarch_fit_reaches_a_maximum_at_a_low_persistence() {
  let noise = [0.0; 3];
  reaches([
    (
      egarch11(16, 250, [0.15, -0.08, 0.95]),
      810.950_888_418_184_3,
    ),
    (egarch11(18, 250, noise), 816.764_040_730_383_7),
    (egarch11(39, 250, noise), 796.107_564_882_445_6),
    (egarch11(42, 2_000, noise), 6_407.290_316_212_889),
  ]);
}

/// A sample whose maximum has `β₂ = 0.83` at `β₁ = 0`, `0.785` above the one at `β₁ = 0.90`.
#[test]
fn a_gjr_fit_reaches_the_maximum_on_the_second_variance_lag() {
  reaches([(gjr12(4), 808.727_447_292_343_2)]);
}

/// Samples whose maximum a descent reaches only from a start with one variance lag carrying the
/// persistence, by `0.25` and `0.24`. A fit on the ridge of the bound stops where its path does.
#[test]
fn a_fit_with_two_variance_lags_starts_with_each_lag_carrying_the_persistence() {
  reaches([
    (garch12(2027), 809.597_747_520_664),
    (gjr12(2031), 827.116_408_252_642_6),
  ]);
}

/// A sample with two maxima on the persistence bound, the variance weight on either lag and the
/// likelihood `0.17` under both between them: the higher, by `0.119`, has it on the second.
#[test]
fn a_fit_at_rest_on_one_variance_lag_reads_the_end_of_the_other() {
  reaches([(garch12(2013), 708.376_113_732_400_7)]);
}

/// A random walk of 100 steps, fitted at `α̂ = 1` and `β̂ = 0`: two bounds, named at any scale.
#[test]
fn a_garch_fit_in_a_corner_names_each_bound_it_rests_on() {
  let mut level = 0.0;
  let steps = mixed(2, 100).into_iter().map(|step| {
    level += step;
    level
  });
  let walk = steps.collect::<Vec<_>>();
  for scale in [1e-6, 1.0, 1e6] {
    let sample = Array1::from_iter(walk.iter().map(|v| v * scale));
    let fit = fit_garch(sample.view(), GarchSpec::garch(1, 1)).unwrap();
    assert_eq!(
      fit.message, "stopped at the bound of beta[1] and persistence",
      "at a scale of {scale}"
    );
  }
}

/// EGARCH(1,2) at `α = 0.15`, `γ = −0.08`, `β = (0.6, 0.3)` about a log-variance of `ln 1e-4`.
fn egarch12(seed: u64) -> stochastic_rs_stats::garch::GarchFit {
  let level = 1e-4_f64.ln();
  let (mut last, mut before) = (level, level);
  let step = |z: f64| {
    let r = (0.5 * last).exp() * z;
    let news = 0.15 * (z.abs() - (2.0 / std::f64::consts::PI).sqrt()) - 0.08 * z;
    (before, last) = (last, level * 0.1 + news + 0.6 * last + 0.3 * before);
    r
  };
  let path = mixed(seed + 700, 250).into_iter().map(step);
  egarch(path.collect::<Array1<f64>>(), 2)
}

/// A sample fitted at `β̂ = (0, 0)` with both slopes left: the two weights of the lags, once each.
#[test]
fn an_egarch_fit_with_no_memory_names_the_weights_of_its_two_lags() {
  assert_eq!(
    egarch12(22).message,
    "stopped at the bound of beta[1] - beta[2] and beta[2]"
  );
}
