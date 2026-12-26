use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::special::norm_cdf;
use stochastic_rs_distributions::special::norm_pdf;
use stochastic_rs_stochastic::params::VarianceBoundary;

use super::HestonMalliavinGreeks;
use crate::pricing::heston::HestonParams;

#[test]
fn one_euler_step_has_the_analytic_normal_delta_and_gamma() {
  let params = HestonParams::new(0.09, 2., 0.04, 0.8, -1.);
  for s in [1e-18, 100., 1e20] {
    let g = HestonMalliavinGreeks::new(params, s, s * 1.1, 0.02, 0.25, 8, 2)
      .with_seed(Deterministic::new(42));
    let mu = 1.0 + g.r * g.tau;
    let vol = (params.v0 * g.tau).sqrt();
    let z = (mu - 1.1) / vol;
    let discount = (-g.r * g.tau).exp();
    let delta = discount * (mu * norm_cdf(z) + vol * norm_pdf(z));
    let gamma_s = discount * 1.1 * 1.1 * norm_pdf(z) / vol;
    let d = g.delta();
    let y = g.gamma();
    assert!((d.mean - delta).abs() < 2e-14, "{d:?} vs {delta}");
    assert!((y.mean * s - gamma_s).abs() < 2e-14, "{y:?} vs {gamma_s}/S");
  }
}

#[test]
fn a_deterministic_prefix_or_a_zero_clock_needs_no_floor() {
  let p = HestonParams::new(0., 2., 0.04, 0.8, -0.5);
  let g = HestonMalliavinGreeks::new(p, 100., 100., 0., 1., 8, 3).with_seed(Deterministic::new(19));
  let vol = (0.04_f64 * 0.5).sqrt();
  let gamma = norm_pdf(0.) / (100. * vol);
  assert!((g.gamma().mean - gamma).abs() < 1e-14);
  assert!((g.delta().mean - 0.5 - vol * norm_pdf(0.)).abs() < 1e-14);
  let mut h = g;
  h.params = h.params.with_theta(0.0);
  h.k = 90.;
  assert_eq!(h.delta().mean, 1.);
  assert_eq!(h.gamma().mean, 0.);
  h.k = 100.;
  assert_eq!(h.delta().mean, 0.);
  assert!(h.gamma().mean.is_nan());
  h.k = 110.;
  assert_eq!(h.delta().mean, 0.);
  assert_eq!(h.gamma().mean, 0.);
}

#[test]
fn the_last_active_shock_matches_a_seeded_spot_bump_for_each_boundary() {
  use VarianceBoundary::{Absorption, FullTruncation, Reflect};
  for (boundary, rho) in [
    (FullTruncation, -1.),
    (FullTruncation, -0.9),
    (FullTruncation, 0.),
    (FullTruncation, 0.999999),
    (FullTruncation, 1.),
    (Reflect, -0.7),
    (Absorption, 0.8),
  ] {
    let params = HestonParams::new(0.04, 2., 0.04, 0.9, rho);
    let g = HestonMalliavinGreeks::new(params, 100., 100., 0.03, 1., 16384, 17)
      .with_seed(Deterministic::new(0x5EED))
      .with_boundary(boundary);
    let d = g.delta();
    let y = g.gamma();
    let pw = g.delta_pathwise();
    assert!(
      (d.mean - pw.mean).abs() < 6. * d.std_err.hypot(pw.std_err),
      "{boundary:?} {rho}: {d:?} vs {pw:?}"
    );
    let (spots, _, variances, _) = g.simulate();
    if boundary == FullTruncation {
      assert!(
        variances
          .column(g.n_steps - 2)
          .iter()
          .filter(|&&v| v == 0.)
          .count()
          > 1024
      );
    }
    let h = 0.005;
    let scale = (-g.r * g.tau).exp() / (g.s * 2. * h * g.s);
    let (mut sum, mut sq) = (0., 0.);
    for s in spots {
      if s * (1. - h) <= g.k && s * (1. + h) > g.k {
        let contribution = s * scale;
        sum += contribution;
        sq += contribution * contribution;
      }
    }
    let fd = super::estimate(sum, sq, g.n_paths);
    assert!(y.std_err < 0.003, "{boundary:?} {rho}: {y:?}");
    assert!(
      (y.mean - fd.mean).abs() < 6. * y.std_err.hypot(fd.std_err),
      "{boundary:?} {rho}: {y:?} vs {fd:?}"
    );
  }
}

#[test]
fn the_strike_density_conditions_on_every_later_variance_being_zero() {
  let params = HestonParams::new(0.04, 2., 0.04, 0.9, -0.9);
  // 60-digit joint Gaussian integral at X=0 for Y ≤ −4/9 and −8/9 respectively.
  for (tail, reference) in [
    (1, 0.018_704_550_902_075_803),
    (3, 0.004_418_022_505_742_939),
  ] {
    let n = tail + 2;
    let g = HestonMalliavinGreeks::new(params, 100., 100., 0., (n - 1) as f64 * 0.25, 1, n);
    let mut spots = ndarray::Array1::from_elem(n, 102.);
    spots[0] = 100.;
    let mut variances = ndarray::Array1::zeros(n);
    variances[0] = 0.04;
    let (delta, gamma) = g.conditional_pair(&spots, &variances, 0.25);
    assert_eq!(delta, 1.02);
    assert!(
      (gamma - reference).abs() < 2e-15,
      "{tail}: {gamma} vs {reference}"
    );
  }
}

#[test]
fn a_perfectly_correlated_shock_has_one_sided_support() {
  let density = super::selected_density;
  assert_eq!(density(0.0, -0.5, -1.), 0.);
  assert_eq!(density(0.0, -0.5, 1.), 0.);
  let expected = norm_pdf(1.) / norm_cdf(-0.5);
  assert!((density(1., -0.5, -1.) - expected).abs() < 1e-14);
  assert!((density(-1., -0.5, 1.) - expected).abs() < 1e-14);
  assert!((density(1., -0.5, 0.) - norm_pdf(1.)).abs() < 1e-14);
}

#[test]
fn the_deterministic_support_edge_has_no_two_sided_gamma() {
  let params = HestonParams::new(0.0625, 1., 0.0625, 0.5, 1.);
  for (p, k, n) in [
    (params, 87.5, 3),
    (params.with_rho(-1.), 112.5, 3),
    (params.with_v0(0.).with_kappa(4.), 87.5, 4),
    (params, 84.375, 4),
  ] {
    let maturity = (n - 1) as f64 * 0.25;
    for paths in [1, 128] {
      let g = HestonMalliavinGreeks::new(p, 100., k, 0., maturity, paths, n)
        .with_seed(Deterministic::new(17));
      assert!(g.delta().mean.is_finite());
      let gamma = g.gamma();
      assert!(gamma.mean.is_nan() && gamma.std_err.is_nan(), "{gamma:?}");
      let mut adjacent = g.clone();
      adjacent.k += 0.25;
      assert!(adjacent.gamma().mean.is_finite());
      let reflected = g.clone().with_boundary(VarianceBoundary::Reflect);
      assert!(reflected.gamma().mean.is_finite());
      let absorbed = g.with_boundary(VarianceBoundary::Absorption);
      assert_eq!(absorbed.gamma().mean.is_nan(), k != 84.375);
    }
  }
}

#[test]
fn independent_selection_preserves_the_tails_of_the_stock_density() {
  for x in [f64::NEG_INFINITY, 0., f64::INFINITY] {
    assert_eq!(super::selected_density(x, -0.5, 0.), norm_pdf(x));
  }
}
