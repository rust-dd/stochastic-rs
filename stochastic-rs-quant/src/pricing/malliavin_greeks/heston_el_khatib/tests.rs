use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_stochastic::params::VarianceBoundary;
use stochastic_rs_stochastic::volatility::HestonPow;
use stochastic_rs_stochastic::volatility::heston::Heston;

use super::DirectionalPath;
use super::HestonMalliavinGreeks;
use crate::pricing::heston::HestonParams;
use crate::traits::GreeksExt;
use crate::traits::ProcessExt;

fn crossing() -> HestonMalliavinGreeks {
  let params = HestonParams::new(0.04, 2.0, 0.04, 0.5, -0.5);
  HestonMalliavinGreeks::new(params, 100.0, 100.0, 0.03, 0.5, 1, 5)
}

#[test]
fn full_truncation_carries_the_negative_overshoot() {
  let g = crossing();
  let mut path = DirectionalPath::new(g.s, g.params.v0);
  for (dw, expected) in [(-0.55, -0.015), (0.2, -0.005), (0.0, 0.005)] {
    path.advance(&g, 0.125, 0.1, dw);
    assert!((path.carried - expected).abs() < 1e-14);
    let tangent = path.local_d_carried / path.local;
    assert!((tangent + 0.00625).abs() < 1e-14);
  }
}

#[test]
fn the_tangent_is_the_directional_derivative_of_the_euler_price() {
  use VarianceBoundary::{Absorption, FullTruncation, Reflect};
  for (boundary, first) in [
    (FullTruncation, -0.55),
    (Reflect, -0.55),
    (Absorption, 0.05),
    (FullTruncation, 0.05),
  ] {
    let g = crossing().with_boundary(boundary);
    let dt = g.tau / (g.n_steps - 1) as f64;
    let shifted = |shift: f64| {
      let mut path = DirectionalPath::new(g.s, g.params.v0);
      for (s, v) in [(0.4, first), (-0.2, 0.2), (0.12, 0.0), (0.35, 0.1)] {
        path.advance(&g, dt, s + shift * dt, v + shift * dt * g.params.rho);
      }
      path
    };
    let mid = shifted(0.0);
    let h = 1e-5;
    let (a, b) = (shifted(h), shifted(-h));
    assert!(mid.local > 0.0);
    for (x, y, derivative) in [
      (a.spot, b.spot, mid.local_d_spot / mid.local),
      (a.carried, b.carried, mid.local_d_carried / mid.local),
      (a.exposure, b.exposure, mid.local_d_exposure / mid.local),
      (a.local, b.local, mid.d_local),
    ] {
      let slope = (x - y) / (2.0 * h);
      assert!(
        (derivative - slope).abs() < 1e-8 * (1. + slope.abs()),
        "{boundary:?} {derivative} vs {slope}"
      );
    }
  }
}

#[test]
fn hitting_zero_uses_the_call_derivative_without_a_singular_weight() {
  let params = HestonParams::new(0.0625, 1.0, 0.0625, 0.5, -0.5);
  let g = HestonMalliavinGreeks::new(params, 100., 90., 0., 0.5, 1, 3);
  let mut path = DirectionalPath::new(g.s, g.params.v0);
  path.advance(&g, 0.25, 0.0, -0.5);
  assert_eq!(path.carried, 0.0);
  path.advance(&g, 0.25, 0.3, 0.45);
  assert_eq!(path.delta_numerator(g.k), 100.0);
  assert_eq!(path.delta_numerator(110.), 0.0);
  let zero = HestonParams::new(0., 2., 0., 0.5, -1.);
  let g =
    HestonMalliavinGreeks::new(zero, 100., 90., 0., 1., 16, 5).with_seed(Deterministic::new(7));
  let delta = g.delta_el_khatib();
  assert_eq!((delta.mean, delta.std_err), (1.0, 0.0));
  assert!(g.vega_v0().mean.is_nan());
}

#[test]
fn the_boundary_is_shared_with_the_euler_sampler_and_survives_reseeding() {
  let mut g = crossing();
  g.n_paths = 128;
  assert_eq!(g.boundary(), VarianceBoundary::FullTruncation);
  let mut paths = Vec::new();
  for rule in [
    VarianceBoundary::FullTruncation,
    VarianceBoundary::Absorption,
    VarianceBoundary::Reflect,
  ] {
    let seeded = g
      .clone()
      .with_boundary(rule)
      .with_seed(Deterministic::new(77));
    let (spots, _, variances, _) = seeded.simulate();
    let p = seeded.params;
    let reference = Heston::new(
      g.s,
      p.v0,
      p.kappa,
      p.theta,
      p.sigma,
      p.rho,
      g.r,
      g.n_steps,
      Some(g.tau),
      HestonPow::Sqrt,
      rule,
      Deterministic::new(77),
    );
    for (spot, row) in spots.iter().zip(variances.rows()) {
      let [s, v] = reference.sample();
      assert_eq!(*spot, s[g.n_steps - 1]);
      assert_eq!(row, v);
    }
    paths.push(spots);
    let all = seeded.greeks();
    assert_eq!(all.delta, seeded.delta().mean);
    assert_eq!(all.gamma, seeded.gamma().mean);
    assert_eq!(all.vega, seeded.vega_v0().mean);
  }
  assert_ne!(paths[0], paths[1]);
  assert_ne!(paths[0], paths[2]);
}

#[test]
fn localized_delta_tracks_the_call_even_with_frequent_negative_variance_steps() {
  for (sigma, rho) in [(0.15, -0.4), (0.9, -0.9), (1., 0.9), (0.4, 1.), (0.4, -1.)] {
    let g = HestonMalliavinGreeks::new(
      HestonParams::new(0.04, 2., 0.04, sigma, rho),
      100.,
      100.,
      0.03,
      1.,
      16384,
      33,
    )
    .with_seed(Deterministic::new(0x5EED));
    let path = g.delta_pathwise();
    let estimate = g.delta_el_khatib();
    assert!(estimate.std_err < 0.05, "{estimate:?}");
    assert!(
      (estimate.mean - path.mean).abs() < 6. * estimate.std_err.hypot(path.std_err),
      "{sigma}, {rho}: {estimate:?} vs {path:?}"
    );
  }
}

#[test]
fn the_variance_bumps_straddle_a_small_initial_value() {
  for (v0, strike) in [(1e-8, 100.), (1e-30, 1.)] {
    let g = HestonMalliavinGreeks::new(
      HestonParams::new(v0, 1., 0.04, 0.2, 0.0),
      100.,
      strike,
      0.,
      1.,
      512,
      2,
    )
    .with_seed(Deterministic::new(7));
    let dv = 0.1 * v0;
    let seeds = g.seed.clone();
    let mut reference = 0.0;
    for _ in 0..g.n_paths {
      let seed = seeds.next_seed();
      let payoff = |v| {
        let mut h = g.clone().with_seed(Deterministic::new(seed));
        h.n_paths = 1;
        h.params = h.params.with_v0(v);
        h.simulate().1[0]
      };
      reference += payoff(v0 + dv) - payoff(v0 - dv);
    }
    reference /= 2.0 * dv * g.n_paths as f64;
    let estimate = g.vega_v0().mean;
    assert_eq!(estimate, reference);
  }
}

#[test]
fn the_spot_scale_does_not_change_the_malliavin_delta() {
  let mut g = crossing().with_seed(Deterministic::new(32));
  g.n_paths = 256;
  let base = g.delta().mean;
  g.s *= 1e-20;
  g.k *= 1e-20;
  let small = g.delta().mean;
  assert!((small - base).abs() < 1e-11, "{small} vs {base}");
}
