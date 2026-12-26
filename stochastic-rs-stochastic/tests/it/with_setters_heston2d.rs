use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::params::VarianceBoundary;
use stochastic_rs_stochastic::traits::ProcessExt;
use stochastic_rs_stochastic::volatility::heston2d::Heston2D;

fn model(rho: [f64; 6], seed: u64) -> Heston2D<f64, Deterministic> {
  Heston2D::new(
    [4.6, 4.7],
    [0.04, 0.06],
    [0.01, 0.02],
    [0.03, 0.05],
    [1.5, 1.8],
    [0.1, 0.25],
    rho,
    33,
    Some(0.75),
    VarianceBoundary::FullTruncation,
    Deterministic::new(seed),
  )
}

#[test]
fn replacing_the_six_correlations_refactors_the_four_drivers() {
  let base = model([0.0; 6], 17);
  let _ = base.sample();
  let position = base.seed().current();
  let rho = [0.2, -0.5, 0.1, -0.05, -0.4, 0.3];
  let changed = base.clone().with_rho(rho);
  assert_eq!(changed.rho(), &rho);
  let actual = changed.sample();
  assert_eq!(actual, model(rho, position).sample());
  assert_ne!(actual, base.sample());
}

#[test]
#[should_panic(expected = "rho must satisfy")]
fn a_non_semidefinite_correlation_is_rejected_on_replacement() {
  let _ = model([0.0; 6], 17).with_rho([0.9, 0.9, 0.0, -0.9, 0.0, 0.0]);
}

#[test]
fn replacing_asset_inputs_preserves_the_packed_correlation() {
  let rho = [0.2, -0.5, 0.1, -0.05, -0.4, 0.3];
  let changed = model(rho, 17)
    .with_x0([4.3, 4.5])
    .with_v0([0.03, 0.09])
    .with_mu([0.05, -0.01])
    .with_theta([0.02, 0.08])
    .with_kappa([1.2, 1.6])
    .with_sigma([0.18, 0.3])
    .with_points(17)
    .with_horizon(None)
    .with_boundary(VarianceBoundary::Reflect)
    .with_seed(Deterministic::new(29));
  let fresh = Heston2D::new(
    [4.3, 4.5],
    [0.03, 0.09],
    [0.05, -0.01],
    [0.02, 0.08],
    [1.2, 1.6],
    [0.18, 0.3],
    rho,
    17,
    None,
    VarianceBoundary::Reflect,
    Deterministic::new(29),
  );
  assert_eq!(changed.boundary(), VarianceBoundary::Reflect);
  assert_eq!(changed.sample(), fresh.sample());
}
