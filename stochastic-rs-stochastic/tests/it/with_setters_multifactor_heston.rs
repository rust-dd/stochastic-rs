use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::traits::ProcessExt;
use stochastic_rs_stochastic::volatility::multifactor_heston::MultifactorHeston;

fn model(
  rho: [f64; 3],
  n: usize,
  t: Option<f64>,
  seed: u64,
) -> MultifactorHeston<f64, 3, Deterministic> {
  MultifactorHeston::new(
    100.0,
    [0.01, 0.02, 0.03],
    [1.5, 1.8, 2.0],
    [0.01, 0.02, 0.03],
    [0.1, 0.15, 0.2],
    rho,
    0.03,
    n,
    t,
    Deterministic::new(seed),
  )
}

#[test]
fn changing_correlations_or_the_grid_refreshes_every_factor() {
  let base = model([0.0; 3], 17, Some(0.5), 71);
  let _ = base.sample();
  let position = base.seed().current();
  for changed in [
    base.clone().with_rho([-0.5, 0.3, -0.1]),
    base.clone().with_points(25),
    base.clone().with_horizon(None),
  ] {
    let fresh = model(*changed.rho(), changed.n(), changed.t(), position);
    assert_eq!(changed.seed().current(), position);
    let actual = changed.sample();
    assert_eq!(actual, fresh.sample());
    assert_ne!(actual, base.clone().sample());
  }
}

#[test]
#[should_panic(expected = "rho[1] must satisfy")]
fn the_strict_unit_bound_still_applies_to_every_factor() {
  let _ = model([0.0; 3], 17, None, 71).with_rho([0.0, 1.0, 0.0]);
}

#[test]
fn replacing_factor_arrays_preserves_the_driver_order() {
  let rho = [-0.5, 0.3, -0.1];
  let changed = model(rho, 17, None, 71)
    .with_s0(91.0)
    .with_v0([0.015, 0.04, 0.035])
    .with_kappa([1.8, 2.3, 0.0])
    .with_theta([0.02, 0.05, 0.04])
    .with_sigma([0.12, 0.18, 0.24])
    .with_mu(-0.02)
    .with_seed(Deterministic::new(31));
  let fresh = MultifactorHeston::new(
    91.0,
    [0.015, 0.04, 0.035],
    [1.8, 2.3, 0.0],
    [0.02, 0.05, 0.04],
    [0.12, 0.18, 0.24],
    rho,
    -0.02,
    17,
    None,
    Deterministic::new(31),
  );
  assert_eq!(changed.sample(), fresh.sample());
}
