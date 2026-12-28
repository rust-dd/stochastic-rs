use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

#[test]
#[should_panic(expected = "v1_0 must satisfy `v1_0 >= T::zero()`, got v1_0 = -0.01")]
fn negative_initial_variance_panics() {
  let _ = DoubleHeston::new(
    100.0_f64,
    -0.01,
    0.02,
    1.0,
    0.04,
    0.3,
    -0.5,
    0.5,
    0.04,
    0.2,
    -0.3,
    0.0,
    8,
    Some(1.0),
    VarianceBoundary::Absorption,
    Unseeded,
  );
}

#[test]
fn the_output_names_its_slots() {
  let DoubleHestonPaths { s, v1, v2, .. } = DoubleHeston::new(
    100.0_f64,
    0.02,
    0.02,
    3.0,
    0.02,
    0.4,
    -0.6,
    0.5,
    0.02,
    0.2,
    -0.3,
    0.05,
    64,
    Some(1.0),
    VarianceBoundary::Absorption,
    Unseeded,
  )
  .sample();
  assert_eq!((s.len(), v1.len(), v2.len()), (64, 64, 64));
}

#[test]
fn variance_paths_stay_non_negative() {
  let p = DoubleHeston::new(
    100.0_f64,
    0.02,
    0.02,
    3.0,
    0.02,
    0.4,
    -0.6,
    0.5,
    0.02,
    0.2,
    -0.3,
    0.05,
    128,
    Some(1.0),
    VarianceBoundary::Reflect,
    Unseeded,
  );
  let DoubleHestonPaths { v1, v2, .. } = p.sample();
  assert!(v1.iter().all(|x| *x >= 0.0));
  assert!(v2.iter().all(|x| *x >= 0.0));
}

#[test]
fn stock_path_is_finite() {
  let p = DoubleHeston::new(
    100.0_f64,
    0.02,
    0.02,
    3.0,
    0.02,
    0.4,
    -0.6,
    0.5,
    0.02,
    0.2,
    -0.3,
    0.05,
    64,
    Some(0.5),
    VarianceBoundary::Reflect,
    Deterministic::new(42),
  );
  let s = p.sample().s;
  assert!(s.iter().all(|x| x.is_finite()));
}

#[test]
fn grouped_variances_match_the_positional_paths_and_next_seed() {
  let seed = || Deterministic::new(876);
  let first = DoubleHestonFactor::new(0.03, 3.0, 0.02, 0.4, -0.6);
  let second = DoubleHestonFactor::new(0.01, 0.5, 0.04, 0.2, -0.3);
  let grouped = DoubleHeston::<f64, _>::from_factors(
    99.,
    first,
    second,
    0.05,
    TimeGrid::new(17, Some(0.5)),
    VarianceBoundary::Reflect,
    seed(),
  );
  let positional = DoubleHeston::new(
    99.,
    0.03,
    0.01,
    3.,
    0.02,
    0.4,
    -0.6,
    0.5,
    0.04,
    0.2,
    -0.3,
    0.05,
    17,
    Some(0.5),
    VarianceBoundary::Reflect,
    seed(),
  );
  assert_eq!(grouped.sample(), positional.sample());
  assert_eq!(grouped.sample_par(5), positional.sample_par(5));
  assert_eq!(grouped.sample(), positional.sample());
}

#[test]
#[should_panic(expected = "sigma2 must satisfy")]
fn grouped_variances_validate_a_changed_factor() {
  let first = DoubleHestonFactor::new(0.03, 3., 0.02, 0.4, -0.6);
  let second = DoubleHestonFactor {
    sigma: -1.,
    ..first
  };
  let _ = DoubleHeston::<f64>::from_factors(
    100.,
    first,
    second,
    0.,
    TimeGrid::new(17, None),
    VarianceBoundary::Reflect,
    Unseeded,
  );
}
