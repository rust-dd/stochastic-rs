use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

#[test]
fn sample_returns_two_paths() {
  let dkj = DuffieKanJumpExp::<f64>::new(
    0.5,
    0.04,
    0.5,
    -0.3,
    0.01,
    0.0,
    0.0,
    0.01,
    0.0,
    0.5,
    0.0,
    0.005,
    0.5,
    0.01,
    64,
    Some(0.05),
    Some(0.05),
    Some(1.0),
    Unseeded,
  );
  let [r, x] = dkj.sample();
  assert_eq!(r.len(), 64);
  assert_eq!(x.len(), 64);
}

#[test]
fn grouped_factors_match_the_positional_paths_and_next_seed() {
  let seed = || Deterministic::new(876);
  let grouped = DuffieKanJumpExp::<f64, _>::from_factors(
    DuffieKanLoading::new(0.5, 0.04, 0.7, -0.3),
    DuffieKanFactor::new(-0.3, 0.1, 0.01, 0.02, Some(0.05)),
    DuffieKanFactor::new(0.4, -0.5, 0.02, 0.01, Some(0.04)),
    2.,
    0.04,
    TimeGrid::new(17, Some(0.5)),
    seed(),
  );
  let positional = DuffieKanJumpExp::new(
    0.5,
    0.04,
    0.7,
    -0.3,
    -0.3,
    0.1,
    0.01,
    0.02,
    0.4,
    -0.5,
    0.02,
    0.01,
    2.,
    0.04,
    17,
    Some(0.05),
    Some(0.04),
    Some(0.5),
    seed(),
  );
  assert_eq!(grouped.sample(), positional.sample());
  assert_eq!(grouped.sample_par(5), positional.sample_par(5));
  assert_eq!(grouped.sample(), positional.sample());
}

#[test]
#[should_panic(expected = "rho must satisfy")]
fn grouped_factors_validate_the_driver_correlation() {
  let factor = DuffieKanFactor::new(0.1, 0.2, 0.03, 0.01, None);
  let loading = DuffieKanLoading {
    alpha: 0.5,
    beta: 0.04,
    gamma: 0.7,
    rho: -1.1,
  };
  let _ = DuffieKanJumpExp::<f64>::from_factors(
    loading,
    factor,
    factor,
    2.,
    0.04,
    TimeGrid::new(17, None),
    Unseeded,
  );
}
