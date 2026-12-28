use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

#[test]
fn sample_returns_two_paths() {
  let dk = DuffieKan::<f64>::new(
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
    64,
    Some(0.05),
    Some(0.05),
    Some(1.0),
    Unseeded,
  );
  let [r, x] = dk.sample();
  assert_eq!(r.len(), 64);
  assert_eq!(x.len(), 64);
}

#[test]
fn grouped_factors_match_the_positional_paths_and_next_seed() {
  let seed = || Deterministic::new(876);
  let grouped = DuffieKan::<f64, _>::from_factors(
    DuffieKanLoading::new(0.5, 0.04, 0.7, -0.3),
    DuffieKanFactor::new(-0.3, 0.1, 0.01, 0.02, Some(0.05)),
    DuffieKanFactor::new(0.4, -0.5, 0.02, 0.01, Some(0.04)),
    TimeGrid::new(17, None),
    seed(),
  );
  let positional = DuffieKan::new(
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
    17,
    Some(0.05),
    Some(0.04),
    None,
    seed(),
  );
  assert_eq!(grouped.sample(), positional.sample());
  assert_eq!(grouped.sample_par(5), positional.sample_par(5));
  assert_eq!(grouped.sample(), positional.sample());
}

#[test]
#[should_panic(expected = "n must satisfy")]
fn grouped_factors_validate_a_changed_grid() {
  let factor = DuffieKanFactor::new(0.1, 0.2, 0.03, 0.01, None);
  let mut grid = TimeGrid::new(17, None);
  grid.points = 1;
  let _ = DuffieKan::<f64>::from_factors(
    DuffieKanLoading::new(0.5, 0.04, 0.7, -0.3),
    factor,
    factor,
    grid,
    Unseeded,
  );
}
