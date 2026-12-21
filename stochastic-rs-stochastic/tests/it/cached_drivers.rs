//! Updating a cached driver must match fresh construction at the same stream position.
use ndarray::Array2;
use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::diffusion::multi_gbm::MultiGbm;
use stochastic_rs_stochastic::diffusion::wishart::Wishart;
use stochastic_rs_stochastic::interest::hull_white_2f::HullWhite2F;
use stochastic_rs_stochastic::jump::kou::Kou;
use stochastic_rs_stochastic::jump::levy_diffusion::LevyDiffusion;
use stochastic_rs_stochastic::noise::mcgns::Mcgns;
use stochastic_rs_stochastic::process::cbms::Cbms;
use stochastic_rs_stochastic::traits::ProcessExt;

fn seed() -> Deterministic {
  Deterministic::new(37)
}

fn correlation() -> Array2<f64> {
  array![[1.0, -0.6], [-0.6, 1.0]]
}

#[test]
fn replacing_a_correlation_matrix_updates_the_factor_and_keeps_the_advanced_seed() {
  let process = Mcgns::new(Array2::eye(3), 5, None, seed());
  let _ = process.sample();
  let next = process.seed().clone();
  let changed = process.with_rho(correlation());
  let fresh = Mcgns::new(correlation(), 5, None, next);
  assert_eq!(changed.rho(), &correlation());
  assert_eq!(changed.cholesky(), fresh.cholesky());
  assert_eq!(changed.sample(), fresh.sample());
  let changed = changed
    .with_increments(1)
    .with_horizon(Some(0.3))
    .with_seed(seed());
  assert_eq!(changed.dt(), 0.3);
  assert_eq!(
    changed.sample(),
    Mcgns::new(correlation(), 1, Some(0.3), seed()).sample()
  );
}

#[test]
fn a_new_basket_rebuilds_the_driver_for_one_fewer_increment_than_points() {
  let process = MultiGbm::new(
    array![0.1],
    array![0.2],
    Array2::eye(1),
    8,
    array![3.0],
    None,
    seed(),
  );
  let _ = process.sample();
  let next = process.seed().clone();
  let mu = array![0.1, -0.05];
  let sigma = array![0.3, 0.15];
  let x0 = array![2.0, 7.0];
  let changed = process.with_assets(mu.clone(), sigma.clone(), correlation(), x0.clone());
  let fresh = MultiGbm::new(mu, sigma, correlation(), 8, x0, None, next);
  assert_eq!(changed.sample(), fresh.sample());
  let changed = changed
    .with_points(19)
    .with_horizon(Some(0.5))
    .with_rho(Array2::eye(2))
    .with_mu(array![0.2, 0.05])
    .with_sigma(array![0.1, 0.4])
    .with_x0(array![1.0, 5.0])
    .with_seed(seed());
  let fresh = MultiGbm::new(
    array![0.2, 0.05],
    array![0.1, 0.4],
    Array2::eye(2),
    19,
    array![1.0, 5.0],
    Some(0.5),
    seed(),
  );
  assert_eq!(changed.assets(), 2);
  assert_eq!(changed.n(), 19);
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn a_wishart_grid_or_dynamics_change_recomputes_the_transition_maps() {
  let zero = Array2::zeros((1, 1));
  let process = Wishart::new(3.0, zero.clone(), zero, Array2::eye(1), 5, None, seed());
  assert_eq!(process.noise_rank(), 0);
  let b = array![[-0.2, 0.1], [0.0, -0.1]];
  let a = array![[0.1, 0.0], [0.0, 0.2]];
  let x0 = array![[0.8, 0.2], [0.2, 1.0]];
  let changed = process.with_matrices(b.clone(), a.clone(), x0.clone());
  let fresh = Wishart::new(3.0, b, a, x0, 5, None, seed());
  assert_eq!(changed.noise_rank(), 2);
  assert_eq!(changed.sample(), fresh.sample());
  let next = fresh.seed().clone();
  let changed = changed.with_points(8).with_horizon(Some(0.25));
  let fresh = Wishart::new(
    3.0,
    fresh.b().clone(),
    fresh.a().clone(),
    fresh.x0().clone(),
    8,
    Some(0.25),
    next,
  );
  assert_eq!(changed.sample(), fresh.sample());
  let changed = changed
    .with_alpha(4.0)
    .with_b(Array2::zeros((2, 2)))
    .with_a(array![[0.2, 0.0], [0.0, 0.0]])
    .with_x0(Array2::eye(2))
    .with_seed(seed());
  let fresh = Wishart::new(
    4.0,
    Array2::zeros((2, 2)),
    array![[0.2, 0.0], [0.0, 0.0]],
    Array2::eye(2),
    8,
    Some(0.25),
    seed(),
  );
  assert_eq!(changed.noise_rank(), 1);
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn a_pair_of_brownian_paths_uses_the_replaced_grid_and_correlation() {
  let process = Cbms::new(0.8, 6, None, seed());
  let _ = process.sample();
  let next = process.seed().clone();
  let changed = process
    .with_rho(-0.4)
    .with_points(17)
    .with_horizon(Some(2.0));
  let fresh = Cbms::new(-0.4, 17, Some(2.0), next);
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(
    changed.with_seed(seed()).sample(),
    Cbms::new(-0.4, 17, Some(2.0), seed()).sample()
  );
}

fn slope(t: f64) -> f64 {
  0.03 + t * 0.02
}

#[test]
fn the_two_rate_factors_share_the_rebuilt_noise() {
  let process = HullWhite2F::new(
    slope as fn(f64) -> f64,
    0.1,
    0.2,
    0.3,
    0.4,
    0.6,
    None,
    None,
    6,
    seed(),
  );
  let changed = process
    .with_a(0.2)
    .with_b(0.4)
    .with_sigma1(0.1)
    .with_sigma2(0.05)
    .with_x0(Some(0.04))
    .with_rho(-0.3)
    .with_points(27)
    .with_horizon(Some(1.5))
    .with_theta((|t| 0.03 + t * 0.04) as fn(f64) -> f64)
    .with_seed(seed());
  let fresh = HullWhite2F::new(
    (|t| 0.03 + t * 0.04) as fn(f64) -> f64,
    0.2,
    0.1,
    0.05,
    -0.3,
    0.4,
    Some(0.04),
    Some(1.5),
    27,
    seed(),
  );
  assert_eq!(changed.theta().call(0.25), 0.04);
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn replacing_a_jump_seed_restarts_both_streams() {
  let law = || SimdNormal::new(0.0, 0.1);
  let kou = Kou::new(
    0.03,
    0.15,
    20.0,
    0.02,
    law(),
    9,
    None,
    None,
    Deterministic::new(5),
  );
  let _ = kou.sample();
  let changed = kou
    .with_alpha(0.05)
    .with_sigma(0.2)
    .with_theta(0.01)
    .with_points(27)
    .with_x0(Some(1.0))
    .with_horizon(Some(1.5))
    .with_seed(seed());
  let fresh = Kou::new(
    0.05,
    0.2,
    20.0,
    0.01,
    law(),
    27,
    Some(1.0),
    Some(1.5),
    seed(),
  );
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(changed.sample(), fresh.sample());

  let levy = LevyDiffusion::new(0.1, 0.3, 20.0, law(), 9, None, None, Deterministic::new(5));
  let _ = levy.sample();
  let changed = levy
    .with_gamma(0.2)
    .with_sigma(0.1)
    .with_points(27)
    .with_x0(Some(1.0))
    .with_horizon(Some(1.5))
    .with_seed(seed());
  let fresh = LevyDiffusion::new(0.2, 0.1, 20.0, law(), 27, Some(1.0), Some(1.5), seed());
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn each_transition_input_updates_the_wishart_maps_immediately() {
  let process = Wishart::new(
    3.0,
    Array2::zeros((2, 2)),
    Array2::eye(2),
    Array2::eye(2),
    5,
    None,
    seed(),
  );
  let check = |process: &Wishart<f64, Deterministic>| {
    let fresh = Wishart::new(
      process.alpha(),
      process.b().clone(),
      process.a().clone(),
      process.x0().clone(),
      process.n(),
      process.t(),
      process.seed().clone(),
    );
    assert_eq!(process.sample(), fresh.sample());
  };
  let process = process.with_b(array![[-0.2, 0.1], [0.0, -0.1]]);
  check(&process);
  let process = process.with_a(array![[0.1, 0.0], [0.0, 0.2]]);
  check(&process);
  let process = process.with_points(11);
  check(&process);
  check(&process.with_horizon(Some(2.0)));
}

#[test]
fn changing_the_diffusion_preserves_the_advanced_jump_stream() {
  let make = |sigma| {
    Kou::new(
      0.03,
      sigma,
      20.0,
      0.02,
      SimdNormal::new(0.0, 0.1),
      9,
      Some(1.0),
      None,
      seed(),
    )
  };
  let changed = make(0.3);
  let fresh = make(0.1);
  let _ = changed.sample();
  let _ = fresh.sample();
  let changed = changed.with_sigma(0.1);
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(changed.sample_par(4), fresh.sample_par(4));
}

#[test]
#[should_panic(expected = "mu.len() must satisfy")]
fn an_individual_asset_update_cannot_resize_the_basket() {
  let _ = MultiGbm::new(
    array![0.1],
    array![0.2],
    Array2::eye(1),
    8,
    array![3.0],
    None,
    seed(),
  )
  .with_rho(correlation());
}

#[test]
#[should_panic(expected = "alpha must satisfy")]
fn the_wishart_degree_is_checked_against_the_new_dimension() {
  let _ = Wishart::new(
    0.5_f64,
    Array2::zeros((1, 1)),
    Array2::eye(1),
    Array2::eye(1),
    5,
    None,
    seed(),
  )
  .with_matrices(Array2::zeros((2, 2)), Array2::eye(2), Array2::eye(2));
}

#[test]
#[should_panic(expected = "rho must satisfy")]
fn a_new_correlation_cannot_exceed_one() {
  let _ = Cbms::new(0.1_f64, 10, None, seed()).with_rho(1.1);
}

#[cfg(metal_backend)]
#[test]
fn a_new_basket_or_matrix_dimension_keeps_the_device_handle() {
  use stochastic_rs_stochastic::device::Metal;

  let backend = Metal::new(2).with_batch_budget(12345);
  let basket = MultiGbm::new(
    array![0.1_f32],
    array![0.2],
    Array2::eye(1),
    8,
    array![3.0],
    None,
    seed(),
  )
  .with_backend(backend.clone())
  .with_assets(
    array![0.1, 0.2],
    array![0.2, 0.1],
    Array2::eye(2),
    array![3.0, 4.0],
  );
  assert_eq!(basket.backend(), &backend);
  let matrix = Wishart::new(
    3.0_f32,
    Array2::zeros((1, 1)),
    Array2::eye(1),
    Array2::eye(1),
    5,
    None,
    seed(),
  )
  .with_backend(backend.clone())
  .with_matrices(Array2::zeros((2, 2)), Array2::eye(2), Array2::eye(2));
  assert_eq!(matrix.backend(), &backend);
}
