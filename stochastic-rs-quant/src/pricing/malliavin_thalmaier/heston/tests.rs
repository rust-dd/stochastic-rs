use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

fn two_asset_params() -> MultiHestonParams<f64> {
  let asset = AssetParams {
    s: 100.0,
    v0: 0.04,
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: 0.0,
  };
  let mut cross_corr = Array2::<f64>::eye(2);
  cross_corr[[0, 1]] = 0.5;
  cross_corr[[1, 0]] = 0.5;
  MultiHestonParams {
    assets: vec![asset.clone(), asset],
    cross_corr,
    r: 0.05,
    tau: 1.0,
    n_steps: 100,
  }
}

#[test]
fn simulation_positive_prices() {
  let terminal = two_asset_params()
    .sample(&Deterministic::new(0x51_00_01))
    .terminal_prices_array();
  assert!(terminal[0] > 0.0, "S1_T = {}", terminal[0]);
  assert!(terminal[1] > 0.0, "S2_T = {}", terminal[1]);
}

#[test]
fn malliavin_cov_positive_definite() {
  let params = two_asset_params();
  let paths = params.sample(&Deterministic::new(0xc0_aa_01));
  let gamma = paths.malliavin_cov(params.cross_corr.view(), params.tau);
  let determinant = gamma[[0, 0]] * gamma[[1, 1]] - gamma[[0, 1]] * gamma[[1, 0]];
  assert!(determinant > 0.0, "det(gamma) = {determinant}");
  assert!(gamma[[0, 0]] > 0.0);
}

#[test]
fn changing_shocks_reproduce_the_log_returns_and_conditional_covariance() {
  let mut params = two_asset_params();
  params.n_steps = 5;
  let shocks = [
    [1.0, 0.0, -0.5, 0.5],
    [-0.5, 0.25, 0.0, -0.25],
    [0.0, -1.0, 0.5, 0.0],
    [0.25, 0.5, 0.0, 0.25],
  ];
  let mut draws = shocks.iter();
  let paths = params.sample_with_fill(|out| out.copy_from_slice(draws.next().unwrap()));
  assert!(draws.next().is_none());

  let mut s = [100.0_f64; 2];
  let mut v = [0.04_f64; 2];
  let mut integrated = Array2::<f64>::zeros((2, 2));
  for (step, z) in shocks.iter().enumerate() {
    let correlated = [z[0], 0.5 * z[0] + 0.75_f64.sqrt() * z[1]];
    for i in 0..2 {
      for j in 0..2 {
        integrated[[i, j]] += 0.25 * (v[i] * v[j]).sqrt();
      }
    }
    for i in 0..2 {
      let root = v[i].sqrt();
      s[i] *= ((0.05 - 0.5 * v[i]) * 0.25 + 0.5 * root * correlated[i]).exp();
      v[i] += 0.5 * (0.04 - v[i]) + 0.15 * root * z[2 + i];
      assert!((paths.prices[[i, step + 1]] - s[i]).abs() < 1e-12);
      assert!((paths.vols[[i, step + 1]] - v[i]).abs() < 1e-14);
    }
  }
  let gamma = paths.malliavin_cov(params.cross_corr.view(), params.tau);
  for ((i, j), &actual) in gamma.indexed_iter() {
    let expected = s[i] * s[j] * params.cross_corr[[i, j]] * integrated[[i, j]];
    assert!((actual - expected).abs() < 1e-12 * expected);
  }
}
