use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::QuantError;

#[test]
fn product_rule_adds_the_off_diagonal_weight_correction() {
  let spots = array![100.0, 80.0];
  let variances = [0.04_f64, 0.09];
  let ito = [0.1_f64, -0.2];
  let r = 0.03;
  let tau = 1.0;
  let mut prices = Array2::<f64>::zeros((2, 2));
  let mut vols = Array2::<f64>::zeros((2, 2));
  for asset in 0..2 {
    prices[[asset, 0]] = spots[asset];
    prices[[asset, 1]] = spots[asset] * ((r - 0.5 * variances[asset]) * tau + ito[asset]).exp();
    vols[[asset, 0]] = variances[asset];
    vols[[asset, 1]] = variances[asset];
  }
  let paths = MultiHestonPaths {
    prices,
    vols,
    n_assets: 2,
    n_steps: 2,
    conditional_weights_exact: true,
  };
  let gamma_inv = paths.gamma_inv(Array2::<f64>::eye(2).view(), tau);
  let weights = paths
    .try_malliavin_weights(gamma_inv.view(), 0, r, tau, spots.view())
    .unwrap();
  let terminal = paths.terminal_prices_array();
  let tangent = terminal[0] / spots[0];
  let ordinary = Array1::from_shape_fn(2, |i| {
    tangent
      * (0..2)
        .map(|j| gamma_inv[[i, j]] * terminal[j] * ito[j])
        .sum::<f64>()
  });

  assert!((weights[0] - ordinary[0]).abs() < 1e-12);
  assert!((weights[1] - ordinary[1] - tangent / terminal[1]).abs() < 1e-12);
}

fn two_asset_paths() -> MultiHestonPaths<f64> {
  let mut prices = Array2::<f64>::zeros((2, 2));
  let mut vols = Array2::<f64>::from_elem((2, 2), 0.04);
  for (asset, (spot, end)) in [(100.0, 104.0), (80.0, 77.0)].into_iter().enumerate() {
    prices[[asset, 0]] = spot;
    prices[[asset, 1]] = end;
    vols[[asset, 1]] = 0.05;
  }
  MultiHestonPaths {
    prices,
    vols,
    n_assets: 2,
    n_steps: 2,
    conditional_weights_exact: true,
  }
}

#[test]
fn replacing_either_grid_invalidates_the_conditional_weights() {
  let paths = two_asset_paths();
  assert!(paths.supports_conditional_malliavin_weights());
  for changed in [
    paths.clone().with_prices(paths.prices().clone()),
    paths.clone().with_vols(paths.vols().clone()),
  ] {
    assert!(!changed.supports_conditional_malliavin_weights());
    assert!(
      changed
        .try_malliavin_weights(
          Array2::eye(2).view(),
          0,
          0.03,
          1.0,
          array![100.0, 80.0].view()
        )
        .is_err()
    );
  }
}

/// The panicking twin of `try_malliavin_weights`, at its signature: the same weights, its error as
/// the panic.
#[test]
fn malliavin_weights_is_the_panicking_twin_of_the_fallible_form() {
  let (paths, spots) = (two_asset_paths(), array![100.0, 80.0]);
  let gamma_inv = paths.gamma_inv(Array2::<f64>::eye(2).view(), 1.0);
  let weights = paths.malliavin_weights(gamma_inv.view(), 1, 0.03, 1.0, spots.view());
  let fallible = paths.try_malliavin_weights(gamma_inv.view(), 1, 0.03, 1.0, spots.view());
  assert_eq!(weights, fallible.unwrap());
}

#[test]
#[should_panic(expected = "invalid spots: spot 0 must be finite and positive, got -100.0")]
fn malliavin_weights_panics_with_the_fallible_forms_error() {
  let paths = two_asset_paths();
  let gamma_inv = paths.gamma_inv(Array2::<f64>::eye(2).view(), 1.0);
  paths.malliavin_weights(gamma_inv.view(), 0, 0.03, 1.0, array![-100.0, 80.0].view());
}

#[test]
fn log_euler_reconstructs_the_price_noise_exactly() {
  let asset = super::super::AssetParams {
    s: 100.0,
    v0: 0.04,
    kappa: 1.0,
    theta: 0.04,
    sigma: 0.0,
    rho: 0.0,
  };
  let params = MultiHestonParams {
    assets: vec![asset.clone(), asset],
    cross_corr: Array2::<f64>::eye(2),
    r: 0.05,
    tau: 1.0,
    n_steps: 17,
  };
  let paths = params.sample(&Deterministic::new(0x10_6e_01));

  for asset in 0..2 {
    let terminal = paths.prices[[asset, paths.n_steps - 1]];
    let reconstructed = params.assets[asset].s
      * ((params.r - 0.5 * params.assets[asset].v0) * params.tau
        + paths.ito_integral(asset, params.r, params.tau))
      .exp();
    assert!((terminal - reconstructed).abs() < 1e-10);
  }
}

#[test]
fn paths_with_stochastic_leverage_reject_conditional_weights() {
  let leveraged = super::super::AssetParams {
    s: 100.0,
    v0: 0.04,
    kappa: 1.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.5,
  };
  let independent = super::super::AssetParams {
    rho: 0.0,
    ..leveraged.clone()
  };
  let params = MultiHestonParams {
    assets: vec![leveraged, independent],
    cross_corr: Array2::<f64>::eye(2),
    r: 0.05,
    tau: 1.0,
    n_steps: 3,
  };
  let paths = params.sample(&Deterministic::new(0x1e_ee_01));
  let covariance_error = paths
    .try_gamma_inv(Array2::<f64>::eye(2).view(), params.tau)
    .unwrap_err();
  let error = paths
    .try_malliavin_weights(
      Array2::<f64>::eye(2).view(),
      0,
      params.r,
      params.tau,
      array![100.0, 100.0].view(),
    )
    .unwrap_err();

  assert!(matches!(covariance_error, QuantError::Unsupported { .. }));
  assert!(covariance_error.to_string().contains("stochastic leverage"));
  assert!(matches!(error, QuantError::Unsupported { .. }));
  assert!(error.to_string().contains("price-noise independence"));
}
