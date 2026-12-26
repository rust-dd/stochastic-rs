use ndarray::array;
use stochastic_rs_quant::pricing::malliavin_thalmaier::MultiHestonPaths;
use stochastic_rs_quant::vol_surface::SmileSlice;

#[test]
fn the_smile_and_its_atm_variance_track_the_supplied_vols_and_expiry() {
  let k = vec![-0.1, 0.0, 0.1];
  let vols = vec![0.31, 0.22, 0.23];
  let s = SmileSlice::new(k, vec![0.2; 3], 100.0, 1.0)
    .with_tau(1.5)
    .with_implied_vols(vols.clone())
    .with_log_moneyness(vec![-0.15, 0.0, 0.1])
    .with_forward(102.0);
  assert_eq!(s.log_moneyness(), &[-0.15, 0.0, 0.1]);
  assert_eq!(s.implied_vols(), vols);
  assert_eq!(s.forward(), 102.0);
  assert_eq!(s.tau(), 1.5);
  for (iv, w) in vols.iter().zip(s.total_variance()) {
    assert_eq!(*w, iv * iv * s.tau());
  }
  assert_eq!(s.to_ssvi_slice().theta, 0.22 * 0.22 * 1.5);
  let empty = SmileSlice::new(vec![], vec![], 100.0, 1.0);
  assert!(empty.total_variance().is_empty());
  assert_eq!(empty.to_ssvi_slice().theta, 0.0);
}

#[test]
#[should_panic(expected = "implied_vols.len()")]
fn smile_updates_need_one_vol_per_coordinate() {
  let _ = SmileSlice::new(vec![0.0], vec![0.25], 100.0, 1.0).with_implied_vols(vec![]);
}

#[test]
fn custom_paths_get_their_dimensions_from_the_grid_and_no_exact_weight_certificate() {
  let prices = array![[101.0, 102.0, 97.0]];
  let variances = array![[0.04, 0.045, 0.05]];
  let paths = MultiHestonPaths::from_paths(prices.clone(), variances.clone());
  assert_eq!((paths.n_assets(), paths.n_steps()), (1, 3));
  assert_eq!(paths.prices(), &prices);
  assert_eq!(paths.vols(), &variances);
  assert_eq!(paths.terminal_prices(), vec![97.0]);
  assert!(!paths.supports_conditional_malliavin_weights());
}

#[test]
#[should_panic(expected = "vols.dim() == prices.dim()")]
fn custom_variances_must_match_the_price_grid() {
  let _ = MultiHestonPaths::from_paths(array![[100.0, 101.0]], array![[0.04, 0.04, 0.04]]);
}

#[test]
#[should_panic(expected = "n_steps >= 2")]
fn custom_paths_need_a_time_step() {
  let _ = MultiHestonPaths::from_paths(array![[100.0]], array![[0.04]]);
}
