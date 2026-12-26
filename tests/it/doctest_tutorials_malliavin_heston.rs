// docs: tutorials/malliavin-greeks
//! Compare three Heston delta estimates with a central spot bump.

use stochastic_rs::quant::pricing::heston::HestonParams;
use stochastic_rs::quant::pricing::heston::HestonPricer;
use stochastic_rs::quant::pricing::malliavin_greeks::HestonMalliavinGreeks;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::GreeksExt;
use stochastic_rs::traits::ModelPricer;

#[test]
fn heston_delta() {
  let params = HestonParams::new(0.04, 1.5, 0.04, 0.2, -0.5);
  let model = HestonMalliavinGreeks::new(params, 100.0, 100.0, 0.03, 1.0, 4096, 33)
    .with_seed(Deterministic::new(52));
  let pricer = HestonPricer::new(params);
  let price = |s| pricer.price_call(s, 100.0, 0.03, 0.0, 1.0);
  let bump = (price(100.01) - price(99.99)) / 0.02;
  let conditional = GreeksExt::delta(&model).unwrap();
  for delta in [conditional, model.delta_pathwise(), model.delta_el_khatib()] {
    println!(
      "delta = {:.5}, SE = {:.5}, bump = {bump:.5}",
      delta.mean, delta.std_err
    );
    assert!((delta.mean - bump).abs() < 6.0 * delta.std_err + 0.01);
  }
}
