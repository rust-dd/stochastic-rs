// docs: tutorials/malliavin-greeks
//! Price a joint digital and compare its delta and cross-gamma with a product of normal CDFs.

use stochastic_rs::distributions::special::norm_cdf;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::quant::pricing::malliavin_thalmaier::AssetParams;
use stochastic_rs::quant::pricing::malliavin_thalmaier::MtGreeks;
use stochastic_rs::quant::pricing::malliavin_thalmaier::MtPayoff;
use stochastic_rs::quant::pricing::malliavin_thalmaier::MultiHestonParams;
use stochastic_rs::simd_rng::Deterministic;

#[test]
fn joint_digital() {
  let asset = AssetParams::new(100.0, 0.04, 0.0, 0.04, 0.0, 0.0);
  let params = MultiHestonParams::new(vec![asset; 2], Array2::<f64>::eye(2), 0.0, 1.0, 2);
  let model = MtGreeks::new(params, 0.01, 4096).with_seed(Deterministic::new(42));
  let payoff = MtPayoff::DigitalPut2D {
    strikes: [100.0; 2],
  };
  let deltas = model.try_all_deltas(&payoff).unwrap();
  let cross = model.try_cross_gamma(&payoff, 0, 1).unwrap();
  let vega = model.vega(&payoff, 0);
  let pdf = (-0.005_f64).exp() / (2.0 * std::f64::consts::PI).sqrt();
  let cdf = norm_cdf(0.1);
  assert!((model.price(&payoff) - cdf * cdf).abs() < 0.05);
  assert!((deltas[0] + cdf * pdf / 20.0).abs() < 0.003);
  assert!((cross - (pdf / 20.0).powi(2)).abs() < 0.0002);
  println!("deltas = {deltas:.6}, cross-gamma = {cross:.7}, vega = {vega:.5}");
}
