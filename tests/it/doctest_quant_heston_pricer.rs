// docs: quant#heston--semi-closed-form-pricer
//! HestonParams holds five model parameters. Each query supplies spot, strike, rates and expiry.

use stochastic_rs::quant::OptionType;
use stochastic_rs::quant::pricing::heston::HestonParams;
use stochastic_rs::quant::pricing::heston::HestonPricer;
use stochastic_rs::traits::ModelPricer;

#[test]
fn heston_pricer_price_and_greeks() {
  let model = HestonPricer::new(HestonParams::new(0.04, 2.0, 0.04, 0.3, -0.5));
  let (s, k, r, q, tau) = (100.0, 100.0, 0.03, 0.0, 1.0);

  let price = model.price_call(s, k, r, q, tau);
  let g = model.greeks(s, k, r, q, tau, OptionType::Call);

  assert!(price > 0.0);
  assert!((0.0..=1.0).contains(&g.delta));
  assert!(g.vega > 0.0);
  assert!(g.vanna.is_finite());
}
