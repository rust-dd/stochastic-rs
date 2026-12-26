// docs: quant#european-rate-options-under-g2
//! The same swap from a cap and floor or from European swaptions.

use stochastic_rs::quant::instruments::InterestRateOptionKind::Cap;
use stochastic_rs::quant::instruments::InterestRateOptionKind::Floor;
use stochastic_rs::quant::instruments::SwaptionDirection::Payer;
use stochastic_rs::quant::instruments::SwaptionDirection::Receiver;
use stochastic_rs::quant::pricing::G2ppParams;
use stochastic_rs::quant::pricing::G2ppPricer;

#[test]
fn both_pairs_reproduce_the_same_forward_swap() {
  let model = G2ppPricer::new(G2ppParams::new(0.1, 0.3, 0.01, 0.015, -0.65, 0.025));
  let times = [1.5, 2.0, 2.9, 3.8, 5.0];
  let accruals = [0.25, 0.5, 0.875, 0.91, 1.15];
  let cap = model.price_cap_floor(Cap, 0.027, 1.25, &times, &accruals);
  let floor = model.price_cap_floor(Floor, 0.027, 1.25, &times, &accruals);
  let payer = model.price_swaption(Payer, 0.027, 1.25, &times, &accruals);
  let receiver = model.price_swaption(Receiver, 0.027, 1.25, &times, &accruals);
  assert!(((cap - floor) - (payer - receiver)).abs() < 1e-12);
}
