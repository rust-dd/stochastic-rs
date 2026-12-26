// docs: tutorials/rough-heston
//! Price one call with three characteristic functions and check put–call parity.

use stochastic_rs::quant::pricing::fourier::RoughHeston;
use stochastic_rs::quant::pricing::fourier::RoughHestonCf;
use stochastic_rs::quant::pricing::fourier::RoughHestonParams;
use stochastic_rs::traits::ModelPricer;

#[test]
fn rough_heston_price() {
  let params = RoughHestonParams::new(0.04, 1.0, 0.04, 0.3, -0.65, 0.1);
  let (s, k, r, q, tau) = (100.0, 100.0, 0.03, 0.01, 1.0);
  for cf in [
    RoughHestonCf::Pade { order: 4 },
    RoughHestonCf::Adams { steps: 128 },
    RoughHestonCf::LIFTED,
  ] {
    let model = RoughHeston::new(params, cf);
    let call = model.price_call(s, k, r, q, tau);
    let put = model.price_put(s, k, r, q, tau);
    assert!((call - put - (s * (-q * tau).exp() - k * (-r * tau).exp())).abs() < 1e-8);
    assert!((call - 8.366).abs() < 0.03);
    println!("{cf:?}: {call:.6}");
  }
}
