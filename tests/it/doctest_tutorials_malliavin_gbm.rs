// docs: tutorials/malliavin-greeks
//! Compare the GBM delta and its Monte Carlo error with Black–Scholes.

use stochastic_rs::quant::OptionType::Call;
use stochastic_rs::quant::pricing::bsm::BsmCoc;
use stochastic_rs::quant::pricing::bsm::BsmPricer;
use stochastic_rs::quant::pricing::malliavin_greeks::GbmMalliavinGreeks;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::GreeksExt;

#[test]
fn gbm_delta() {
  let (s, k, r, q, tau) = (100.0, 100.0, 0.03, 0.01, 1.0);
  let model =
    GbmMalliavinGreeks::new(0.2, s, k, r, q, tau, 8192, 17).with_seed(Deterministic::new(41));
  let delta = GreeksExt::delta(&model).unwrap();
  let exact = BsmPricer::new(0.2, BsmCoc::Merton1973).delta(s, k, r, q, tau, Call);
  println!(
    "delta = {:.5}, SE = {:.5}, analytic = {exact:.5}",
    delta.mean, delta.std_err
  );
  assert_eq!(delta.n_samples, 8192);
  assert!((delta.mean - exact).abs() < 6.0 * delta.std_err);
}
