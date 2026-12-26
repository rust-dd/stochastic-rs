// docs: ai#training-on-the-gpu
#![cfg(feature = "ai")]

use stochastic_rs::ai::device::best_available;
use stochastic_rs::ai::volatility::heston::HestonNn;
use stochastic_rs::simd_rng::Deterministic;

#[test]
fn build_on_the_best_available_device() {
  let device = best_available().unwrap();
  let _model = HestonNn::new(&device, &Deterministic::new(42)).unwrap();
}
