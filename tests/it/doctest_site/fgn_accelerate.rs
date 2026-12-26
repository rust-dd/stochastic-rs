// docs: getting-started/installation-rust
#![cfg(all(feature = "accelerate", target_os = "macos"))]

use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::device::Accelerate;
use stochastic_rs::stochastic::noise::fgn::Fgn;
use stochastic_rs::traits::ProcessExt;

#[test]
fn fgn_on_accelerate() {
  let model = Fgn::<f32, _>::new(0.7, 65_536, None, Unseeded).on::<Accelerate>();
  if model.probe().is_ok() {
    let paths = model.sample_par(4);
    assert_eq!(paths[0].len(), 65_536);
  }
}
