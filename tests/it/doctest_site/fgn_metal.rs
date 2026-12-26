// docs: getting-started/installation-rust
#![cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]

use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::device::Metal;
use stochastic_rs::stochastic::noise::fgn::Fgn;
use stochastic_rs::traits::ProcessExt;

#[test]
fn fgn_on_metal() {
  let model = Fgn::<f32, _>::new(0.7, 65_536, None, Unseeded).on::<Metal>();
  if model.probe().is_ok() {
    let paths = model.sample_par(4);
    assert_eq!(paths[0].len(), 65_536);
  }
}
