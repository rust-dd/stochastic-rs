// docs: getting-started/installation-rust
#![cfg(feature = "cuda")]

use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::device::Cuda;
use stochastic_rs::stochastic::noise::fgn::Fgn;
use stochastic_rs::traits::ProcessExt;

#[test]
fn sample_fgn_on_the_requested_device() {
  let model = Fgn::<f32, _>::new(0.7, 65_536, None, Unseeded);
  let paths = if std::env::var("SRS_EXAMPLE_DEVICE").as_deref() == Ok("cuda") {
    model
      .on::<Cuda>()
      .try_sample_par(4)
      .expect("sample on CUDA")
  } else {
    model.sample_par(4)
  };
  assert_eq!(paths.len(), 4);
  assert!(paths.iter().all(|path| path.len() == 65_536));
}
