// docs: concepts/backends#choosing-the-device
#![cfg(feature = "cuda")]

use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::device::Cuda;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;

#[test]
fn second_gpu_with_a_256_mib_budget() {
  let gbm = Gbm::<f32>::new(0.05, 0.2, 253, 100.0, Some(1.0), Unseeded);
  let model = gbm.with_backend(Cuda::new(1).with_batch_budget(256 << 20));
  assert_eq!(model.backend().ordinal, 1);
  assert_eq!(model.backend().batch_budget, 256 << 20);
  if std::env::var("SRS_EXAMPLE_DEVICE").as_deref() == Ok("cuda:1") {
    let device = model.probe().expect("open the second CUDA device");
    assert_eq!(device.ordinal, Some(1));
  }
}
