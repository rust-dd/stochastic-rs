// docs: concepts/backends#one-fallback-rule
use stochastic_rs::ndarray::Array2;
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::noise::mcgns::Mcgns;
use stochastic_rs::traits::ProcessExt;

#[test]
fn inspect_a_host_fallback() {
  let model = Mcgns::<f64>::new(Array2::eye(5), 64, None, Unseeded);
  if let Some(reason) = model.device_fallback() {
    println!("sampling on the host: {reason}");
  }
  assert!(!model.device_ready());
}
