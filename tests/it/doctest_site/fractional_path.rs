// docs: tutorials/hurst-exponent
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::process::fbm::Fbm;
use stochastic_rs::traits::ProcessExt;

#[test]
fn fractional_path() {
  let path = Fbm::<f64, _>::new(0.7, 4096, Some(1.0), Deterministic::new(1)).sample();
  assert_eq!(path.len(), 4096);
}
