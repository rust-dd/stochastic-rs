// docs: index#simulation-pricing-and-estimation
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;
use stochastic_rs::traits::ProcessExt;

#[test]
fn terminal_prices() {
  let model = Gbm::<f32, _>::new(0.05, 0.2, 1024, 100.0, Some(1.0), Deterministic::new(7));
  #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
  let model = model.on::<stochastic_rs::stochastic::device::Metal>();
  if model.probe().is_ok() {
    let terminal = model.sample_map_view(1000, |row| row[row.len() - 1]);
    assert_eq!(terminal.len(), 1000);
  }
}
