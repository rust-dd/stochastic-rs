//! Two trainings with one seed on the CPU agree bit for bit; the init is the crate's, not candle's
//! unseedable RNG.

use ndarray::Array2;
use stochastic_rs_ai::Device;
use stochastic_rs_ai::volatility::common::TrainConfig;
use stochastic_rs_ai::volatility::heston;
use stochastic_rs_ai::volatility::heston::HestonNn;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

fn data(rows: usize) -> (Array2<f32>, Array2<f32>) {
  let params = Array2::<f32>::from_shape_fn((rows, heston::INPUT_DIM), |(i, j)| {
    let u = ((i * 7 + j * 13) % 97) as f32 / 96.0;
    heston::PARAM_LB[j] + u * (heston::PARAM_UB[j] - heston::PARAM_LB[j])
  });
  let surfaces = Array2::<f32>::from_shape_fn((rows, heston::OUTPUT_DIM), |(i, k)| {
    0.2 + 0.1 * params[[i, 0]] + 0.02 * (k as f32 / heston::OUTPUT_DIM as f32)
  });
  (params, surfaces)
}

fn train(init_seed: &impl SeedExt, cfg: &TrainConfig<impl SeedExt>) -> Vec<f32> {
  let (params, surfaces) = data(64);
  let mut model = HestonNn::new(&Device::Cpu, init_seed).unwrap();
  model.train(&params, &surfaces, cfg).unwrap();
  model
    .predict_surface(&[0.02, -0.5, 0.4, 0.05, 3.0])
    .unwrap()
}

#[test]
fn the_same_seed_gives_the_same_network_on_the_cpu() {
  let cfg = TrainConfig::default()
    .with_epochs(3)
    .with_random_seed(Deterministic::new(11));
  let a = train(&Deterministic::new(5), &cfg);
  let b = train(&Deterministic::new(5), &cfg);
  assert_eq!(cfg.random_seed.current(), 11);
  let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
  assert_eq!(bits(&a), bits(&b));
}

#[test]
fn a_different_seed_gives_a_different_network() {
  let cfg = TrainConfig::default().with_epochs(3);
  let a = train(&Deterministic::new(5), &cfg);
  let b = train(&Deterministic::new(6), &cfg);
  assert!(a.iter().chain(&b).all(|v| v.is_finite()));
  assert_ne!(a, b);
}

#[test]
fn the_init_and_training_split_also_take_fresh_sources() {
  let cfg = TrainConfig::default()
    .with_epochs(1)
    .with_random_seed(Unseeded);
  let prediction = train(&Unseeded, &cfg);
  assert!(prediction.iter().all(|v| v.is_finite()));
}
