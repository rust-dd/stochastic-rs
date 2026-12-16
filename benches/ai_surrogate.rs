use std::hint::black_box;

use criterion::BatchSize;
use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use ndarray::Array2;
use stochastic_rs::ai::Device;
use stochastic_rs::ai::calibration::SurrogateCalibrator;
use stochastic_rs::ai::volatility::common::StochVolModelSpec;
use stochastic_rs::ai::volatility::common::StochVolNn;
use stochastic_rs::ai::volatility::common::TrainConfig;
use stochastic_rs::ai::volatility::grid;
use stochastic_rs::ai::volatility::heston;
use stochastic_rs::simd_rng::Deterministic;

fn spec() -> StochVolModelSpec {
  StochVolModelSpec::new(
    heston::MODEL_ID,
    heston::DEFAULT_HIDDEN_DIM,
    heston::PARAM_LB.to_vec(),
    heston::PARAM_UB.to_vec(),
    heston::STRIKES.to_vec(),
    grid::MATURITIES.to_vec(),
  )
  .unwrap()
}

fn dataset(rows: usize) -> (Array2<f32>, Array2<f32>) {
  let params = Array2::<f32>::from_shape_fn((rows, heston::INPUT_DIM), |(i, j)| {
    let u = ((i * 7 + j * 13) % 97) as f32 / 96.0;
    heston::PARAM_LB[j] + u * (heston::PARAM_UB[j] - heston::PARAM_LB[j])
  });
  let surfaces = Array2::<f32>::from_shape_fn((rows, heston::OUTPUT_DIM), |(i, k)| {
    0.2 + 0.1 * params[[i, 0]] + 0.05 * params[[i, 2]] * (k as f32 * 0.11).sin()
  });
  (params, surfaces)
}

fn bench_ai_surrogate(c: &mut Criterion) {
  let device = Device::Cpu;
  let (params, surfaces) = dataset(2_048);
  let cfg = TrainConfig::default().with_epochs(1).with_batch_size(64);
  let mut trained = StochVolNn::new(spec(), &device, &Deterministic::new(1)).unwrap();
  trained.train(&params, &surfaces, &cfg).unwrap();
  let theta = (0..heston::INPUT_DIM)
    .map(|j| 0.5 * (heston::PARAM_LB[j] + heston::PARAM_UB[j]))
    .collect::<Vec<f32>>();
  let batch = dataset(1_024).0;

  let mut group = c.benchmark_group("ai_surrogate");
  group.bench_function("train_epoch/rows_2048", |b| {
    b.iter_batched_ref(
      || StochVolNn::new(spec(), &device, &Deterministic::new(1)).unwrap(),
      |nn| black_box(nn.train(&params, &surfaces, &cfg).unwrap()),
      BatchSize::PerIteration,
    )
  });
  let sequential = TrainConfig {
    shuffle: false,
    ..cfg.clone()
  };
  group.bench_function("train_epoch/rows_2048_no_shuffle", |b| {
    b.iter_batched_ref(
      || StochVolNn::new(spec(), &device, 1).unwrap(),
      |nn| black_box(nn.train(&params, &surfaces, &sequential).unwrap()),
      BatchSize::PerIteration,
    )
  });
  let target = [0.35, 0.55, 0.6, 0.4, 0.65]
    .into_iter()
    .enumerate()
    .map(|(j, q)| heston::PARAM_LB[j] + q * (heston::PARAM_UB[j] - heston::PARAM_LB[j]))
    .collect::<Vec<_>>();
  let market = trained
    .predict_surface(&target)
    .unwrap()
    .into_iter()
    .map(f64::from)
    .collect();
  let calibration = SurrogateCalibrator::new(&trained, market).unwrap();
  group.bench_function("calibration", |b| {
    b.iter(|| black_box(calibration.run(None).unwrap()))
  });
  group.bench_function("jacobian", |b| {
    b.iter(|| black_box(trained.predict_surface_with_jacobian(&theta).unwrap()))
  });
  group.bench_function("predict_surfaces/rows_1024", |b| {
    b.iter(|| black_box(trained.predict_surfaces(&batch).unwrap()))
  });
  group.finish();
}

criterion_group!(benches, bench_ai_surrogate);
criterion_main!(benches);
