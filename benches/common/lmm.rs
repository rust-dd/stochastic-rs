use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::interest::lmm::Lmm;
use stochastic_rs::stochastic::traits::PathSampler;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

fn lmm_paths<T: FloatExt>(c: &mut Criterion, precision: &str) {
  let mut group = c.benchmark_group(format!("Lmm/{precision}"));
  group.warm_up_time(Duration::from_millis(500));
  group.measurement_time(Duration::from_secs(3));
  group.sample_size(20);
  for (m, steps) in [
    (8, 64),
    (32, 64),
    (64, 256),
    (128, 64),
    (128, 65),
    (256, 64),
    (272, 64),
  ] {
    let size = if steps == 64 {
      m.to_string()
    } else {
      format!("{m}x{steps}")
    };
    let f = T::from_f64_fast;
    let model = Lmm::new(
      Array1::from_shape_fn(m + 1, |i| f(i as f64 * 0.25)),
      Array1::from_elem(m, f(0.03)),
      Array1::from_elem(m, f(0.2)),
      steps + 1,
      None,
      Deterministic::new(11),
    );
    group.throughput(Throughput::Elements((m * steps) as u64));
    let mut path = Array2::zeros((m, steps + 1));
    let mut independent = model.sampler();
    group.bench_function(BenchmarkId::new("independent", &size), |b| {
      b.iter(|| independent.sample_into(black_box(&mut path)))
    });
    let mut rho = Array2::from_elem((m, m), f(0.35));
    rho.diag_mut().fill(T::one());
    let correlated = model.with_correlation(rho);
    let mut sampler = correlated.sampler();
    group.bench_function(BenchmarkId::new("correlated", &size), |b| {
      b.iter(|| sampler.sample_into(black_box(&mut path)))
    });
    group.bench_function(BenchmarkId::new("one_shot", &size), |b| {
      b.iter(|| correlated.sample())
    });
    if m == 128 && steps == 64 {
      let sparse = correlated.clone().with_sigma(Array1::from_shape_fn(m, |i| {
        if i % 8 == 0 { f(0.2) } else { T::zero() }
      }));
      let mut sparse_sampler = sparse.sampler();
      group.bench_function(BenchmarkId::new("sparse", &size), |b| {
        b.iter(|| sparse_sampler.sample_into(black_box(&mut path)))
      });
      group.throughput(Throughput::Elements((16 * m * steps) as u64));
      group.bench_function(BenchmarkId::new("batch16", &size), |b| {
        b.iter(|| correlated.sample_par(16))
      });
    }
  }
  group.finish();
}

pub(super) fn bench_lmm(c: &mut Criterion) {
  lmm_paths::<f32>(c, "f32");
  lmm_paths::<f64>(c, "f64");
}
