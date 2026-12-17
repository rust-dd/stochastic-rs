//! End-to-end fGn sampling, including device readback and owned output rows.

use std::cell::OnceCell;
use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::device::FgnBackend;
use stochastic_rs::stochastic::noise::fgn::Fgn;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

mod backend;

pub const BATCH: &[(usize, usize)] = &[
  (4096, 32),
  (4096, 128),
  (4096, 512),
  (16384, 128),
  (16384, 512),
];

pub fn group<'a>(c: &'a mut Criterion, name: &str, samples: usize) -> BenchmarkGroup<'a, WallTime> {
  let mut group = c.benchmark_group(name);
  group.measurement_time(Duration::from_secs(3));
  group.warm_up_time(Duration::from_millis(500));
  group.sample_size(samples);
  group
}

pub fn model<T: FloatExt, B: FgnBackend<T> + Default>(n: usize) -> Fgn<T, Deterministic, B> {
  model_on(n, B::default())
}

pub fn model_on<T: FloatExt, B: FgnBackend<T>>(n: usize, device: B) -> Fgn<T, Deterministic, B> {
  let fgn = Fgn::new(T::from_f64_fast(0.7), n, None, Deterministic::new(73)).with_backend(device);
  backend::verify(&fgn, fgn.backend());
  fgn
}

pub fn single<B: FgnBackend<f32> + Default>(group: &mut BenchmarkGroup<'_, WallTime>, name: &str) {
  for n in [1024, 4096, 16384, 65536] {
    let process = OnceCell::new();
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function(BenchmarkId::new(name, n), |b| {
      let fgn = process.get_or_init(|| model::<f32, B>(n));
      b.iter(|| black_box(fgn.try_sample().expect("fGn sampling failed")));
    });
  }
}

pub fn batch<B: FgnBackend<f32> + Default>(
  group: &mut BenchmarkGroup<'_, WallTime>,
  name: &str,
  cases: &[(usize, usize)],
) {
  for &(n, m) in cases {
    // Defer setup until Criterion selects this case, especially for multi-GiB grids.
    let process = OnceCell::new();
    group.throughput(Throughput::Elements((m * n) as u64));
    group.bench_function(BenchmarkId::new(name, format!("n={n},m={m}")), |b| {
      let fgn = process.get_or_init(|| model::<f32, B>(n));
      b.iter(|| black_box(fgn.try_sample_par(m).expect("fGn batch failed")));
    });
  }
}
