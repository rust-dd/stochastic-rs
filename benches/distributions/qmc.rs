use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use ndarray::Array2;
use stochastic_rs::distributions::qmc::HaltonSeq;
use stochastic_rs::distributions::qmc::SobolSeq;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::mc::brownian_bridge_qmc::BrownianBridgeQmc;

fn compare(
  group: &mut BenchmarkGroup<'_, WallTime>,
  name: &str,
  n: usize,
  d: usize,
  sample: impl Fn(usize) -> Array2<f64>,
  fill: impl Fn(usize, &mut [f64]),
) {
  let size = format!("{n}x{d}");
  group.throughput(Throughput::Elements((n * d) as u64));
  group.bench_function(BenchmarkId::new(format!("{name}/matrix"), &size), |b| {
    b.iter(|| black_box(sample(black_box(n))));
  });
  group.bench_function(BenchmarkId::new(format!("{name}/chunks"), &size), |b| {
    let mut tile = vec![0.0; n.min(127) * d];
    b.iter(|| {
      for offset in (0..n).step_by(127) {
        let buf = &mut tile[..(n - offset).min(127) * d];
        fill(offset, buf);
        black_box(buf);
      }
    });
  });
}

pub(super) fn bench_points(c: &mut Criterion) {
  let mut group = c.benchmark_group("qmc_f64");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(250))
    .measurement_time(Duration::from_secs(1));
  for (n, d) in [
    (7, 1),
    (129, 8),
    (4097, 8),
    (1025, 40),
    (4097, 64),
    (257, 129),
  ] {
    let seq = SobolSeq::new(d);
    let scrambled = SobolSeq::scrambled(d, &Deterministic::new(73));
    for (name, generator) in [("sobol", &seq), ("scrambled", &scrambled)] {
      compare(
        &mut group,
        name,
        n,
        d,
        |rows| generator.sample(rows),
        |offset, buf| generator.fill_from(offset, buf),
      );
    }
    if d <= 40 {
      let halton = HaltonSeq::new(d);
      compare(
        &mut group,
        "halton",
        n,
        d,
        |rows| halton.sample(rows),
        |offset, buf| halton.fill_from(offset, buf),
      );
    }
    let bridge = BrownianBridgeQmc::scrambled(d, 1.25, &Deterministic::new(73));
    group.bench_function(BenchmarkId::new("bridge", format!("{n}x{d}")), |b| {
      b.iter(|| black_box(bridge.paths::<f64>(black_box(n))));
    });
  }
  group.finish();

  let mut setup = c.benchmark_group("sobol_setup");
  for d in [1, 8, 64, 257, 5000] {
    setup.bench_function(BenchmarkId::from_parameter(d), |b| {
      b.iter(|| black_box(SobolSeq::new(black_box(d))));
    });
  }
  setup.finish();
}
