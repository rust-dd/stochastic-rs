use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdFloatExt;
use stochastic_rs::distributions::SimdKernel;
use stochastic_rs::distributions::binomial::SimdBinomial;
use stochastic_rs::distributions::gamma::SimdGamma;
use stochastic_rs::distributions::generalized_inverse_gauss::SimdGig;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::distributions::poisson::SimdPoisson;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SimdRng;

fn bench_stream<T: Copy + Default>(
  c: &mut Criterion,
  precision: &str,
  next: impl Fn(&mut SimdRng) -> T,
  fill: impl Fn(&mut SimdRng, &mut [T]),
) {
  let mut group = c.benchmark_group(format!("uniform_streams/{precision}"));
  group
    .sample_size(20)
    .warm_up_time(Duration::from_millis(250))
    .measurement_time(Duration::from_secs(1));
  for n in [7, 8, 9, 15, 16, 17, 63, 64, 65] {
    let mut buffer = vec![T::default(); n + 1];
    let out = &mut buffer[1..];
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function(BenchmarkId::new("scalar", n), |b| {
      let mut rng = SimdRng::from_seed(7);
      b.iter(|| {
        out.fill_with(|| next(&mut rng));
        black_box(&out);
      });
    });
    group.bench_function(BenchmarkId::new("bulk", n), |b| {
      let mut rng = SimdRng::from_seed(7);
      b.iter(|| {
        fill(&mut rng, out);
        black_box(&out);
      });
    });
    group.bench_function(BenchmarkId::new("mixed", n), |b| {
      let mut rng = SimdRng::from_seed(7);
      b.iter(|| {
        out[0] = next(&mut rng);
        fill(&mut rng, &mut out[1..]);
        black_box(&out);
      });
    });
  }
  group.finish();
}

pub(super) fn bench_uniform_streams(c: &mut Criterion) {
  bench_stream(c, "f32", SimdRng::next_f32, SimdRng::fill_uniform_f32);
  bench_stream(c, "f64", SimdRng::next_f64, SimdRng::fill_uniform_f64);
}

fn fills<D: SimdKernel>(
  group: &mut BenchmarkGroup<'_, WallTime>,
  name: &str,
  law: D,
  sizes: &[usize],
) {
  for &n in sizes {
    let mut stream = law.clone().seeded(&Deterministic::new(73));
    let mut out = Array1::zeros(n);
    let values = out.as_slice_mut().expect("contiguous output");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function(BenchmarkId::new(name, n), |b| {
      b.iter(|| {
        stream.fill_slice(values);
        black_box(&values);
      });
    });
  }
}

fn continuous<T: SimdFloatExt>(group: &mut BenchmarkGroup<'_, WallTime>, precision: &str) {
  let f = T::from_f64_fast;
  fills(
    group,
    &format!("normal/{precision}"),
    SimdNormal::new(f(0.25), f(1.7)),
    &[1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 4096],
  );
  for shape in [0.05, 0.5, 0.999, 1.0, 1.01, 2.0, 100.0] {
    fills(
      group,
      &format!("gamma/{precision}/{shape}"),
      SimdGamma::new(f(shape), f(1.2)),
      &[1, 16, 1024],
    );
  }
  for (lambda, b) in [(0.0, 0.1), (0.2, 0.1), (-0.5, 1.0), (3.0, 4.0)] {
    fills(
      group,
      &format!("gig/{precision}/{lambda}"),
      SimdGig::new(f(lambda), f(b), f(b)),
      &[1024],
    );
  }
}

pub(super) fn bench_sampler_regimes(c: &mut Criterion) {
  let mut group = c.benchmark_group("sampler_regimes");
  group
    .sample_size(15)
    .warm_up_time(Duration::from_millis(250))
    .measurement_time(Duration::from_secs(1));
  continuous::<f32>(&mut group, "f32");
  continuous::<f64>(&mut group, "f64");
  for lambda in [0.01, 0.011, 4.0, 64.0, 999.99, 1000.0, 1000.01] {
    fills(
      &mut group,
      &format!("poisson/{lambda}"),
      SimdPoisson::<u32>::new(lambda),
      &[16, 4096],
    );
  }
  for p in [0.1249, 0.125, 0.1251, 0.8749, 0.875, 0.8751] {
    fills(
      &mut group,
      &format!("binomial/{p}"),
      SimdBinomial::<u32>::new(80, p),
      &[1024],
    );
  }
  group.finish();
}
