use std::hint::black_box;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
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
