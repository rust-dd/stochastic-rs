#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod gated {
  use std::hint::black_box;
  use std::time::Duration;

  use criterion::BenchmarkId;
  use criterion::Criterion;
  use criterion::Throughput;
  use criterion::criterion_group;
  use stochastic_rs::simd_rng::Deterministic;
  use stochastic_rs::simd_rng::Unseeded;
  use stochastic_rs::stochastic::device::Accelerate;
  use stochastic_rs::stochastic::noise::fgn::Fgn;
  use stochastic_rs::traits::FloatExt;
  use stochastic_rs::traits::ProcessExt;

  fn bench_single(c: &mut Criterion) {
    let mut g = c.benchmark_group("FGN_single_cpu_vs_accelerate");
    g.measurement_time(Duration::from_secs(3));
    g.warm_up_time(Duration::from_millis(500));
    g.sample_size(40);

    for &n in &[1024usize, 4096, 16384, 65536] {
      let fgn = Fgn::new(0.7f32, n, None, Unseeded);
      let dev = Fgn::new(0.7f32, n, None, Unseeded).on::<Accelerate>();
      let _ = dev.sample();

      g.bench_with_input(BenchmarkId::new("cpu", n), &n, |b, _| {
        b.iter(|| black_box(fgn.sample()));
      });
      g.bench_with_input(BenchmarkId::new("accelerate", n), &n, |b, _| {
        b.iter(|| black_box(dev.sample()));
      });
    }
    g.finish();
  }

  fn bench_batch(c: &mut Criterion) {
    let mut g = c.benchmark_group("FGN_batch_cpu_vs_accelerate");
    g.measurement_time(Duration::from_secs(3));
    g.warm_up_time(Duration::from_millis(500));
    g.sample_size(30);

    let cases = [
      (4096, 32),
      (4096, 128),
      (4096, 512),
      (16384, 128),
      (16384, 512),
    ];
    for &(n, m) in &cases {
      let fgn = Fgn::new(0.7f32, n, None, Unseeded);
      let dev = Fgn::new(0.7f32, n, None, Unseeded).on::<Accelerate>();
      let _ = dev.sample_par(m);
      let label = format!("n={n},m={m}");

      g.bench_with_input(BenchmarkId::new("cpu", &label), &(n, m), |b, &(_, m)| {
        b.iter(|| black_box(fgn.sample_par(m)));
      });
      g.bench_with_input(
        BenchmarkId::new("accelerate", &label),
        &(n, m),
        |b, &(_, m)| {
          b.iter(|| black_box(dev.sample_par(m)));
        },
      );
    }
    g.finish();
  }

  fn bench_rows<T: FloatExt>(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("AccelerateRows/{}", std::any::type_name::<T>()));
    for (n, m) in [(1024, 65), (4096, 128)] {
      group.throughput(Throughput::Elements((m * n) as u64));
      let make =
        || Fgn::new(T::from_f64_fast(0.7), n, None, Deterministic::new(73)).on::<Accelerate>();
      let copied = make();
      let borrowed = make();
      group.bench_function(BenchmarkId::new("copied", n), |b| {
        b.iter(|| copied.sample_map(m, |row| row[n - 1]))
      });
      group.bench_function(BenchmarkId::new("borrowed", n), |b| {
        b.iter(|| borrowed.sample_map_view(m, |row| row[n - 1]))
      });
    }
    group.finish();
  }

  criterion_group!(
    benches,
    bench_rows::<f32>,
    bench_rows::<f64>,
    bench_single,
    bench_batch
  );
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
criterion::criterion_main!(gated::benches);

#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
fn main() {}
