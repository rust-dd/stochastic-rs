#[cfg(all(feature = "accelerate", target_os = "macos"))]
#[path = "common/fgn.rs"]
mod fgn;

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod gated {
  use criterion::BenchmarkId;
  use criterion::Criterion;
  use criterion::Throughput;
  use criterion::criterion_group;
  use stochastic_rs::simd_rng::Deterministic;
  use stochastic_rs::stochastic::device::Accelerate;
  use stochastic_rs::stochastic::device::Cpu;
  use stochastic_rs::stochastic::noise::fgn::Fgn;
  use stochastic_rs::traits::FloatExt;
  use stochastic_rs::traits::ProcessExt;

  use super::fgn;

  fn compare(c: &mut Criterion) {
    let mut group = fgn::group(c, "FGN_single_cpu_vs_accelerate", 40);
    fgn::single::<Cpu>(&mut group, "cpu");
    fgn::single::<Accelerate>(&mut group, "accelerate");
    group.finish();

    let mut group = fgn::group(c, "FGN_batch_cpu_vs_accelerate", 30);
    fgn::batch::<Cpu>(&mut group, "cpu", fgn::BATCH);
    fgn::batch::<Accelerate>(&mut group, "accelerate", fgn::BATCH);
    group.finish();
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

  criterion_group!(benches, bench_rows::<f32>, bench_rows::<f64>, compare);
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
criterion::criterion_main!(gated::benches);

#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
fn main() {}
