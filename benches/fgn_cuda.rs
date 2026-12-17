#[path = "common/fgn.rs"]
mod fgn;

use std::cell::OnceCell;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use stochastic_rs::stochastic::device::Cpu;
use stochastic_rs::stochastic::device::Cuda;
use stochastic_rs::traits::ProcessExt;

struct StderrLogger;

impl log::Log for StderrLogger {
  fn enabled(&self, _: &log::Metadata) -> bool {
    true
  }

  fn log(&self, record: &log::Record) {
    eprintln!("{}", record.args());
  }

  fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

fn profiled_criterion() -> Criterion {
  if std::env::var_os("STOCHASTIC_RS_CUDA_PROFILE").is_some() {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Trace);
  }
  Criterion::default()
}

fn compare(c: &mut Criterion) {
  let mut group = fgn::group(c, "FGN_single_path_cpu_vs_cuda", 40);
  fgn::single::<Cpu>(&mut group, "cpu/sample");
  fgn::single::<Cuda>(&mut group, "cuda/sample_m1");
  group.finish();

  let mut group = fgn::group(c, "FGN_batch_cpu_vs_cuda", 30);
  let large = &[(65536, 128), (65536, 512), (65536, 1024)];
  for cases in [fgn::BATCH, large] {
    fgn::batch::<Cpu>(&mut group, "cpu/sample_par", cases);
    fgn::batch::<Cuda>(&mut group, "cuda/sample", cases);
  }
  group.finish();
}

// Set STOCHASTIC_RS_DEVICE to a second ordinal to measure alternating devices as well.
fn cache(c: &mut Criterion) {
  let mut group = fgn::group(c, "FGN_cuda_cache", 20);
  let second = Cuda::from_env().expect("CUDA device").ordinal;
  for other in std::iter::once(0).chain((second != 0).then_some(second)) {
    let pair = OnceCell::new();
    group.throughput(Throughput::Elements(2 * 4096 * 32));
    group.bench_function(BenchmarkId::new("pair", format!("0-{other}")), |b| {
      let processes =
        pair.get_or_init(|| [0, other].map(|d| fgn::model_on::<f32, _>(4096, Cuda::new(d))));
      b.iter(|| {
        processes
          .each_ref()
          .map(|p| p.try_sample_par(32).expect("CUDA batch"))
      })
    });
  }
  group.finish();
}

criterion_group! {
  name = benches;
  config = profiled_criterion();
  targets = compare, cache
}
criterion_main!(benches);
