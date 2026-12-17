#[path = "common/fgn.rs"]
mod fgn;

use criterion::Criterion;
use criterion::criterion_group;
use criterion::criterion_main;
use stochastic_rs::stochastic::device::Cpu;
use stochastic_rs::stochastic::device::Cuda;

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

criterion_group! {
  name = benches;
  config = profiled_criterion();
  targets = compare
}
criterion_main!(benches);
