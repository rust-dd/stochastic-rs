#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[path = "common/fgn.rs"]
mod fgn;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod gated {
  use criterion::Criterion;
  use criterion::criterion_group;
  use stochastic_rs::stochastic::device::Cpu;
  use stochastic_rs::stochastic::device::Metal;

  use super::fgn;

  fn compare(c: &mut Criterion) {
    let mut group = fgn::group(c, "FGN_single_cpu_vs_metal", 40);
    fgn::single::<Cpu>(&mut group, "cpu");
    fgn::single::<Metal>(&mut group, "metal");
    group.finish();

    let mut group = fgn::group(c, "FGN_batch_cpu_vs_metal", 30);
    fgn::batch::<Cpu>(&mut group, "cpu", fgn::BATCH);
    fgn::batch::<Metal>(&mut group, "metal", fgn::BATCH);
    group.finish();
  }

  criterion_group!(benches, compare);
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
criterion::criterion_main!(gated::benches);

#[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
fn main() {}
