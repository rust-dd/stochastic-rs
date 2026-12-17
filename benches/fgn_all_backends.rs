#[cfg(all(
  feature = "metal",
  feature = "accelerate",
  target_os = "macos",
  target_arch = "aarch64"
))]
#[path = "common/fgn.rs"]
mod fgn;

#[cfg(all(
  feature = "metal",
  feature = "accelerate",
  target_os = "macos",
  target_arch = "aarch64"
))]
mod gated {
  use criterion::Criterion;
  use criterion::criterion_group;
  use stochastic_rs::stochastic::device::Accelerate;
  use stochastic_rs::stochastic::device::Cpu;
  use stochastic_rs::stochastic::device::Metal;

  use super::fgn;

  fn compare(c: &mut Criterion) {
    let mut group = fgn::group(c, "FGN_single_all_backends", 40);
    fgn::single::<Cpu>(&mut group, "cpu");
    fgn::single::<Metal>(&mut group, "metal");
    fgn::single::<Accelerate>(&mut group, "accelerate");
    group.finish();

    let mut group = fgn::group(c, "FGN_batch_all_backends", 30);
    fgn::batch::<Cpu>(&mut group, "cpu", fgn::BATCH);
    fgn::batch::<Metal>(&mut group, "metal", fgn::BATCH);
    fgn::batch::<Accelerate>(&mut group, "accelerate", fgn::BATCH);
    group.finish();

    let mut group = fgn::group(c, "FGN_batch_large", 10);
    group.measurement_time(std::time::Duration::from_secs(4));
    let large = &[(1024, 1024), (4096, 16384), (16384, 16384), (65536, 16384)];
    fgn::batch::<Cpu>(&mut group, "cpu", large);
    fgn::batch::<Accelerate>(&mut group, "accelerate", large);
    fgn::batch::<Metal>(&mut group, "metal", large);
    group.finish();
  }

  criterion_group!(benches, compare);
}

#[cfg(all(
  feature = "metal",
  feature = "accelerate",
  target_os = "macos",
  target_arch = "aarch64"
))]
criterion::criterion_main!(gated::benches);

#[cfg(not(all(
  feature = "metal",
  feature = "accelerate",
  target_os = "macos",
  target_arch = "aarch64"
)))]
fn main() {}
