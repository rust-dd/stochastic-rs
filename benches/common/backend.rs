//! Verify the requested backend once per selected case, outside the timed loop.

use stochastic_rs::stochastic::device::Backend;
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::ProcessExt;

pub fn verify<T: FloatExt>(process: &impl ProcessExt<T>, device: &impl Backend) {
  if let Some(reason) = process.device_fallback() {
    panic!("benchmark would sample on the host: {reason}");
  }
  let info = device.probe().expect("requested backend unavailable");
  eprintln!(
    "BENCH_BACKEND {} ordinal={:?} output={} device={}",
    info.backend,
    info.ordinal,
    std::any::type_name::<T>(),
    info.name
  );
}
