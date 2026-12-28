use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::device::Cpu;
use stochastic_rs_stochastic::euler::EulerBackend;
use stochastic_rs_stochastic::interest::adg::Adg;
use stochastic_rs_stochastic::interest::wu_zhang::WuZhang;
use stochastic_rs_stochastic::traits::ProcessExt;

const N: usize = 17;

fn adg() -> Adg<f32, Deterministic> {
  let curve = (|t| 0.02 + 0.5 * t) as fn(f32) -> f32;
  Adg::new(
    curve,
    curve,
    array![0.12, 0.2, 0.35],
    curve,
    curve,
    curve,
    N,
    3,
    array![0.02, 0.03, 0.05],
    None,
    Deterministic::new(72),
  )
}

fn wu_zhang() -> WuZhang<f32, Deterministic> {
  WuZhang::new(
    array![0.02, 0.04, 0.06],
    array![2.0, 1.5, 1.0],
    array![0.2, 0.3, 0.4],
    array![0.6, 0.8, 1.0],
    array![0.03, 0.04, 0.05],
    array![0.03, 0.035, 0.04],
    3,
    None,
    N,
    Deterministic::new(47),
  )
}

pub(super) fn check_streams<B: EulerBackend<f32>>(full: B, small: B) {
  fn check<P: ProcessExt<f32, Output = ndarray::Array2<f32>>>(all: P, mapped: P) {
    for m in [0, 1, 7, 65, 137] {
      let expected = all.try_sample_par(m).unwrap();
      assert_eq!(mapped.try_sample_map(m, Clone::clone).unwrap(), expected);
      assert_eq!(mapped.try_sample().unwrap(), all.try_sample().unwrap());
    }
  }
  check(
    adg().with_backend(full.clone()),
    adg().with_backend(small.clone()),
  );
  check(
    wu_zhang().with_backend(full),
    wu_zhang().with_backend(small),
  );
}

#[test]
fn host_factor_order_and_next_draw_match_the_full_batch() {
  check_streams(Cpu, Cpu);
}

#[test]
fn host_maps_before_materializing_all_paths() {
  static STEPS: AtomicUsize = AtomicUsize::new(0);
  fn counted(_: f32) -> f32 {
    STEPS.fetch_add(1, Ordering::Relaxed);
    0.01
  }
  let mut model = adg();
  model.k = (counted as fn(f32) -> f32).into();
  let calls = rayon::ThreadPoolBuilder::new()
    .num_threads(1)
    .build()
    .unwrap()
    .install(|| model.sample_map(137, |_| STEPS.load(Ordering::Relaxed)));
  assert_eq!(calls.iter().min(), Some(&(3 * (N - 1))));
  assert_eq!(STEPS.load(Ordering::Relaxed), 137 * 3 * (N - 1));
}

#[cfg(device_backend)]
pub(super) fn check_nested<B: EulerBackend<f32>>(device: B) {
  let process = wu_zhang().with_backend(device.clone());
  let nested = adg().with_backend(device);
  let rows = process
    .try_sample_map(7, |_| nested.try_sample().unwrap().dim())
    .unwrap();
  assert_eq!(rows, vec![(3, N); 7]);
}
