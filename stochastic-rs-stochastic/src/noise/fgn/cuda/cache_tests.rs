use std::time::Instant;

use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;

use super::super::Fgn;
use super::state;
use crate::device::Backend;
use crate::device::CACHE_HITS;
use crate::device::Cuda;
use crate::sheet::fbs::Fbs;

fn alternating<T: PartialEq>(name: &str, sample: impl Fn(usize) -> T) {
  CACHE_HITS.set(0);
  let t = Instant::now();
  let reference = [0, 1, 2, 3].map(&sample);
  let cold = t.elapsed();
  assert_eq!(
    CACHE_HITS.get(),
    0,
    "{name} reused a different grid or spectrum"
  );
  let t = Instant::now();
  for i in (0..4).cycle().take(32) {
    assert!(
      reference[i] == sample(i),
      "{name} changed after a grid switch"
    );
  }
  let elapsed = t.elapsed();
  assert_eq!(CACHE_HITS.get(), 32);
  println!("cuFFT {name} cold={cold:?}/4 hits=32/32 warm={elapsed:?}/32");
  drop(sample(4));
  assert_eq!(CACHE_HITS.get(), 32);
  assert!(
    reference[0] == sample(0),
    "rebuilding the evicted key changed {name}"
  );
  assert_eq!(CACHE_HITS.get(), 32);
}

#[test]
fn alternating_grids_reuse_only_matching_plans_and_spectra() {
  let device = Cuda::default();
  let info = device.probe().expect("a real CUDA device");
  assert_eq!(info.backend, "Cuda");
  assert_eq!(info.precisions, &["f32", "f64"]);
  println!("CUDA device={} fallback=false", info.name);
  device.release();
  let gpu = state::get_or_init_gpu(device.ordinal).unwrap();
  macro_rules! check {
    ($t:ty, $cache:ident) => {{
      let paths = [
        (512, 0.7, 1.),
        (1024, 0.7, 1.),
        (512, 0.6, 1.),
        (512, 0.7, 2.),
        (511, 0.7, 1.),
      ]
      .map(|(n, h, t)| Fgn::<$t>::new(h, n, Some(t), Unseeded));
      alternating(concat!("fGn ", stringify!($t)), |i| {
        paths[i]
          .sample_cuda_impl(32, &Deterministic::new(8), &device)
          .unwrap()
      });
      {
        let states = gpu.$cache.lock();
        let data = &states.last().unwrap().d_out;
        let mut host = gpu.stream.clone_dtoh(data).unwrap();
        gpu.stream.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..16 {
          gpu.stream.memcpy_dtoh(data, &mut host).unwrap();
          gpu.stream.synchronize().unwrap();
        }
        let transfer = t.elapsed() / 16;
        assert!(host.iter().all(|v| v.is_finite()));
        println!(
          "CUDA {} dtoh={} bytes sync={transfer:?}",
          stringify!($t),
          std::mem::size_of_val(host.as_slice())
        );
      }
      let grids = [
        (17, 9, 0.7, 1.),
        (9, 17, 0.7, 1.),
        (17, 9, 0.6, 1.),
        (17, 9, 0.7, 1.5),
        (33, 9, 0.7, 1.),
      ];
      alternating(concat!("sheet ", stringify!($t)), |i| {
        let (m, n, h, r) = grids[i];
        Fbs::<$t, _>::new(h, m, n, r, Deterministic::new(19))
          .sample_cuda_sheets(3, &device)
          .unwrap()
      });
      let sample = |d: &Cuda| {
        Fbs::<$t, _>::new(0.7, 17, 9, 1., Deterministic::new(19))
          .sample_cuda_sheets(5, d)
          .unwrap()
      };
      assert_eq!(
        sample(&device),
        sample(&Cuda::default().with_batch_budget(1))
      );
    }};
  }
  check!(f32, sized_f32);
  check!(f64, sized_f64);
}

#[test]
fn device_rows_match_the_same_two_stream_window_on_the_host() {
  use stochastic_rs_core::simd_rng::SeedExt;

  fn check<T: super::sampler::Precision>() {
    let device = Cuda::default();
    let fgn = Fgn::<T>::new(T::from_f64_fast(0.7), 511, Some(T::one()), Unseeded);
    let seed = || Deterministic::new(73);
    let host = fgn.sample_cuda_impl(20, &seed(), &device).unwrap();
    let output = super::sampler::sample_device::<T>(
      &fgn.fgn_spec(2),
      7,
      3,
      seed().next_seed(),
      device.ordinal,
    )
    .unwrap();
    let stream = output.stream();
    let rows = stream.clone_dtoh(&output).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(rows, &host.as_slice().unwrap()[6 * 511..]);
  }

  check::<f32>();
  check::<f64>();
}

#[test]
fn independent_devices_reuse_their_own_plans_and_kernels() {
  use cudarc::driver::CudaContext;

  use crate::diffusion::gbm::Gbm;
  use crate::traits::ProcessExt;

  if CudaContext::device_count().expect("CUDA devices") < 2 {
    eprintln!("Two GPUs are required to exercise cross-device launches");
    return;
  }
  let draw = |ordinal| {
    let device = Cuda::new(ordinal);
    let paths = |d| {
      Gbm::<f32, _>::new(0.05, 0.2, 64, 100.0, Some(1.0), Deterministic::new(9))
        .with_backend(d)
        .try_sample_par(8)
        .unwrap()
    };
    let noise = Fgn::<f64>::new(0.7, 256, Some(1.0), Unseeded)
      .sample_cuda_impl(8, &Deterministic::new(5), &device)
      .unwrap();
    let sheets = Fbs::<f32, _>::new(0.7, 17, 9, 1., Deterministic::new(19))
      .sample_cuda_sheets(3, &device)
      .unwrap();
    (
      paths(device.clone()),
      paths(device.with_batch_budget(64 * 4 * 3)),
      noise,
      sheets,
    )
  };
  let reference = [draw(0), draw(1)];
  let contexts = [0, 1].map(|d| {
    [
      crate::euler::cuda::cached_context(d).unwrap(),
      state::cached_context(d).unwrap(),
      crate::sheet::fbs::cuda::cached_context(d).unwrap(),
    ]
  });
  std::thread::scope(|scope| {
    for (d, expected) in reference.iter().enumerate() {
      scope.spawn(move || {
        for _ in 0..4 {
          assert_eq!(&draw(d), expected);
        }
      });
    }
  });
  assert!(contexts.iter().flatten().all(|c| c.upgrade().is_some()));
  Cuda::new(0).release();
  assert!(contexts[0].iter().all(|c| c.upgrade().is_none()));
  assert!(contexts[1].iter().all(|c| c.upgrade().is_some()));
  assert_eq!(draw(1), reference[1]);
  assert_eq!(draw(0), reference[0]);
}
