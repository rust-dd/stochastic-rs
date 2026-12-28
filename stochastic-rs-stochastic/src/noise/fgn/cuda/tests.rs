use stochastic_rs_core::simd_rng::Unseeded;

use super::super::Fgn;
use crate::device::Cuda;

fn lag_covariance(paths: &[Vec<f64>], mean: f64, lag: usize) -> f64 {
  let mut s = 0.0;
  let mut c = 0usize;
  for p in paths {
    for i in 0..(p.len() - lag) {
      s += (p[i] - mean) * (p[i + lag] - mean);
      c += 1;
    }
  }
  s / c as f64
}

#[test]
fn cuda_single_path_shape() {
  let fgn = Fgn::<f64>::new(0.7, 1024, Some(1.0), Unseeded);
  let result = fgn
    .sample_cuda_impl(1, &Unseeded, &Cuda::default())
    .expect("single path should succeed");
  assert_eq!(result.shape(), &[1, 1024]);
}

#[test]
fn cuda_batch_shape() {
  let fgn = Fgn::<f64>::new(0.7, 512, Some(1.0), Unseeded);
  let m = 64;
  let batch = fgn
    .sample_cuda_impl(m, &Unseeded, &Cuda::default())
    .expect("batch should succeed");
  assert_eq!(batch.shape(), &[m, 512]);
}

#[test]
fn cuda_f32_works() {
  let fgn = Fgn::<f32>::new(0.7, 1024, Some(1.0), Unseeded);
  let batch = fgn
    .sample_cuda_impl(4, &Unseeded, &Cuda::default())
    .expect("f32 should succeed");
  assert_eq!(batch.shape(), &[4, 1024]);
}

#[test]
fn cuda_non_power_of_two_n() {
  let fgn = Fgn::<f64>::new(0.7, 3000, Some(1.0), Unseeded);
  let batch = fgn
    .sample_cuda_impl(8, &Unseeded, &Cuda::default())
    .expect("non-pot n should work");
  assert_eq!(batch.shape(), &[8, 3000]);
}

#[test]
fn cuda_eigenvalues_structural() {
  let fgn = Fgn::<f64>::new(0.72, 2048, Some(1.0), Unseeded);
  let eigs = fgn.sqrt_eigenvalues();

  assert_eq!(eigs.len(), 2 * fgn.padded_n);
  assert!(eigs.iter().all(|&v| v >= 0.0));

  for i in 1..eigs.len() / 2 {
    let diff = (eigs[i] - eigs[eigs.len() - i]).abs();
    assert!(
      diff < 1e-10,
      "eigs[{i}]={} != eigs[{}]={}",
      eigs[i],
      eigs.len() - i,
      eigs[eigs.len() - i]
    );
  }

  let energy: f64 = eigs.iter().map(|&v| v * v).sum();
  assert!(
    (energy - 1.0).abs() < 1e-6,
    "eigenvalue energy sum should be 1.0, got {energy}"
  );
}

#[test]
fn cuda_scale_matches_cpu() {
  for &n in &[1024_usize, 3000, 4096] {
    let fgn = Fgn::<f64>::new(0.7, n, Some(2.0), Unseeded);
    let cpu_scale = fgn.scale;

    let out_size = fgn.padded_n - fgn.offset;
    let scale_steps = out_size.max(1);
    let cuda_scale = (scale_steps as f64).powf(-0.7) * 2.0_f64.powf(0.7);

    assert!(
      (cpu_scale - cuda_scale).abs() < 1e-14,
      "scale mismatch for n={n}: cpu={cpu_scale}, cuda={cuda_scale}"
    );
  }
}

#[test]
fn cuda_variance_matches_cpu() {
  let h = 0.72_f64;
  let n = 2048_usize;
  let t = 1.0_f64;
  let m = 1024_usize;
  let fgn = Fgn::<f64>::new(h, n, Some(t), Unseeded);

  let cpu_paths: Vec<Vec<f64>> = (0..m).map(|_| fgn.sample_cpu().to_vec()).collect();
  let cpu_vals: Vec<f64> = cpu_paths.iter().flatten().copied().collect();
  let cpu_mean = cpu_vals.iter().sum::<f64>() / cpu_vals.len() as f64;
  let cpu_var =
    cpu_vals.iter().map(|x| (x - cpu_mean).powi(2)).sum::<f64>() / cpu_vals.len() as f64;

  let cuda_batch = fgn
    .sample_cuda_impl(m, &Unseeded, &Cuda::default())
    .expect("cuda batch should succeed");
  let cuda_vals: Vec<f64> = cuda_batch.iter().copied().collect();
  let cuda_mean = cuda_vals.iter().sum::<f64>() / cuda_vals.len() as f64;
  let cuda_var = cuda_vals
    .iter()
    .map(|x| (x - cuda_mean).powi(2))
    .sum::<f64>()
    / cuda_vals.len() as f64;

  let ratio = cuda_var / cpu_var;
  assert!(
    (ratio - 1.0).abs() < 0.15,
    "CUDA vs CPU variance ratio = {ratio} (cuda={cuda_var}, cpu={cpu_var})"
  );
}

#[test]
fn cuda_covariance_structure_matches_cpu() {
  let h = 0.72_f64;
  let n = 2048_usize;
  let t = 1.0_f64;
  let m = 1024_usize;
  let fgn = Fgn::<f64>::new(h, n, Some(t), Unseeded);

  let cpu_paths: Vec<Vec<f64>> = (0..m).map(|_| fgn.sample_cpu().to_vec()).collect();
  let cpu_vals: Vec<f64> = cpu_paths.iter().flatten().copied().collect();
  let cpu_mean = cpu_vals.iter().sum::<f64>() / cpu_vals.len() as f64;
  let cpu_cov1 = lag_covariance(&cpu_paths, cpu_mean, 1);
  let cpu_cov4 = lag_covariance(&cpu_paths, cpu_mean, 4);

  let cuda_batch = fgn
    .sample_cuda_impl(m, &Unseeded, &Cuda::default())
    .expect("cuda batch should succeed");
  let cuda_paths: Vec<Vec<f64>> = cuda_batch.rows().into_iter().map(|r| r.to_vec()).collect();
  let cuda_vals: Vec<f64> = cuda_paths.iter().flatten().copied().collect();
  let cuda_mean = cuda_vals.iter().sum::<f64>() / cuda_vals.len() as f64;
  let cuda_cov1 = lag_covariance(&cuda_paths, cuda_mean, 1);
  let cuda_cov4 = lag_covariance(&cuda_paths, cuda_mean, 4);

  let ratio1 = cuda_cov1 / cpu_cov1;
  let ratio4 = cuda_cov4 / cpu_cov4;
  assert!(
    (ratio1 - 1.0).abs() < 0.15,
    "lag-1 cov ratio = {ratio1} (cuda={cuda_cov1}, cpu={cpu_cov1})"
  );
  assert!(
    (ratio4 - 1.0).abs() < 0.15,
    "lag-4 cov ratio = {ratio4} (cuda={cuda_cov4}, cpu={cpu_cov4})"
  );
}

/// Two `Fgn`s from the same `Deterministic` seed agree bit for bit even when an unrelated device
/// draw happens between them: Philox keys on the launch seed and counts the cell, not the history.
#[test]
fn cuda_same_seed_same_paths_regardless_of_history() {
  use stochastic_rs_core::simd_rng::Deterministic;
  let first = Fgn::<f64, _>::new(0.7, 256, Some(1.0), Deterministic::new(7))
    .sample_cuda_impl(4, &Deterministic::new(7), &Cuda::default())
    .expect("first batch");
  let _interleaved = Fgn::<f64>::new(0.3, 128, Some(1.0), Unseeded)
    .sample_cuda_impl(2, &Unseeded, &Cuda::default())
    .expect("interleaved batch");
  let second = Fgn::<f64, _>::new(0.7, 256, Some(1.0), Deterministic::new(7))
    .sample_cuda_impl(4, &Deterministic::new(7), &Cuda::default())
    .expect("second batch");
  assert_eq!(first, second, "same seed must give the same device paths");
  let other = Fgn::<f64, _>::new(0.7, 256, Some(1.0), Deterministic::new(8))
    .sample_cuda_impl(4, &Deterministic::new(8), &Cuda::default())
    .expect("other seed");
  assert_ne!(
    first, other,
    "a different seed must give different device paths"
  );
}

/// A batch produced in chunks equals one launch, path for path: one seed per
/// batch and an element offset per chunk, in both precisions.
#[test]
fn cuda_chunks_are_bit_identical_to_one_launch() {
  use stochastic_rs_core::simd_rng::Deterministic;
  let whole64 = Fgn::<f64, _>::new(0.7, 512, Some(1.0), Deterministic::new(5))
    .sample_cuda_impl(9, &Deterministic::new(5), &Cuda::default())
    .expect("whole f64");
  let whole32 = Fgn::<f32, _>::new(0.7, 512, Some(1.0), Deterministic::new(5))
    .sample_cuda_impl(9, &Deterministic::new(5), &Cuda::default())
    .expect("whole f32");
  // Two paths per chunk: five launches for nine paths.
  let chunked64 = Fgn::<f64, _>::new(0.7, 512, Some(1.0), Deterministic::new(5))
    .sample_cuda_impl(
      9,
      &Deterministic::new(5),
      &Cuda::default().with_batch_budget((4 * 512 + 512) * 8 * 2),
    )
    .expect("chunked f64");
  let chunked32 = Fgn::<f32, _>::new(0.7, 512, Some(1.0), Deterministic::new(5))
    .sample_cuda_impl(
      9,
      &Deterministic::new(5),
      &Cuda::default().with_batch_budget((4 * 512 + 512) * 4 * 2),
    )
    .expect("chunked f32");
  assert_eq!(whole64, chunked64);
  assert_eq!(whole32, chunked32);
  assert_ne!(whole64.row(0), whole64.row(1));
}

#[test]
fn cuda_map_retains_path_order_and_consumes_one_seed() {
  use crate::device::FgnBackend;
  use stochastic_rs_core::simd_rng::{Deterministic, SeedExt};
  let device = Cuda::default().with_batch_budget(5 * 512 * 8 * 2);
  let process =
    Fgn::<f64, _>::new(0.7, 509, Some(1.0), Deterministic::new(19)).with_backend(device.clone());
  let seed = Deterministic::new(71);
  let reference = seed.clone();
  let expected = process
    .sample_cuda_impl(9, &reference, &Cuda::default())
    .unwrap();
  let mapped = device
    .try_generate_map(&process, 9, &seed, |row| row.to_owned())
    .unwrap();
  for (i, row) in mapped.iter().enumerate() {
    assert_eq!(row.view(), expected.row(i));
  }
  assert_eq!(mapped.len(), 9);
  assert_eq!(seed.next_seed(), reference.next_seed());
}

/// A wrapper's own seed drives its device paths: two `Fbm`s with one `Deterministic` seed agree,
/// another seed differs, and the inner `Unseeded` fGN never enters.
#[test]
fn cuda_fbm_honours_its_own_seed() {
  use stochastic_rs_core::simd_rng::Deterministic;

  use crate::device::Cuda;
  use crate::process::fbm::Fbm;
  use crate::traits::ProcessExt;
  let fbm =
    |seed: u64| Fbm::<f64, _>::new(0.7, 256, Some(1.0), Deterministic::new(seed)).on::<Cuda>();
  assert_eq!(fbm(3).sample_par(3), fbm(3).sample_par(3));
  assert_ne!(fbm(3).sample_par(1), fbm(4).sample_par(1));
  assert_eq!(fbm(3).sample(), fbm(3).sample());
}

/// The `int` work-buffer cap at `4n` values a path stops a launch exactly there, charges a
/// two-stream row twice, keeps a fitting budget, and lets one oversized path reach the launch.
#[test]
fn cuda_index_rows_keep_the_work_buffer_inside_int() {
  use super::sampler::index_rows;

  let limit = i32::MAX as usize;
  assert_eq!(index_rows(usize::MAX, 1, 1024), limit / 4096);
  assert_eq!(index_rows(usize::MAX, 2, 1024), limit / 8192);
  assert_eq!(index_rows(5, 1, 1024), 5);
  assert_eq!(index_rows(5, 1, 1 << 30), 1);
}

/// A transfer under the staging threshold copies straight out, so it pins no host buffer.
#[test]
fn a_small_batch_pins_no_staging_buffer() {
  let fgn = Fgn::<f32>::new(0.7, 256, Some(1.0), Unseeded);
  fgn
    .sample_cuda_impl(3, &Unseeded, &Cuda::default())
    .expect("a small batch");
  let gpu = super::state::get_or_init_gpu(Cuda::default().ordinal).unwrap();
  let sized = gpu.sized_f32.lock();
  assert!(sized.iter().any(|s| s.m == 3));
  assert!(
    sized
      .iter()
      .filter(|s| s.m == 3)
      .all(|s| s.host_pinned.is_none())
  );
}

/// A batch of at least 32 MiB lands through the staging buffer it pins, and matches the same batch
/// copied straight out by launches under that size.
#[test]
fn a_staged_batch_pins_its_buffer_and_matches_direct_copies() {
  use stochastic_rs_core::simd_rng::Deterministic;

  let fgn = Fgn::<f32>::new(0.7, 4096, Some(1.0), Unseeded);
  let staged = fgn
    .sample_cuda_impl(2048, &Deterministic::new(5), &Cuda::default())
    .expect("one staged launch");
  let pinned = |m: usize| {
    let gpu = super::state::get_or_init_gpu(Cuda::default().ordinal).unwrap();
    let sized = gpu.sized_f32.lock();
    sized
      .iter()
      .find(|s| s.m == m)
      .map(|s| s.host_pinned.is_some())
  };
  assert_eq!(pinned(2048), Some(true));
  let direct = Cuda::default().with_batch_budget(1024 * (4 * 4096 + 4096) * 4);
  let copied = fgn
    .sample_cuda_impl(2048, &Deterministic::new(5), &direct)
    .expect("two direct launches");
  assert_eq!(pinned(1024), Some(false));
  assert_eq!(staged, copied);
}

/// A release drops every cache that holds the device, and the context each one opened goes with it;
/// releasing another ordinal leaves them alone.
#[test]
fn a_release_frees_every_cache_holding_the_device() {
  use stochastic_rs_core::simd_rng::Deterministic;

  use crate::process::fbm::Fbm;
  use crate::sheet::fbs::Fbs;
  use crate::traits::ProcessExt;

  let _ = Fbm::<f32, _>::new(0.7, 64, Some(1.0), Deterministic::new(5))
    .on::<Cuda>()
    .sample_par(4);
  let _ = Fbs::<f32, _>::new(0.7, 17, 9, 1.0, Deterministic::new(19))
    .on::<Cuda>()
    .sample();
  let contexts = [
    crate::euler::cuda::cached_context(Cuda::default().ordinal),
    super::state::cached_context(Cuda::default().ordinal),
    crate::sheet::fbs::cuda::cached_context(Cuda::default().ordinal),
  ]
  .map(|context| context.expect("the batches opened the device"));
  Cuda::new(1).release();
  assert!(
    contexts.iter().all(|c| c.upgrade().is_some()),
    "another ordinal's release kept them"
  );
  Cuda::default().release();
  assert!(
    contexts.iter().all(|c| c.upgrade().is_none()),
    "a cache still holds the device"
  );
}

#[test]
fn releasing_during_launches_preserves_every_batch() {
  use std::sync::atomic::AtomicBool;
  use std::sync::atomic::Ordering;

  use stochastic_rs_core::simd_rng::Deterministic;

  use crate::device::DeviceError;
  use crate::diffusion::gbm::Gbm;
  use crate::process::fbm::Fbm;
  use crate::sheet::fbs::Fbs;
  use crate::traits::ProcessExt;

  fn unharmed<R: PartialEq + std::fmt::Debug>(launch: Result<R, DeviceError>, alone: &R) {
    assert_eq!(&launch.expect("release interrupted a launch"), alone);
  }

  let gbm = |device: &Cuda| {
    Gbm::<f32, _>::new(0.05, 0.2, 64, 100.0, Some(1.0), Deterministic::new(9))
      .with_backend(device.clone())
  };
  // Three paths a chunk send eight through the two-stream pipeline.
  let piped = Cuda::default().with_batch_budget(64 * 4 * 3);
  let fbm = || Fbm::<f32, _>::new(0.7, 64, Some(1.0), Deterministic::new(5)).on::<Cuda>();
  let fbs = || Fbs::<f32, _>::new(0.7, 17, 9, 1.0, Deterministic::new(19)).on::<Cuda>();
  let fgn = Fgn::<f32>::new(0.7, 256, Some(1.0), Unseeded);
  let fgn_batch = || fgn.sample_cuda_impl(8, &Deterministic::new(5), &Cuda::default());
  let single = gbm(&Cuda::default()).try_sample_par(8).expect("CUDA");
  let pipelined = gbm(&piped).try_sample_par(8).expect("CUDA");
  let fractional = fbm().try_sample_par(4).expect("CUDA");
  let sheets = fbs().try_sample_par(2).expect("CUDA");
  let noise = fgn_batch().expect("CUDA");
  let stop = AtomicBool::new(false);
  std::thread::scope(|scope| {
    let releaser = scope.spawn(|| {
      while !stop.load(Ordering::Relaxed) {
        Cuda::default().release();
      }
    });
    let launcher = scope.spawn(|| {
      for _ in 0..8 {
        unharmed(gbm(&Cuda::default()).try_sample_par(8), &single);
        unharmed(gbm(&piped).try_sample_par(8), &pipelined);
        unharmed(fbm().try_sample_par(4), &fractional);
        unharmed(fbs().try_sample_par(2), &sheets);
        unharmed(fgn_batch(), &noise);
      }
    });
    let launched = launcher.join();
    stop.store(true, Ordering::Relaxed);
    releaser.join().expect("a release never panics");
    launched.expect("a launch never panics");
  });
  assert_eq!(
    gbm(&Cuda::default())
      .try_sample_par(8)
      .expect("a launch with no release around"),
    single
  );
}

#[test]
fn an_old_launch_cannot_repopulate_the_new_cache_after_release() {
  let device = Cuda::default();
  let gpu = super::state::get_or_init_gpu(device.ordinal).unwrap();
  let fgn = Fgn::<f32>::new(0.7, 256, Some(1.0), Unseeded);
  fgn.sample_cuda_impl(3, &Unseeded, &device).unwrap();
  assert!(!gpu.sized_f32.lock().is_empty());
  device.release();
  let fresh = super::state::get_or_init_gpu(device.ordinal).unwrap();
  assert!(fresh.sized_f32.lock().is_empty());
  assert!(!gpu.sized_f32.lock().is_empty());
  drop(gpu);
  assert!(fresh.sized_f32.lock().is_empty());
}

/// The fGN and sheet kernels draw each normal from the Euler kernels' Philox source on the
/// batch-global cell under a site of their own, in both precisions, with no generator of their own.
#[test]
fn the_fgn_and_sheet_kernels_draw_from_the_shared_philox() {
  for real in ["float", "double"] {
    let fgn = super::kernels::gen_scale_source(real);
    let sheet = crate::sheet::fbs::cuda::kernel_source(real);
    for (name, source, sites) in [
      ("fGN", &fgn, &["site_fgn"][..]),
      (
        "sheet",
        &sheet,
        &["site_sheet,", "site_sheet_correction"][..],
      ),
    ] {
      assert!(
        source.contains("__device__ __forceinline__ void stoch_philox("),
        "{name} {real}: the Philox prelude is missing"
      );
      for site in sites {
        for which in ["0u", "1u"] {
          let call = format!("(unsigned int)(cell >> 32), {which}, {site}");
          let correction = format!("(unsigned int)(global >> 32), {which}, {site}");
          assert!(
            source.contains(&call) || source.contains(&correction),
            "{name} {real}: no {which} draw under {site}"
          );
        }
      }
      for gone in ["0xD2511F53u * lo", "2.3283064365386963e-10", "philox_pair"] {
        assert!(!source.contains(gone), "{name} {real}: {gone} is left");
      }
    }
  }
}
