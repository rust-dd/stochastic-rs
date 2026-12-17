use std::sync::Arc;
use std::time::Instant;

use cudarc::cufft;
use cudarc::driver::*;
use ndarray::Array2;
use parking_lot::Mutex;
use rayon::prelude::*;
use stochastic_rs_core::simd_rng::SeedExt;

use super::super::Fgn;
use super::state::CUFFT_FORWARD;
use super::state::GpuKernels;
use super::state::PinnedHost;
use super::state::SIZED_F32;
use super::state::SIZED_F64;
use super::state::SizedCtx;
use super::state::get_or_init_gpu;
use super::state::staging;
use crate::device::DeviceError;
use crate::device::cuda::driver_error;
use crate::device::launch_len;
use crate::euler::FgnSpec;
use crate::traits::FloatExt;

type Result<T> = std::result::Result<T, DeviceError>;

/// Outputs of this byte size or more take the pinned-staging, parallel-copy path; smaller ones
/// go direct through `clone_dtoh`, where staging and rayon cost more than they save.
const STAGING_MIN_BYTES: usize = 32 << 20;

/// `rows` cut until a launch of `streams` paths a row keeps every index in the kernels' `int`: a
/// path is `2n` complex work values and the kernel writes `data[2 * tid + 1]`, so it costs `4n`.
pub(crate) fn index_rows(rows: usize, streams: usize, n: usize) -> usize {
  crate::device::rows_within_index_limit(
    rows,
    streams.saturating_mul(4).saturating_mul(n),
    i32::MAX as usize,
  )
}

/// One launch's integer kernel and plan arguments, each checked against the
/// type the kernel or cuFFT takes it in rather than cast into it.
struct LaunchArgs {
  /// The transform length `2n`: the generate kernel's period, the read-out's
  /// stride and the plan's length.
  traj: i32,
  /// Rows of the launch, the plan's batch.
  batch: i32,
  /// Complex values the generate kernel writes, and the grid covering them.
  total: i32,
  grid: u32,
  /// The read-out's row length, its element count and its grid.
  out_size: i32,
  total_out: i32,
  grid_out: u32,
}

impl LaunchArgs {
  /// The arguments of a launch of `m` rows of an `n`-point embedding, each
  /// `out_size` values long once read out.
  fn new(n: usize, m: usize, out_size: usize) -> Result<Self> {
    let traj_size = n.saturating_mul(2);
    // The generate kernel writes `data[2 * tid + 1]` for every `tid` below
    // `total`, so the work buffer's whole length must fit the `int` too.
    launch_len::<i32>(m.saturating_mul(2).saturating_mul(traj_size), "data")?;
    Ok(Self {
      traj: launch_len(traj_size, "traj_size")?,
      batch: launch_len(m, "batch")?,
      total: launch_len(m * traj_size, "total")?,
      grid: launch_len(m * traj_size, "gen_scale grid")?,
      out_size: launch_len(out_size, "out_size")?,
      total_out: launch_len(m.saturating_mul(out_size), "total")?,
      grid_out: launch_len(m.saturating_mul(out_size), "extract grid")?,
    })
  }
}

/// An output `Vec<T>` with its pages pre-faulted in parallel. Call it right after the kernels
/// launch: faulting then overlaps device compute, and the fault cost dominates a large transfer.
fn alloc_prefaulted<T: ValidAsZeroBits + Copy>(len: usize) -> Vec<T> {
  let mut v = Vec::<T>::with_capacity(len);
  let spare = v.spare_capacity_mut();
  let bytes = std::mem::size_of_val(spare);
  // SAFETY: the slice covers exactly the reserved capacity, and a
  // `MaybeUninit<u8>` asks nothing of the bytes behind it.
  let raw = unsafe {
    std::slice::from_raw_parts_mut(spare.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>, bytes)
  };
  const CHUNK: usize = 1 << 22;
  raw
    .par_chunks_mut(CHUNK)
    .for_each(|c| c.fill(std::mem::MaybeUninit::new(0)));
  // SAFETY: every element up to the capacity is now zero bytes, which
  // `ValidAsZeroBits` says is a value of `T`.
  unsafe { v.set_len(len) };
  v
}

/// DMAs a device buffer through the cached page-locked staging buffer, then copies into `host`
/// in parallel; `host` must be pre-faulted (see [`alloc_prefaulted`]) so the copy takes no faults.
fn drain_into<T>(
  stream: &Arc<CudaStream>,
  d_out: &CudaSlice<T>,
  staging: &mut PinnedHost<T>,
  host: &mut [T],
) -> Result<()>
where
  T: Copy + Send + Sync + DeviceRepr,
{
  let len = host.len();
  debug_assert_eq!(staging.len, len, "staging buffer sized to the output");
  // SAFETY: the cached buffer belongs to this shape and is exclusively borrowed.
  let dst = unsafe { staging.as_mut_slice(len) };
  stream
    .memcpy_dtoh(d_out, dst)
    .map_err(|e| DeviceError::Launch(format!("dtoh: {e}")))?;
  stream
    .synchronize()
    .map_err(|e| DeviceError::Launch(format!("sync dtoh: {e}")))?;

  // SAFETY: synchronization completed the copy of all len elements.
  let src = unsafe { staging.as_slice(len) };
  const CHUNK: usize = 1 << 18;
  host
    .par_chunks_mut(CHUNK)
    .zip(src.par_chunks(CHUNK))
    .for_each(|(o, p)| o.copy_from_slice(p));
  Ok(())
}

pub(crate) trait Precision: FloatExt + DeviceRepr + ValidAsZeroBits {
  const PLAN: cufft::sys::cufftType;
  fn cache() -> &'static Mutex<Vec<SizedCtx<Self>>>;
  fn kernels(gpu: &GpuKernels) -> (&CudaFunction, &CudaFunction);
  fn forward(state: &mut SizedCtx<Self>, stream: &Arc<CudaStream>) -> Result<()>;
}

macro_rules! precision {
  ($t:ty, $cache:ident, $gen:ident, $extract:ident, $plan:ident, $exec:ident) => {
    impl Precision for $t {
      const PLAN: cufft::sys::cufftType = cufft::sys::cufftType::$plan;

      fn cache() -> &'static Mutex<Vec<SizedCtx<Self>>> {
        &$cache
      }

      fn kernels(gpu: &GpuKernels) -> (&CudaFunction, &CudaFunction) {
        (&gpu.$gen, &gpu.$extract)
      }

      fn forward(state: &mut SizedCtx<Self>, stream: &Arc<CudaStream>) -> Result<()> {
        let (ptr, _guard) = state.d_data.device_ptr_mut(stream);
        // SAFETY: the plan covers the paired real and imaginary values in this cached buffer.
        unsafe {
          cufft::result::$exec(state.fft_plan, ptr as *mut _, ptr as *mut _, CUFFT_FORWARD)
            .map_err(|e| DeviceError::Launch(format!("cuFFT: {e}")))
        }
      }
    }
  };
}

precision!(
  f32,
  SIZED_F32,
  gen_scale_f32,
  extract_f32,
  CUFFT_C2C,
  exec_c2c
);
precision!(
  f64,
  SIZED_F64,
  gen_scale_f64,
  extract_f64,
  CUFFT_Z2Z,
  exec_z2z
);

/// Keep the cache locked until the consumer has copied the output off the reusable buffer.
fn with_output<T: Precision, R>(
  spec: &FgnSpec<'_, impl FloatExt>,
  m: usize,
  first: usize,
  seed: u64,
  ordinal: usize,
  finish: impl FnOnce(&Arc<CudaStream>, &mut SizedCtx<T>, Option<Instant>) -> Result<R>,
) -> Result<R> {
  let n = spec.n;
  let offset = spec.offset;
  let out_size = n
    .checked_sub(offset)
    .ok_or_else(|| DeviceError::Config("fGn offset exceeds the FFT grid".into()))?;
  let args = LaunchArgs::new(n, m, out_size)?;
  let traj_size = 2 * n;
  if spec.sqrt_eigenvalues.len() != traj_size {
    return Err(DeviceError::Config(
      "fGn spectrum must cover the FFT grid".into(),
    ));
  }
  let hurst_bits = spec.hurst.to_bits();
  let t_bits = spec.t.to_bits();
  let hurst = T::from_f64_fast(spec.hurst);
  let scale = T::from_usize_(out_size.max(1)).powf(-hurst) * T::from_f64_fast(spec.t).powf(hurst);
  let gpu = get_or_init_gpu(ordinal)?;
  let stream = &gpu.stream;
  let (gen_scale, extract) = T::kernels(&gpu);
  let mut sized = T::cache().lock();
  let s = crate::device::lru_slot(
    &mut sized,
    |s| {
      Arc::ptr_eq(s.d_out.stream(), stream)
        && s.n == n
        && s.m == m
        && s.offset == offset
        && s.hurst_bits == hurst_bits
        && s.t_bits == t_bits
    },
    || {
      let eigs = spec
        .sqrt_eigenvalues
        .iter()
        .map(|x| T::from_f64_fast(x.to_f64().unwrap()))
        .collect::<Vec<_>>();
      Ok(SizedCtx {
        d_eigs: stream
          .clone_htod(&eigs)
          .map_err(|e| driver_error("htod eigs", e))?,
        d_data: stream
          .alloc_zeros::<T>(2 * m * traj_size)
          .map_err(|e| driver_error("alloc data", e))?,
        d_out: stream
          .alloc_zeros::<T>(m * out_size)
          .map_err(|e| driver_error("alloc out", e))?,
        fft_plan: crate::device::cuda::make_plan(stream, args.traj, args.batch, T::PLAN)?,
        host_pinned: None,
        n,
        m,
        offset,
        hurst_bits,
        t_bits,
      })
    },
  )?;
  let started = log::log_enabled!(log::Level::Trace).then(Instant::now);
  // One Philox key per batch. A retry or split changes only the starting cell.
  let [seed_lo, seed_hi] = crate::euler::philox::key(seed);
  let first_cell = (first * traj_size) as u64;
  // SAFETY: LaunchArgs checks the grid and buffer extents. Both kernels use T's precision.
  unsafe {
    stream
      .launch_builder(gen_scale)
      .arg(&mut s.d_data)
      .arg(&s.d_eigs)
      .arg(&args.traj)
      .arg(&args.total)
      .arg(&seed_lo)
      .arg(&seed_hi)
      .arg(&first_cell)
      .launch(LaunchConfig::for_num_elems(args.grid))
      .map_err(|e| DeviceError::Launch(format!("gen_scale: {e}")))?;
  }
  T::forward(s, stream)?;
  // SAFETY: the extraction grid writes exactly m rows of out_size elements.
  unsafe {
    stream
      .launch_builder(extract)
      .arg(&s.d_data)
      .arg(&mut s.d_out)
      .arg(&args.out_size)
      .arg(&args.traj)
      .arg(&scale)
      .arg(&args.total_out)
      .launch(LaunchConfig::for_num_elems(args.grid_out))
      .map_err(|e| DeviceError::Launch(format!("extract: {e}")))?;
  }
  finish(stream, s, started)
}

pub(crate) fn sample_device<T: Precision>(
  spec: &FgnSpec<'_, impl FloatExt>,
  m: usize,
  first: usize,
  seed: u64,
  ordinal: usize,
) -> Result<CudaSlice<T>> {
  with_output::<T, _>(
    spec,
    spec.streams * m,
    spec.streams * first,
    seed,
    ordinal,
    |stream, s, _| {
      stream
        .clone_dtod(&s.d_out)
        .map_err(|e| driver_error("dtod", e))
    },
  )
}

fn copy_to_host<T: Precision>(
  stream: &Arc<CudaStream>,
  s: &mut SizedCtx<T>,
  started: Option<Instant>,
) -> Result<Vec<T>> {
  let len = s.d_out.len();
  let prefaulted = (len * size_of::<T>() >= STAGING_MIN_BYTES).then(|| alloc_prefaulted::<T>(len));
  let compute = if let Some(t) = started {
    stream
      .synchronize()
      .map_err(|e| driver_error("compute sync", e))?;
    t.elapsed()
  } else {
    std::time::Duration::ZERO
  };
  let host = match prefaulted {
    Some(mut host) => {
      drain_into(
        stream,
        &s.d_out,
        staging(&mut s.host_pinned, len)?,
        &mut host,
      )?;
      host
    }
    None => stream
      .clone_dtoh(&s.d_out)
      .map_err(|e| driver_error("dtoh", e))?,
  };
  if let Some(t) = started {
    let total = t.elapsed();
    log::trace!(
      "CUDAPROF {} n={} m={} compute={:.2?} dtoh={:.2?} total={:.2?}",
      std::any::type_name::<T>(),
      s.n,
      s.m,
      compute,
      total.saturating_sub(compute),
      total
    );
  }
  Ok(host)
}

impl<T: FloatExt, S: SeedExt, B> Fgn<T, S, B> {
  pub(crate) fn sample_cuda_impl<S2: SeedExt>(
    &self,
    m: usize,
    seed_src: &S2,
    device: &crate::device::Cuda,
  ) -> Result<Array2<T>>
  where
    T: Precision,
  {
    let spec = self.fgn_spec(1);
    let out_size = spec.n - spec.offset;
    let seed = seed_src.next_seed();
    let rows = index_rows(
      crate::device::chunk_rows(device.batch_budget, 4 * spec.n + out_size, size_of::<T>()),
      1,
      spec.n,
    );
    let mut out = Array2::zeros((m, out_size));
    crate::device::over_chunks(m, rows, |first, len| {
      let host = with_output(&spec, len, first, seed, device.ordinal, copy_to_host::<T>)?;
      out.as_slice_mut().unwrap()[first * out_size..(first + len) * out_size]
        .copy_from_slice(&host);
      Ok(())
    })?;
    Ok(out)
  }
}
