use std::sync::Arc;

use cudarc::driver::*;
use cudarc::nvrtc;
use parking_lot::Mutex;

use super::kernels::EXTRACT_F32;
use super::kernels::EXTRACT_F64;
use super::kernels::gen_scale_source;
use crate::device::DeviceError;
use crate::device::cuda::DeviceCache;
use crate::device::cuda::FftPlan;
use crate::device::cuda::PinnedHost;

type Result<T> = std::result::Result<T, DeviceError>;

/// Persistent GPU state: compiled kernels and stream (survives param changes).
pub(crate) struct GpuKernels {
  pub(super) sized_f32: Mutex<Vec<SizedCtx<f32>>>,
  pub(super) sized_f64: Mutex<Vec<SizedCtx<f64>>>,
  pub(super) stream: Arc<CudaStream>,
  pub(super) gen_scale_f32: CudaFunction,
  pub(super) extract_f32: CudaFunction,
  pub(super) gen_scale_f64: CudaFunction,
  pub(super) extract_f64: CudaFunction,
}

static GPU: DeviceCache<GpuKernels> = DeviceCache::new();

/// Drops the fGN kernels, cuFFT plans and buffers cached for `ordinal`.
pub(crate) fn release(ordinal: usize) {
  GPU.release(ordinal);
}

#[cfg(test)]
pub(super) fn cached_context(ordinal: usize) -> Option<std::sync::Weak<CudaContext>> {
  GPU
    .cached(ordinal)
    .map(|gpu| Arc::downgrade(gpu.stream.context()))
}

pub(super) fn get_or_init_gpu(ordinal: usize) -> Result<Arc<GpuKernels>> {
  GPU.get(ordinal, open)
}

fn open(ordinal: usize) -> Result<GpuKernels> {
  let ctx =
    CudaContext::new(ordinal).map_err(|e| DeviceError::Unavailable(format!("CudaContext: {e}")))?;
  let stream = ctx
    .new_stream()
    .map_err(|e| DeviceError::Launch(format!("stream: {e}")))?;
  let c = stream.context();

  let load = |src: &str, name: &str| -> Result<CudaFunction> {
    let ptx =
      nvrtc::compile_ptx(src).map_err(|e| DeviceError::Compile(format!("NVRTC {name}: {e}")))?;
    let m = c
      .load_module(ptx)
      .map_err(|e| DeviceError::Launch(format!("load {name}: {e}")))?;
    m.load_function(name)
      .map_err(|e| DeviceError::Launch(format!("fn {name}: {e}")))
  };

  Ok(GpuKernels {
    sized_f32: Mutex::new(Vec::new()),
    sized_f64: Mutex::new(Vec::new()),
    gen_scale_f32: load(&gen_scale_source("float"), "gen_scale_float")?,
    extract_f32: load(EXTRACT_F32, "extract_f32")?,
    gen_scale_f64: load(&gen_scale_source("double"), "gen_scale_double")?,
    extract_f64: load(EXTRACT_F64, "extract_f64")?,
    stream,
  })
}

/// Per-precision GPU state: FFT plan and device buffers, re-created on param change.
pub(crate) struct SizedCtx<T> {
  pub(super) fft_plan: FftPlan<T>,
  pub(super) d_eigs: CudaSlice<T>,
  pub(super) d_data: CudaSlice<T>,
  pub(super) d_out: CudaSlice<T>,
  pub(super) host_pinned: Option<PinnedHost<T>>,
  pub(super) n: usize,
  pub(super) m: usize,
  pub(super) offset: usize,
  pub(super) hurst_bits: u64,
  pub(super) t_bits: u64,
}
