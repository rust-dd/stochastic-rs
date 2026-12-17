//! In-place complex transforms. A plan owns its stream, including during partial cache setup.

use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::Arc;

use cudarc::cufft;
use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtrMut;
use cudarc::driver::DeviceRepr;

use super::driver_error;
use crate::device::DeviceError;
use crate::traits::FloatExt;

pub(crate) struct FftPlan<T> {
  handle: cufft::sys::cufftHandle,
  stream: Arc<CudaStream>,
  scalars: usize,
  precision: PhantomData<T>,
}

impl<T: DeviceRepr + FloatExt> FftPlan<T> {
  pub(crate) fn new(stream: &Arc<CudaStream>, len: i32, batch: i32) -> Result<Self, DeviceError> {
    let ty = if TypeId::of::<T>() == TypeId::of::<f32>() {
      cufft::sys::cufftType::CUFFT_C2C
    } else {
      assert_eq!(TypeId::of::<T>(), TypeId::of::<f64>());
      cufft::sys::cufftType::CUFFT_Z2Z
    };
    stream
      .context()
      .bind_to_thread()
      .map_err(|e| driver_error("cuFFT context", e))?;
    let handle = cufft::result::plan_1d(len, ty, batch).map_err(|e| {
      if e.0 == cufft::sys::cufftResult::CUFFT_ALLOC_FAILED {
        DeviceError::OutOfMemory(format!("cuFFT plan: {e}"))
      } else {
        DeviceError::Launch(format!("cuFFT plan: {e}"))
      }
    })?;
    let plan = Self {
      handle,
      stream: Arc::clone(stream),
      scalars: 2 * len as usize * batch as usize,
      precision: PhantomData,
    };
    // SAFETY: the stream belongs to the current context and the plan keeps it alive.
    unsafe { cufft::result::set_stream(handle, stream.cu_stream() as _) }
      .map_err(|e| DeviceError::Launch(format!("cuFFT set_stream: {e}")))?;
    Ok(plan)
  }

  pub(crate) fn forward(&mut self, data: &mut CudaSlice<T>) -> Result<(), DeviceError> {
    assert!(Arc::ptr_eq(data.stream(), &self.stream) && data.len() == self.scalars);
    self
      .stream
      .context()
      .bind_to_thread()
      .map_err(|e| driver_error("cuFFT context", e))?;
    let (ptr, _guard) = data.device_ptr_mut(&self.stream);
    const FORWARD: i32 = -1;
    // SAFETY: the plan selects the same precision as T. The checked buffer holds exactly
    // len * batch interleaved complex numbers, and exclusive access serializes plan use.
    unsafe {
      if TypeId::of::<T>() == TypeId::of::<f32>() {
        cufft::result::exec_c2c(self.handle, ptr as *mut _, ptr as *mut _, FORWARD)
      } else {
        cufft::result::exec_z2z(self.handle, ptr as *mut _, ptr as *mut _, FORWARD)
      }
    }
    .map_err(|e| DeviceError::Launch(format!("cuFFT: {e}")))
  }
}

impl<T> Drop for FftPlan<T> {
  fn drop(&mut self) {
    let _ = self.stream.context().bind_to_thread();
    // SAFETY: the plan is the sole owner of this handle, even if set_stream failed.
    unsafe {
      let _ = cufft::result::destroy(self.handle);
    }
  }
}
