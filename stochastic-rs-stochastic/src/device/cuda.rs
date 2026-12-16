use std::sync::Arc;

use cudarc::cufft;
use cudarc::driver::CudaStream;
use cudarc::driver::DriverError;

use super::DeviceError;

pub(crate) fn driver_error(what: &str, e: DriverError) -> DeviceError {
  if e.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
    DeviceError::OutOfMemory(format!("{what}: {e}"))
  } else {
    DeviceError::Launch(format!("{what}: {e}"))
  }
}

pub(crate) fn make_plan(
  stream: &Arc<CudaStream>,
  len: i32,
  batch: i32,
  ty: cufft::sys::cufftType,
) -> Result<cufft::sys::cufftHandle, DeviceError> {
  let plan = cufft::result::plan_1d(len, ty, batch).map_err(|e| {
    if e.0 == cufft::sys::cufftResult::CUFFT_ALLOC_FAILED {
      DeviceError::OutOfMemory(format!("cuFFT plan: {e}"))
    } else {
      DeviceError::Launch(format!("cuFFT plan: {e}"))
    }
  })?;
  unsafe {
    if let Err(e) = cufft::result::set_stream(plan, stream.cu_stream() as _) {
      let _ = cufft::result::destroy(plan);
      return Err(DeviceError::Launch(format!("cuFFT set_stream: {e}")));
    }
  }
  Ok(plan)
}
