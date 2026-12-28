//! Page-locked, CPU-readable landing buffers for asynchronous CUDA transfers.

use std::mem::MaybeUninit;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use cudarc::driver::DeviceRepr;
use cudarc::driver::result;

use super::driver_error;
use crate::device::DeviceError;

pub(crate) struct PinnedHost<T> {
  ptr: *mut MaybeUninit<T>,
  capacity: usize,
  pending: Option<(Arc<CudaStream>, usize)>,
}

// SAFETY: the owner moves with the allocation. Only an exclusive borrow may start or drain a copy.
unsafe impl<T: Send> Send for PinnedHost<T> {}

impl<T: DeviceRepr + Copy> PinnedHost<T> {
  /// Release a small allocation before pinning a larger one. Write-combined pages slow CPU reads.
  pub(crate) fn take(slot: &mut Option<Self>, len: usize) -> Result<Self, DeviceError> {
    if let Some(buffer) = slot.take()
      && buffer.capacity >= len
      && buffer.pending.is_none()
    {
      return Ok(buffer);
    }
    let bytes = std::alloc::Layout::array::<T>(len)
      .map_err(|_| DeviceError::Config("pinned buffer length overflow".into()))?
      .size();
    // SAFETY: the layout fits an allocation, released by Drop after any queued copy.
    let ptr = unsafe { result::malloc_host(bytes, 0) }
      .map_err(|e| driver_error("malloc_host", e))?
      .cast();
    Ok(Self {
      ptr,
      capacity: len,
      pending: None,
    })
  }

  /// Enqueue only the live prefix of a potentially larger cached output.
  pub(crate) fn enqueue(&mut self, src: &CudaSlice<T>, len: usize) -> Result<(), DeviceError> {
    assert!(self.pending.is_none() && len <= self.capacity && len <= src.len());
    let stream = src.stream();
    stream
      .context()
      .bind_to_thread()
      .map_err(|e| driver_error("dtoh context", e))?;
    let (ptr, _read) = src.device_ptr(stream);
    // SAFETY: the prefix fits both buffers. The source guard records this stream's read.
    // The destination stays unobservable until wait, and Drop drains an abandoned transfer.
    unsafe {
      let dst = std::slice::from_raw_parts_mut(self.ptr, len);
      result::memcpy_dtoh_async(dst, ptr, stream.cu_stream())
    }
    .map_err(|e| driver_error("dtoh", e))?;
    self.pending = Some((Arc::clone(stream), len));
    Ok(())
  }

  pub(crate) fn wait(&mut self) -> Result<&[T], DeviceError> {
    let (stream, len) = self.pending.as_ref().expect("a queued CUDA copy");
    stream
      .synchronize()
      .map_err(|e| driver_error("dtoh sync", e))?;
    // SAFETY: the device wrote this many elements of T and the stream finished the transfer.
    let values = unsafe { std::slice::from_raw_parts(self.ptr.cast::<T>(), *len) };
    self.pending = None;
    Ok(values)
  }

  pub(crate) fn read<'a>(
    slot: &'a mut Option<Self>,
    src: &CudaSlice<T>,
  ) -> Result<&'a [T], DeviceError> {
    let buffer = Self::take(slot, src.len())?;
    let buffer = slot.insert(buffer);
    buffer.enqueue(src, src.len())?;
    buffer.wait()
  }
}

impl<T> Drop for PinnedHost<T> {
  fn drop(&mut self) {
    if let Some((stream, _)) = &self.pending {
      let _ = stream.synchronize();
    }
    // SAFETY: this allocation came from malloc_host and no copy is in flight.
    unsafe {
      let _ = result::free_host(self.ptr.cast());
    }
  }
}
