use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::OnceLock;

use cudarc::cufft;
use cudarc::driver::CudaStream;
use cudarc::driver::DriverError;
use parking_lot::Mutex;

use super::DeviceError;

type Slot<T> = OnceLock<Result<Arc<T>, DeviceError>>;

/// Each launch owns its device state until it finishes, even if release detaches the slot.
pub(crate) struct DeviceCache<T>(Mutex<BTreeMap<usize, Arc<Slot<T>>>>);

impl<T> DeviceCache<T> {
  pub(crate) const fn new() -> Self {
    Self(Mutex::new(BTreeMap::new()))
  }

  pub(crate) fn get(
    &self,
    ordinal: usize,
    open: impl FnOnce(usize) -> Result<T, DeviceError>,
  ) -> Result<Arc<T>, DeviceError> {
    let slot = self.0.lock().entry(ordinal).or_default().clone();
    // Opening and compiling must not block other ordinals or a concurrent release.
    let state = slot.get_or_init(|| open(ordinal).map(Arc::new));
    if state.is_err() {
      let mut devices = self.0.lock();
      if devices.get(&ordinal).is_some_and(|s| Arc::ptr_eq(s, &slot)) {
        devices.remove(&ordinal);
      }
    }
    state.clone()
  }

  pub(crate) fn release(&self, ordinal: usize) {
    // CUDA destructors can synchronise. Run them outside the registry lock.
    let removed = self.0.lock().remove(&ordinal);
    drop(removed);
  }

  #[cfg(test)]
  pub(crate) fn cached(&self, ordinal: usize) -> Option<Arc<T>> {
    self.0.lock().get(&ordinal)?.get()?.as_ref().ok().cloned()
  }
}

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
  // cuFFT acts on the calling thread's current context, even when reusing an existing stream.
  stream
    .context()
    .bind_to_thread()
    .map_err(|e| driver_error("cuFFT context", e))?;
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

#[cfg(test)]
mod tests {
  use std::sync::Barrier;
  use std::sync::atomic::AtomicUsize;
  use std::sync::atomic::Ordering::Relaxed;

  use super::*;

  #[test]
  fn alternating_devices_keep_their_own_buffers_until_release() {
    let cache = DeviceCache::new();
    let opens = AtomicUsize::new(0);
    let open = |d| {
      opens.fetch_add(1, Relaxed);
      Ok(Mutex::new(vec![d]))
    };
    let first = cache.get(0, open).unwrap();
    let other = cache.get(1, open).unwrap();
    for d in (0..128).map(|i| i % 2) {
      let slot = cache.get(d, open).unwrap();
      assert!(Arc::ptr_eq(&slot, if d == 0 { &first } else { &other }));
    }
    assert_eq!(opens.load(Relaxed), 2);
    cache.release(0);
    let fresh = cache.get(0, open).unwrap();
    first.lock().push(42);
    assert_eq!(*fresh.lock(), [0]);
    assert!(Arc::ptr_eq(&other, &cache.get(1, open).unwrap()));
    assert_eq!(opens.load(Relaxed), 3);
  }

  #[test]
  fn concurrent_first_use_opens_each_device_once() {
    let cache = DeviceCache::new();
    let opens = AtomicUsize::new(0);
    let start = Barrier::new(8);
    std::thread::scope(|scope| {
      for i in 0..8 {
        let start = &start;
        let cache = &cache;
        let opens = &opens;
        scope.spawn(move || {
          start.wait();
          let value = cache
            .get(i % 2, |d| {
              opens.fetch_add(1, Relaxed);
              Ok(d)
            })
            .unwrap();
          assert_eq!(*value, i % 2);
        });
      }
    });
    assert_eq!(opens.load(Relaxed), 2);
  }

  #[test]
  fn a_failed_open_cannot_remove_a_replacement_or_poison_a_retry() {
    let cache = DeviceCache::new();
    let fail = |_| Err(DeviceError::Unavailable("test".into()));
    assert!(cache.get(0, fail).is_err());
    let old = cache.get(0, |d| {
      cache.release(d);
      cache.get(d, |_| Ok(42))?;
      fail(d)
    });
    assert!(old.is_err());
    assert_eq!(*cache.get(0, fail).unwrap(), 42);
  }
}
