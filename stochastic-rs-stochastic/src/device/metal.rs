use std::cell::RefCell;
use std::rc::Rc;
use std::thread::LocalKey;

use metal_oxide::Device;
use metal_oxide::Pipeline;

use super::DeviceError;
use super::DeviceInfo;

/// The kernel crate's launch functions and records, with its library built with fast math.
#[metal_oxide::kernels(path = "../stochastic-rs-metal-kernels", math = "fast")]
pub(crate) mod bindings {}

type Result<T> = std::result::Result<T, DeviceError>;

pub(crate) struct Context {
  pub(crate) ordinal: usize,
  pub(crate) device: Device,
}

impl Context {
  pub(crate) fn pipeline(&self, name: &str) -> Result<Pipeline> {
    bindings::pipeline(&self.device, name).map_err(device_error)
  }
}

thread_local! {
  static CONTEXTS: RefCell<Vec<Rc<Context>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn context(ordinal: usize) -> Result<Rc<Context>> {
  CONTEXTS.with_borrow_mut(|contexts| {
    if let Some(context) = contexts.iter().find(|context| context.ordinal == ordinal) {
      return Ok(Rc::clone(context));
    }
    let device = create_device(ordinal)?;
    let context = Rc::new(Context { ordinal, device });
    contexts.push(Rc::clone(&context));
    Ok(context)
  })
}

/// Drops the calling thread's context for `ordinal`; it goes once no cache still holds it.
pub(crate) fn release(ordinal: usize) {
  CONTEXTS.with_borrow_mut(|contexts| contexts.retain(|context| context.ordinal != ordinal));
}

pub(crate) fn release_slot<C>(
  slot: &'static LocalKey<RefCell<Option<(usize, C)>>>,
  ordinal: usize,
) {
  slot.with_borrow_mut(|slot| {
    if slot.as_ref().is_some_and(|(index, _)| *index == ordinal) {
      *slot = None;
    }
  });
}

fn create_device(ordinal: usize) -> Result<Device> {
  if ordinal == 0 {
    return Device::system_default().map_err(device_error);
  }
  let mut devices = Device::all().map_err(device_error)?;
  if ordinal < devices.len() {
    Ok(devices.swap_remove(ordinal))
  } else {
    Err(DeviceError::Unavailable(format!(
      "no Metal device at index {ordinal}; this machine has {}",
      devices.len()
    )))
  }
}

/// Half the recommended working set, since launches also hold parameters and tables;
/// `usize::MAX` when the device will not open, which the following launch reports.
pub(crate) fn working_set(ordinal: usize) -> usize {
  context(ordinal)
    .map(|context| (context.device.recommended_max_working_set_size() / 2) as usize)
    .unwrap_or(usize::MAX)
}

pub(crate) fn probe(ordinal: usize) -> Result<DeviceInfo> {
  let context = context(ordinal)?;
  context.pipeline("fft_tile")?;
  Ok(DeviceInfo::new(
    "Metal",
    context.device.name(),
    &["f32"],
    Some(ordinal),
  ))
}

pub(crate) fn device_error(error: metal_oxide::Error) -> DeviceError {
  use metal_oxide::Error;
  match error {
    Error::DeviceUnavailable | Error::UnsupportedDevice(_) => {
      DeviceError::Unavailable(error.to_string())
    }
    Error::AllocationFailed { .. } | Error::BufferTooLarge { .. } | Error::OutOfMemory(_) => {
      DeviceError::OutOfMemory(error.to_string())
    }
    Error::Library(_) | Error::Artifact(_) => DeviceError::Compile(error.to_string()),
    _ => DeviceError::Launch(error.to_string()),
  }
}

#[cfg(test)]
mod tests {
  use metal_oxide::Error;

  use super::CONTEXTS;
  use super::DeviceError;
  use super::device_error;
  use super::probe;
  use super::release;

  #[test]
  fn probing_loads_the_library_used_for_sampling() {
    release(0);
    let info = probe(0).expect("a usable Metal library");
    CONTEXTS.with_borrow(|contexts| {
      let loaded = contexts.iter().find(|c| c.ordinal == 0).unwrap();
      assert_eq!(loaded.device.name(), info.name);
    });
    release(0);
  }

  #[test]
  fn pipeline_and_kernel_lookup_failures_use_the_launch_channel() {
    for error in [
      Error::Pipeline("pipeline creation failed".into()),
      Error::KernelNotFound("missing_kernel".into()),
    ] {
      let message = error.to_string();
      assert!(matches!(device_error(error), DeviceError::Launch(reason) if reason == message));
    }
    assert!(matches!(
      device_error(Error::Library("invalid library".into())),
      DeviceError::Compile(_)
    ));
  }
}
