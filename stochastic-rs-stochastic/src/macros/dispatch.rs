/// One constructor argument of a class: through the `=> map` the class names for it, else through
/// the precision shims.
#[cfg(feature = "python")]
macro_rules! py_arg {
  (f32, $param:ident) => {
    stochastic_rs_core::python::IntoF32::into_f32($param)
  };
  (f64, $param:ident) => {
    stochastic_rs_core::python::IntoF64::into_f64($param)
  };
  ($precision:ident, $param:ident, $map:path) => {
    $map($param)
  };
}

#[cfg(feature = "python")]
macro_rules! py_dispatch {
  ($self:expr, |$inner:ident| $body:expr) => {
    if let Some(ref $inner) = $self.inner_f64 {
      $body
    } else if let Some(ref $inner) = $self.seeded_f64 {
      $body
    } else if let Some(ref $inner) = $self.inner_f32 {
      $body
    } else if let Some(ref $inner) = $self.seeded_f32 {
      $body
    } else {
      unreachable!()
    }
  };
}

#[cfg(feature = "python")]
macro_rules! py_terminal {
  ($obj:expr, $py:ident, $m:ident, $method:ident) => {{
    if $obj.device != $crate::python_device::Device::Cpu {
      return Err(pyo3::exceptions::PyValueError::new_err(
        "terminal sampling requires device='cpu', use sample_par on other devices",
      ));
    }
    py_dispatch!($obj, |p| $crate::python_paths::one($py, || p.$method($m)))
  }};
}

/// One `sample*` body over a `float64` slot on the class's device: the host slot as is, a device
/// slot re-typed on a clone sharing its seed state. `Device::parse` rejects the `f32` devices.
#[cfg(feature = "python")]
macro_rules! py_on_device_f64 {
  ($device:expr, $inner:ident, |$p:ident| $body:expr) => {
    match $device {
      $crate::python_device::Device::Cpu => {
        let $p = $inner;
        $body
      }
      #[cfg(accelerate_backend)]
      $crate::python_device::Device::Accelerate => {
        let owned = $inner.clone().with_backend($crate::device::Accelerate);
        let $p = &owned;
        $body
      }
      #[cfg(feature = "cuda")]
      $crate::python_device::Device::Cuda(ordinal, budget) => {
        let owned = $inner
          .clone()
          .with_backend($crate::device::Cuda::new(ordinal).with_batch_budget(budget));
        let $p = &owned;
        $body
      }
      #[allow(unreachable_patterns)]
      _ => unreachable!("single-precision devices are rejected for float64 at construction"),
    }
  };
}

/// `py_on_device_f64!` for a `float32` slot, which every compiled device
/// accepts.
#[cfg(feature = "python")]
macro_rules! py_on_device_f32 {
  ($device:expr, $inner:ident, |$p:ident| $body:expr) => {
    match $device {
      $crate::python_device::Device::Cpu => {
        let $p = $inner;
        $body
      }
      #[cfg(accelerate_backend)]
      $crate::python_device::Device::Accelerate => {
        let owned = $inner.clone().with_backend($crate::device::Accelerate);
        let $p = &owned;
        $body
      }
      #[cfg(feature = "cuda")]
      $crate::python_device::Device::Cuda(ordinal, budget) => {
        let owned = $inner
          .clone()
          .with_backend($crate::device::Cuda::new(ordinal).with_batch_budget(budget));
        let $p = &owned;
        $body
      }
      #[cfg(metal_backend)]
      $crate::python_device::Device::Metal(ordinal, budget) => {
        let owned = $inner
          .clone()
          .with_backend($crate::device::Metal::new(ordinal).with_batch_budget(budget));
        let $p = &owned;
        $body
      }
      #[allow(unreachable_patterns)]
      _ => unreachable!("devices this build lacks are rejected at construction"),
    }
  };
}

/// `py_dispatch!` for a class with a `device` field: the four slots, each
/// routed through `py_on_device_f64!` / `py_on_device_f32!`.
#[cfg(feature = "python")]
macro_rules! py_device_dispatch {
  ($self:expr, |$p:ident| $body:expr) => {
    if let Some(ref inner) = $self.inner_f64 {
      py_on_device_f64!($self.device, inner, |$p| $body)
    } else if let Some(ref inner) = $self.seeded_f64 {
      py_on_device_f64!($self.device, inner, |$p| $body)
    } else if let Some(ref inner) = $self.inner_f32 {
      py_on_device_f32!($self.device, inner, |$p| $body)
    } else if let Some(ref inner) = $self.seeded_f32 {
      py_on_device_f32!($self.device, inner, |$p| $body)
    } else {
      unreachable!()
    }
  };
}

/// Build exactly one process, matching both the requested precision and seed source.
#[cfg(feature = "python")]
macro_rules! py_build {
  ($dtype:expr, $seed:expr, $($device:ident,)? |$float:ident, $source:ident| $make:expr) => {{
    use stochastic_rs_core::python::Dtype;
    let mut result = Self {
      inner_f32: None,
      inner_f64: None,
      seeded_f32: None,
      seeded_f64: None,
      $($device,)?
    };
    match ($dtype.unwrap_or_default(), $seed) {
      (Dtype::F32, None) => {
        type $float = f32;
        let $source = stochastic_rs_core::simd_rng::Unseeded;
        result.inner_f32 = Some($make);
      }
      (Dtype::F64, None) => {
        type $float = f64;
        let $source = stochastic_rs_core::simd_rng::Unseeded;
        result.inner_f64 = Some($make);
      }
      (Dtype::F32, Some(seed)) => {
        type $float = f32;
        let $source = py_build!(@source seed $(, $device)?);
        result.seeded_f32 = Some($make);
      }
      (Dtype::F64, Some(seed)) => {
        type $float = f64;
        let $source = py_build!(@source seed $(, $device)?);
        result.seeded_f64 = Some($make);
      }
    }
    result
  }};
  (@source $seed:ident) => { stochastic_rs_core::simd_rng::Deterministic::new($seed) };
  (@source $seed:ident, $device:ident) => { $crate::python_device::SharedSeed::new($seed) };
}
