#[cfg(feature = "python")]
macro_rules! py_process {
  ($shape:ident, $py_name:ident, $inner:ident, $name:literal,
    sig: ($($sig:tt)*),
    params: ($($param:ident : $pty:ty $(=> $map:path)?),* $(,)?)
  ) => {
    #[doc = concat!("Sample ", $name, " paths at the requested precision, optionally with a deterministic seed.")]
    #[doc(hidden)]
    #[pyo3::prelude::pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $py_name {
      inner_f32: Option<$inner<f32>>,
      inner_f64: Option<$inner<f64>>,
      seeded_f32: Option<$inner<f32, stochastic_rs_core::simd_rng::Deterministic>>,
      seeded_f64: Option<$inner<f64, stochastic_rs_core::simd_rng::Deterministic>>,
    }

    py_process_methods!($py_name, $shape, py_dispatch, {
      #[new]
      #[pyo3(signature = ($($sig)*))]
      fn new($($param: $pty,)* seed: Option<u64>, dtype: Option<stochastic_rs_core::python::Dtype>) -> pyo3::PyResult<Self> {
        stochastic_rs_distributions::python::value_error_on_panic(|| {
          let mut s = Self { inner_f32: None, inner_f64: None, seeded_f32: None, seeded_f64: None };
          match (seed, dtype.unwrap_or_default().as_str()) {
            (Some(sd), "f32") => { s.seeded_f32 = Some($inner::new($(py_arg!(f32, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Deterministic::new(sd))); },
            (Some(sd), _) => { s.seeded_f64 = Some($inner::new($(py_arg!(f64, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Deterministic::new(sd))); },
            (None, "f32") => { s.inner_f32 = Some($inner::new($(py_arg!(f32, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Unseeded)); },
            (None, _) => { s.inner_f64 = Some($inner::new($(py_arg!(f64, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Unseeded)); },
          }
          s
        })
      }
    });
  };

  ($shape:ident, $py_name:ident, $inner:ident, $name:literal,
    sig: ($($sig:tt)*),
    params: ($($param:ident : $pty:ty $(=> $map:path)?),* $(,)?),
    device $(, $terminal:ident)?
  ) => {
    #[doc = concat!("Sample ", $name, " paths at the requested precision, optionally with a deterministic seed.")]
    #[doc(hidden)]
    #[pyo3::prelude::pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $py_name {
      inner_f32: Option<$inner<f32>>,
      inner_f64: Option<$inner<f64>>,
      seeded_f32: Option<$inner<f32, $crate::python_device::SharedSeed>>,
      seeded_f64: Option<$inner<f64, $crate::python_device::SharedSeed>>,
      device: $crate::python_device::Device,
    }

    py_process_methods!($py_name, $shape, py_device_dispatch, {
      $(
        /// Last value of each CPU path in sample_par order, as an array of shape (m,).
        fn $terminal(&self, py: pyo3::Python<'_>, m: usize) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
          py_terminal!(self, py, m, $terminal)
        }
      )?

      #[new]
      #[pyo3(signature = ($($sig)*, device=None))]
      fn new($($param: $pty,)* seed: Option<u64>, dtype: Option<stochastic_rs_core::python::Dtype>, device: Option<&str>) -> pyo3::PyResult<Self> {
        let device = $crate::python_device::Device::parse(device, dtype.unwrap_or_default().as_str())?;
        stochastic_rs_distributions::python::value_error_on_panic(|| {
          let mut s = Self { inner_f32: None, inner_f64: None, seeded_f32: None, seeded_f64: None, device };
          match (seed, dtype.unwrap_or_default().as_str()) {
            (Some(sd), "f32") => { s.seeded_f32 = Some($inner::new($(py_arg!(f32, $param $(, $map)?),)* $crate::python_device::SharedSeed::new(sd))); },
            (Some(sd), _) => { s.seeded_f64 = Some($inner::new($(py_arg!(f64, $param $(, $map)?),)* $crate::python_device::SharedSeed::new(sd))); },
            (None, "f32") => { s.inner_f32 = Some($inner::new($(py_arg!(f32, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Unseeded)); },
            (None, _) => { s.inner_f64 = Some($inner::new($(py_arg!(f64, $param $(, $map)?),)* stochastic_rs_core::simd_rng::Unseeded)); },
          }
          s
        })
      }
    });
  };
}

macro_rules! py_process_1d {
  ($($args:tt)*) => {
    #[cfg(feature = "python")]
    py_process!(array1, $($args)*);
  };
}
macro_rules! py_process_2x1d {
  ($($args:tt)*) => {
    #[cfg(feature = "python")]
    py_process!(pair, $($args)*);
  };
}
macro_rules! py_process_2d {
  ($($args:tt)*) => {
    #[cfg(feature = "python")]
    py_process!(sheet, $($args)*);
  };
}

/// A process whose Python inputs need a typed conversion before calling its constructor.
#[cfg(feature = "python")]
macro_rules! py_typed_process {
  ($(#[$doc:meta])* $py_name:ident, $inner:ident $(<$kernel:ident>)?, $name:literal,
   sig: ($($sig:tt)*),
   params: ($($param:ident : $ty:ty),* $(,)?),
   shape: |$p:ident| $shape:expr,
   $(callbacks: [$($callback:ident),+],)?
   build: |$float:ident, $source:ident| $make:expr $(,)?
  ) => {
    $(#[$doc])*
    #[doc(hidden)]
    #[pyo3::prelude::pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $py_name {
      inner_f32: Option<$inner<f32, $($kernel<f32>,)?>>,
      inner_f64: Option<$inner<f64, $($kernel<f64>,)?>>,
      seeded_f32: Option<$inner<f32, $($kernel<f32>,)? $crate::python_device::SharedSeed>>,
      seeded_f64: Option<$inner<f64, $($kernel<f64>,)? $crate::python_device::SharedSeed>>,
      device: $crate::python_device::Device,
    }

    py_process_methods!($py_name, py_device_dispatch, |$p| $shape, {
      $(callbacks: [$($callback),+],)?
      #[new]
      #[pyo3(signature = ($($sig)*, seed=None, dtype=None, device=None))]
      fn new(
        $($param: $ty,)*
        seed: Option<u64>,
        dtype: Option<stochastic_rs_core::python::Dtype>,
        device: Option<&str>,
      ) -> pyo3::PyResult<Self> {
        stochastic_rs_distributions::python::value_error_on_panic(|| -> pyo3::PyResult<Self> {
          let device = $crate::python_device::Device::parse(device, dtype.unwrap_or_default().as_str())?;
          Ok(py_build!(dtype, seed, device, |$float, $source| $make))
        })?
      }
    });
  };
}
