//! Conversion shims for the PyO3 wrapper macros: `IntoF32` / `IntoF64` let one macro body hand
//! `f64`, `Option<f64>` or `Vec<f64>` from Python to an `f32` or `f64` sampler.

use ndarray::Array1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Precision selected at the Python boundary, before constructing a sampler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dtype {
  /// Single precision.
  F32,
  /// Double precision, also used when dtype is omitted.
  #[default]
  F64,
}

impl Dtype {
  /// Canonical precision used by the device dispatcher.
  pub fn as_str(self) -> &'static str {
    match self {
      Self::F32 => "f32",
      Self::F64 => "f64",
    }
  }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Dtype {
  type Error = PyErr;

  fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    if let Ok(name) = value.extract::<String>() {
      match name.as_str() {
        "float32" | "f32" => return Ok(Self::F32),
        "float64" | "f64" => return Ok(Self::F64),
        _ => {}
      }
    } else {
      let np = value.py().import("numpy")?;
      let dtype = np.getattr("dtype")?;
      let kind = if value.is_instance(&dtype)? {
        value.getattr("type")?
      } else {
        value.to_owned()
      };
      if kind.is(&np.getattr("float32")?) {
        return Ok(Self::F32);
      }
      if kind.is(&np.getattr("float64")?) {
        return Ok(Self::F64);
      }
    }
    Err(PyValueError::new_err(
      "dtype must be f32, float32, f64, float64 or the matching NumPy type",
    ))
  }
}

pub trait IntoF32 {
  type Target;
  fn into_f32(self) -> Self::Target;
}

pub trait IntoF64 {
  type Target;
  fn into_f64(self) -> Self::Target;
}

impl IntoF32 for f64 {
  type Target = f32;
  fn into_f32(self) -> f32 {
    self as f32
  }
}

impl IntoF64 for f64 {
  type Target = f64;
  fn into_f64(self) -> f64 {
    self
  }
}

impl IntoF32 for Option<f64> {
  type Target = Option<f32>;
  fn into_f32(self) -> Option<f32> {
    self.map(|v| v as f32)
  }
}

impl IntoF64 for Option<f64> {
  type Target = Option<f64>;
  fn into_f64(self) -> Option<f64> {
    self
  }
}

impl IntoF32 for usize {
  type Target = usize;
  fn into_f32(self) -> usize {
    self
  }
}

impl IntoF64 for usize {
  type Target = usize;
  fn into_f64(self) -> usize {
    self
  }
}

impl IntoF32 for Option<usize> {
  type Target = Option<usize>;
  fn into_f32(self) -> Option<usize> {
    self
  }
}

impl IntoF64 for Option<usize> {
  type Target = Option<usize>;
  fn into_f64(self) -> Option<usize> {
    self
  }
}

impl IntoF32 for Option<bool> {
  type Target = Option<bool>;
  fn into_f32(self) -> Option<bool> {
    self
  }
}

impl IntoF64 for Option<bool> {
  type Target = Option<bool>;
  fn into_f64(self) -> Option<bool> {
    self
  }
}

impl IntoF32 for Vec<f64> {
  type Target = Array1<f32>;
  fn into_f32(self) -> Array1<f32> {
    Array1::from_vec(self).mapv(|v| v as f32)
  }
}

impl IntoF64 for Vec<f64> {
  type Target = Array1<f64>;
  fn into_f64(self) -> Array1<f64> {
    Array1::from_vec(self)
  }
}

impl IntoF32 for Option<Vec<f64>> {
  type Target = Option<Array1<f32>>;
  fn into_f32(self) -> Option<Array1<f32>> {
    self.map(|v| Array1::from_vec(v).mapv(|x| x as f32))
  }
}

impl IntoF64 for Option<Vec<f64>> {
  type Target = Option<Array1<f64>>;
  fn into_f64(self) -> Option<Array1<f64>> {
    self.map(Array1::from_vec)
  }
}

impl IntoF32 for u32 {
  type Target = u32;
  fn into_f32(self) -> u32 {
    self
  }
}

impl IntoF64 for u32 {
  type Target = u32;
  fn into_f64(self) -> u32 {
    self
  }
}

impl IntoF32 for String {
  type Target = String;
  fn into_f32(self) -> String {
    self
  }
}

impl IntoF64 for String {
  type Target = String;
  fn into_f64(self) -> String {
    self
  }
}
