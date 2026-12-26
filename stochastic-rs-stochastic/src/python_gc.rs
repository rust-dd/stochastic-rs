//! Borrow the native callback for CPython's cyclic collector. The process owns the
//! callback for its entire life and never replaces it, so there is no mutable edge to clear.

use pyo3::Py;
use pyo3::PyAny;

use crate::params::HoLeeDrift;
use crate::traits::CallableDist;
use crate::traits::FloatExt;
use crate::traits::Fn1D;
use crate::traits::Fn2D;

pub(crate) trait PythonCallback {
  fn python_callback(&self) -> Option<&Py<PyAny>>;
}

impl<T: FloatExt> PythonCallback for Fn1D<T> {
  fn python_callback(&self) -> Option<&Py<PyAny>> {
    match self {
      Self::Py(obj) => Some(obj),
      _ => None,
    }
  }
}

impl<T: FloatExt> PythonCallback for Fn2D<T> {
  fn python_callback(&self) -> Option<&Py<PyAny>> {
    match self {
      Self::Py(obj) => Some(obj),
      _ => None,
    }
  }
}

impl<T: FloatExt> PythonCallback for HoLeeDrift<T> {
  fn python_callback(&self) -> Option<&Py<PyAny>> {
    match self {
      Self::ForwardCurve(curve) => curve.python_callback(),
      Self::Constant(_) => None,
    }
  }
}

impl<T: FloatExt> PythonCallback for CallableDist<T> {
  fn python_callback(&self) -> Option<&Py<PyAny>> {
    Some(self.callable())
  }
}
