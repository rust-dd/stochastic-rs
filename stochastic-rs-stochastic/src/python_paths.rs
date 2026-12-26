//! A single draw owns its NumPy storage. A dense batch packs disjoint Rust paths once, then
//! transfers the contiguous allocation to NumPy. Censored event paths keep their own lengths.

use ndarray::Array;
use ndarray::Array1;
use ndarray::ArrayD;
use ndarray::Dimension;
use numpy::Element;
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::types::PyTuple;
use stochastic_rs_distributions::python::runtime_error_on_panic;

use crate::correlation::heston_stoch_corr::HestonStochCorrPaths;
use crate::interest::hjm::HjmPaths;
use crate::params::Horizon;
use crate::process::CompoundPaths;
use crate::volatility::double_heston::DoubleHestonPaths;
use crate::volatility::heston_hull_white_2f::HestonHullWhite2FPaths;
use crate::volatility::heston2d::Heston2DPaths;
use crate::volatility::multifactor_heston::MultifactorHestonPaths;

pub(crate) trait Path: Send {
  type Item: Element + Copy + Send;

  fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>>;

  fn append(self, dest: &mut Vec<Self::Item>);
}

impl<T: Element + Copy + Send, D: Dimension + Send> Path for Array<T, D> {
  type Item = T;

  fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(self.into_pyarray(py).into_any().unbind())
  }

  fn append(self, dest: &mut Vec<T>) {
    if let Some(slice) = self.as_slice() {
      dest.extend_from_slice(slice);
    } else {
      dest.extend(self);
    }
  }
}

fn tuple<T: Element>(
  py: Python<'_>,
  rows: impl ExactSizeIterator<Item = Array1<T>>,
) -> PyResult<Py<PyAny>> {
  Ok(
    PyTuple::new(py, rows.map(|row| row.into_pyarray(py)))?
      .into_any()
      .unbind(),
  )
}

impl<T: Element + Copy + Send, const N: usize> Path for [Array1<T>; N] {
  type Item = T;

  fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
    tuple(py, self.into_iter())
  }

  fn append(self, dest: &mut Vec<T>) {
    for row in self {
      row.append(dest);
    }
  }
}

macro_rules! path_fields {
  ($name:ident, $($field:ident),+) => {
    impl<T: Element + Copy + Send> Path for $name<T> {
      type Item = T;

      fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        [$(self.$field),+].into_object(py)
      }

      fn append(self, dest: &mut Vec<T>) {
        [$(self.$field),+].append(dest);
      }
    }
  };
}

path_fields!(CompoundPaths, arrivals, cumulative, jumps);
path_fields!(HjmPaths, r, p, f);
path_fields!(DoubleHestonPaths, s, v1, v2);
path_fields!(HestonStochCorrPaths, s, v, rho);
path_fields!(Heston2DPaths, x1, v1, x2, v2);
path_fields!(HestonHullWhite2FPaths, s, v, r, u, integrated_rate);

impl<T: Element + Copy + Send, const K: usize> Path for MultifactorHestonPaths<T, K> {
  type Item = T;

  fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let mut rows = Vec::with_capacity(K + 1);
    rows.push(self.s);
    rows.extend(self.v);
    tuple(py, rows.into_iter())
  }

  fn append(self, dest: &mut Vec<T>) {
    self.s.append(dest);
    self.v.append(dest);
  }
}

impl<T: Element + Copy + Send> Path for Vec<Array1<T>> {
  type Item = T;

  fn into_object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
    tuple(py, self.into_iter())
  }

  fn append(self, dest: &mut Vec<T>) {
    for row in self {
      row.append(dest);
    }
  }
}

/// A scalar result has the Python float representation for either storage precision.
pub(crate) fn scalar(value: impl Into<f64>) -> f64 {
  value.into()
}

pub(crate) fn one<P: Path>(
  py: Python<'_>,
  sample: impl FnOnce() -> P + Send,
) -> PyResult<Py<PyAny>> {
  runtime_error_on_panic(|| py.detach(sample))?.into_object(py)
}

pub(crate) fn many<P: Path>(
  py: Python<'_>,
  m: usize,
  shape: Option<&[usize]>,
  sample: impl FnOnce() -> Vec<P> + Send,
) -> PyResult<Py<PyAny>> {
  let Some(shape) = shape else {
    let paths = if m == 0 {
      Vec::new()
    } else {
      runtime_error_on_panic(|| py.detach(sample))?
    };
    let list = PyList::empty(py);
    for path in paths {
      list.append(path.into_object(py)?)?;
    }
    return Ok(list.into_any().unbind());
  };
  let batch = runtime_error_on_panic(|| {
    py.detach(|| {
      let mut dims = Vec::with_capacity(1 + shape.len());
      dims.push(m);
      dims.extend_from_slice(shape);
      let count = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("batch is too large");
      let mut data = Vec::new();
      data.try_reserve_exact(count).expect("batch is too large");
      if m > 0 {
        for path in sample() {
          path.append(&mut data);
        }
      }
      ArrayD::from_shape_vec(dims, data).expect("sample shape must match the process grid")
    })
  })?;
  batch.into_object(py)
}

pub(crate) fn events<T>(horizon: Horizon<T>) -> Option<usize> {
  match horizon {
    Horizon::Events(n) => Some(n + 1),
    Horizon::Until(_) => None,
  }
}

pub(crate) fn compound<T>(horizon: Horizon<T>) -> Option<[usize; 2]> {
  events(horizon).map(|points| [3, points])
}
