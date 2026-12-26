//! Distribution queries borrow immutable parameters. Only draws lock and advance a stream.

use std::sync::Mutex;

use ndarray::ArrayD;
use num_complex::Complex64;
use numpy::AllowTypeChange;
use numpy::Element;
use numpy::IntoPyArray;
use numpy::PyArrayLikeDyn;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::PyComplex;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;

use super::lock_stream;
use super::runtime_error_on_panic;
use crate::DistributionExt;
use crate::DistributionSampler;
use crate::Seeded;
use crate::SimdKernel;

pub(crate) type Query<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;
type Law = dyn DistributionExt + Sync;

pub(crate) trait Sampler: Send + Sync {
  fn law(&self) -> &Law;
  fn draw(&self, py: Python<'_>, rows: Option<usize>, n: usize) -> PyResult<Py<PyAny>>;
}

struct Stream<D: SimdKernel> {
  params: D,
  stream: Mutex<Seeded<D>>,
}

pub(crate) fn sampler<D>(params: D, seed: Option<u64>) -> Box<dyn Sampler>
where
  D: SimdKernel + DistributionExt,
  D::Item: Element,
{
  let stream = match seed {
    Some(seed) => params.clone().seeded(&Deterministic::new(seed)),
    None => params.clone().seeded(&Unseeded),
  };
  Box::new(Stream {
    params,
    stream: Mutex::new(stream),
  })
}

impl<D> Sampler for Stream<D>
where
  D: SimdKernel + DistributionExt,
  D::Item: Element,
{
  fn law(&self) -> &Law {
    &self.params
  }

  fn draw(&self, py: Python<'_>, rows: Option<usize>, n: usize) -> PyResult<Py<PyAny>> {
    let values = py.detach(|| {
      runtime_error_on_panic(|| {
        let mut stream = lock_stream(&self.stream);
        match rows {
          Some(m) => stream.sample_matrix(m, n).into_dyn(),
          None => stream.sample_n(n).into_dyn(),
        }
      })
    })?;
    Ok(values.into_pyarray(py).into_any().unbind())
  }
}

fn required<T>(name: &str, result: Option<T>) -> PyResult<T> {
  result.ok_or_else(|| {
    PyNotImplementedError::new_err(format!("{name} is unavailable for this distribution"))
  })
}

pub(crate) fn moment(
  py: Python<'_>,
  law: &Law,
  name: &str,
  f: fn(&Law) -> Option<f64>,
) -> PyResult<f64> {
  required(name, py.detach(|| runtime_error_on_panic(|| f(law)))?)
}

pub(crate) fn evaluate<T: Element + Send>(
  py: Python<'_>,
  law: &Law,
  x: Query<'_>,
  name: &str,
  f: fn(&Law, f64) -> Option<T>,
  scalar: fn(Python<'_>, T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
  let view = x.as_array();
  if view.ndim() == 0 {
    let value = view[[]];
    let answer = py.detach(|| runtime_error_on_panic(|| f(law, value)))?;
    return scalar(py, required(name, answer)?);
  }
  let points = view.to_owned();
  let shape = points.raw_dim();
  let answers = py.detach(|| {
    runtime_error_on_panic(|| {
      if points.is_empty() {
        f(law, 0.5)?;
      }
      points
        .iter()
        .map(|&v| f(law, v))
        .collect::<Option<Vec<_>>>()
    })
  })?;
  let values = ArrayD::from_shape_vec(shape, required(name, answers)?)
    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
  Ok(values.into_pyarray(py).into_any().unbind())
}

pub(crate) fn real(py: Python<'_>, value: f64) -> PyResult<Py<PyAny>> {
  value.into_py_any(py)
}

pub(crate) fn complex(py: Python<'_>, value: Complex64) -> PyResult<Py<PyAny>> {
  Ok(
    PyComplex::from_doubles(py, value.re, value.im)
      .into_any()
      .unbind(),
  )
}
