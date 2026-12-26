//! Broadcast the market inputs before running the native pricing loop without the interpreter.

use ndarray::ArrayD;
use ndarray::IxDyn;
use ndarray::arr0;
use numpy::AllowTypeChange;
use numpy::IntoPyArray;
use numpy::PyArrayLikeDyn;
use pyo3::Borrowed;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyMemoryError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::parse_option_type;
use crate::OptionType;

pub(super) fn detached<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> PyResult<T> {
  py.detach(|| stochastic_rs_distributions::python::value_error_on_panic(f))
}

pub(super) struct Input(ArrayD<f64>);

impl Input {
  pub(super) fn constant(x: f64) -> Self {
    Self(arr0(x).into_dyn())
  }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Input {
  type Error = PyErr;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    if obj.is_instance_of::<pyo3::types::PyFloat>() || obj.is_instance_of::<pyo3::types::PyInt>() {
      return Ok(Self::constant(obj.extract()?));
    }
    let data = obj.extract::<PyArrayLikeDyn<'_, f64, AllowTypeChange>>()?;
    Ok(Self(data.as_array().to_owned()))
  }
}

pub(super) struct Sides(ArrayD<OptionType>);

impl Sides {
  pub(super) fn call() -> Self {
    Self(arr0(OptionType::Call).into_dyn())
  }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Sides {
  type Error = PyErr;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    if let Ok(single) = obj.extract::<&str>() {
      return Ok(Self(arr0(parse_option_type(single)?).into_dyn()));
    }
    let arr = obj.py().import("numpy")?.call_method1("asarray", (obj,))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    let sides: Vec<String> = arr
      .call_method0("ravel")?
      .call_method0("tolist")?
      .extract()?;
    let values = sides
      .iter()
      .map(|s| parse_option_type(s))
      .collect::<PyResult<_>>()?;
    ArrayD::from_shape_vec(IxDyn(&shape), values)
      .map(Self)
      .map_err(|e| PyValueError::new_err(e.to_string()))
  }
}

fn common_shape<'a>(shapes: impl Iterator<Item = &'a [usize]>) -> PyResult<Vec<usize>> {
  let mut result = Vec::new();
  for shape in shapes {
    result.resize(result.len().max(shape.len()), 1);
    for (out, &n) in result.iter_mut().zip(shape.iter().rev()) {
      if *out == 1 {
        *out = n;
      } else if n != 1 && n != *out {
        return Err(PyValueError::new_err(
          "price arguments cannot be broadcast together",
        ));
      }
    }
  }
  result.reverse();
  Ok(result)
}

pub(super) fn broadcast<T: Send>(
  py: Python<'_>,
  values: [Input; 5],
  side: Sides,
  f: impl Fn(f64, f64, f64, f64, f64, OptionType) -> T + Send,
) -> PyResult<ArrayD<T>> {
  let shape = common_shape(values.iter().map(|v| v.0.shape()).chain([side.0.shape()]))?;
  let n = shape
    .iter()
    .try_fold(1usize, |n, &axis| n.checked_mul(axis))
    .ok_or_else(|| PyMemoryError::new_err("price grid exceeds the platform limit"))?;
  detached(py, move || {
    let mut output = Vec::new();
    output
      .try_reserve_exact(n)
      .map_err(|_| PyMemoryError::new_err("cannot allocate the price grid"))?;
    let [a, b, c, d, e] = values
      .each_ref()
      .map(|v| v.0.broadcast(IxDyn(&shape)).expect("checked shape"));
    let side = side.0.broadcast(IxDyn(&shape)).expect("checked shape");
    for (((((&a, &b), &c), &d), &e), &side) in a.iter().zip(&b).zip(&c).zip(&d).zip(&e).zip(&side) {
      output.push(f(a, b, c, d, e, side));
    }
    ArrayD::from_shape_vec(IxDyn(&shape), output).map_err(|e| PyValueError::new_err(e.to_string()))
  })?
}

pub(super) fn prices(
  py: Python<'_>,
  values: [Input; 5],
  side: Sides,
  f: impl Fn(f64, f64, f64, f64, f64, OptionType) -> f64 + Send,
) -> PyResult<Py<PyAny>> {
  let results = broadcast(py, values, side, f)?;
  if results.ndim() == 0 {
    results[IxDyn(&[])].into_py_any(py)
  } else {
    Ok(results.into_pyarray(py).into_any().unbind())
  }
}

macro_rules! model_methods {
  ($class:ident, { $($item:item)* }) => {
    #[pymethods]
    impl $class {
      $($item)*

      /// Price a call or put. Scalars return a float, arrays follow NumPy broadcasting.
      #[pyo3(signature = (s, k, r, q, tau, option_type=super::query::Sides::call()),
             text_signature = "($self, s, k, r, q, tau, option_type='call')")]
      fn price(&self, py: Python<'_>,
        s: super::query::Input, k: super::query::Input, r: super::query::Input,
        q: super::query::Input, tau: super::query::Input, option_type: super::query::Sides,
      ) -> PyResult<Py<PyAny>> {
        super::query::prices(py, [s, k, r, q, tau], option_type, |s, k, r, q, tau, side| {
          crate::traits::ModelPricer::price_option(&self.inner, s, k, r, q, tau, side)
        })
      }

      /// Call and put at the same market point.
      fn call_put(&self, py: Python<'_>, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<(f64, f64)> {
        super::query::detached(py, || {
          use crate::traits::ModelPricer;
          (self.inner.price_call(s, k, r, q, tau), self.inner.price_put(s, k, r, q, tau))
        })
      }

      /// Call at a single market point.
      fn price_call(&self, py: Python<'_>, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
        super::query::detached(py, || crate::traits::ModelPricer::price_call(&self.inner, s, k, r, q, tau))
      }

      /// Put at a single market point.
      fn price_put(&self, py: Python<'_>, s: f64, k: f64, r: f64, q: f64, tau: f64) -> PyResult<f64> {
        super::query::detached(py, || crate::traits::ModelPricer::price_put(&self.inner, s, k, r, q, tau))
      }
    }
  };
}
pub(super) use model_methods;
