//! Python specifications preserve each kernel's exact boundary weights in the Volterra lift.

use ndarray::Array1;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::rough::RlKernel;
use crate::traits::FloatExt;
use crate::volterra::ExponentialKernel;
use crate::volterra::GammaKernel;
use crate::volterra::SumOfExponentials;
use crate::volterra::VolterraKernel;

#[derive(Clone, Debug)]
pub(crate) enum Kernel<T: FloatExt> {
  Exponential(ExponentialKernel<T>),
  Fractional(RlKernel<T>),
  Gamma(GammaKernel<T>),
  Sum(SumOfExponentials<T>),
}

impl<T: FloatExt> Kernel<T> {
  pub(crate) fn parse(spec: &Bound<'_, PyTuple>) -> PyResult<Self> {
    let get = |i| -> PyResult<T> { Ok(T::from_f64_fast(spec.get_item(i)?.extract()?)) };
    match (
      spec.len(),
      spec
        .get_item(0)
        .and_then(|v| v.extract::<String>())
        .as_deref(),
    ) {
      (3, Ok("exponential")) => Ok(Self::Exponential(ExponentialKernel::new(get(1)?, get(2)?))),
      (3, Ok("fractional")) => Ok(Self::Fractional(RlKernel::new(
        get(1)?,
        spec.get_item(2)?.extract()?,
      ))),
      (4, Ok("gamma")) => Ok(Self::Gamma(GammaKernel::new(
        get(1)?,
        get(2)?,
        spec.get_item(3)?.extract()?,
      ))),
      (3, Ok("sum")) => {
        let row = |i| -> PyResult<Array1<T>> {
          let values = spec.get_item(i)?.extract::<Vec<f64>>()?;
          Ok(Array1::from_iter(values.into_iter().map(T::from_f64_fast)))
        };
        Ok(Self::Sum(SumOfExponentials::new(row(1)?, row(2)?)))
      }
      _ => Err(pyo3::exceptions::PyValueError::new_err(
        "kernel must be ('exponential', beta, c), ('fractional', hurst, degree), ('gamma', hurst, lambda_, degree) or ('sum', nodes, weights)",
      )),
    }
  }
}

macro_rules! kernel {
  ($self:expr, $method:ident $(, $arg:ident)?) => {
    match $self {
      Self::Exponential(k) => k.$method($($arg)?),
      Self::Fractional(k) => k.$method($($arg)?),
      Self::Gamma(k) => k.$method($($arg)?),
      Self::Sum(k) => k.$method($($arg)?),
    }
  };
}

impl<T: FloatExt> VolterraKernel<T> for Kernel<T> {
  fn nodes(&self) -> &Array1<T> {
    kernel!(self, nodes)
  }

  fn weights(&self) -> &Array1<T> {
    kernel!(self, weights)
  }

  fn evaluate(&self, t: T) -> T {
    kernel!(self, evaluate, t)
  }

  fn integral_from_zero(&self, dt: T) -> T {
    kernel!(self, integral_from_zero, dt)
  }
}
