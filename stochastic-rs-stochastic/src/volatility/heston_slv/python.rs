use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::traits::Grid2D;

/// The leverage from Python: a callable `L(t, s)`, run under the GIL at every step, or a
/// `(spots, times, values)` triple or an object with those attributes, interpolated in Rust.
fn leverage_from_py<T: FloatExt>(obj: &Bound<'_, PyAny>) -> PyResult<Fn2D<T>> {
  if obj.is_callable() {
    return Ok(Fn2D::Py(obj.clone().unbind()));
  }
  type Triple<'py> = (
    numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
    numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
    numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
  );
  let (spots, times, values) = if obj.is_instance_of::<PyTuple>() {
    obj.extract::<Triple<'_>>().map_err(|e| {
      PyValueError::new_err(format!(
        "leverage: a (spots, times, values) triple must hold float64 arrays of one, one and two \
         dimensions: {e}"
      ))
    })?
  } else if obj.hasattr("spots")? && obj.hasattr("times")? && obj.hasattr("values")? {
    (
      obj.getattr("spots")?.extract()?,
      obj.getattr("times")?.extract()?,
      obj.getattr("values")?.extract()?,
    )
  } else {
    return Err(PyTypeError::new_err(
      "leverage must be a callable L(t, s), a (spots, times, values) triple of arrays, or an \
       object with spots, times and values attributes such as LeverageSurface",
    ));
  };
  let spots = spots.as_array().mapv(T::from_f64_fast);
  let times = times.as_array().mapv(T::from_f64_fast);
  let values = values.as_array().mapv(T::from_f64_fast);
  if spots.is_empty() || times.is_empty() {
    return Err(PyValueError::new_err(
      "leverage: spots and times must not be empty",
    ));
  }
  if spots
    .iter()
    .chain(times.iter())
    .chain(values.iter())
    .any(|x| !x.is_finite())
  {
    return Err(PyValueError::new_err(
      "leverage: spots, times and values must be finite",
    ));
  }
  if spots.windows(2).into_iter().any(|w| w[0] >= w[1])
    || times.windows(2).into_iter().any(|w| w[0] >= w[1])
  {
    return Err(PyValueError::new_err(
      "leverage: spots and times must be strictly ascending",
    ));
  }
  if values.dim() != (times.len(), spots.len()) {
    return Err(PyValueError::new_err(format!(
      "leverage: values must have shape (times, spots) = ({}, {}), got {:?}",
      times.len(),
      spots.len(),
      values.dim()
    )));
  }
  Ok(Fn2D::Grid(Grid2D::new(times, spots, values)))
}

/// Sample HestonSlv paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyclass(name = "HestonSlv", module = "stochastic_rs", dict)]
pub struct PyHestonSlv {
  inner_f32: Option<HestonSlv<f32>>,
  inner_f64: Option<HestonSlv<f64>>,
  seeded_f32: Option<HestonSlv<f32, Deterministic>>,
  seeded_f64: Option<HestonSlv<f64, Deterministic>>,
}

py_process_methods!(PyHestonSlv, pair, py_dispatch, {
  callbacks: [leverage],
  /// `leverage` is `L(t, s)`: a callable, a `(spots, times, values)` triple of arrays, or an
  /// object with those attributes such as a `LeverageSurface`; `eta` scales the vol-of-vol.
  /// Euler variance boundary. Choose "full_truncation" (default), "absorption" or "reflect".
  #[new]
  #[pyo3(signature = (kappa, theta, sigma, rho, mu, eta, leverage, n, s0, v0, t=None, seed=None, dtype=None, *, boundary=None))]
  fn new(
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    mu: f64,
    eta: f64,
    leverage: &Bound<'_, PyAny>,
    n: usize,
    s0: f64,
    v0: f64,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      if n < 2 {
        return Err(PyValueError::new_err("n must be at least 2"));
      }
      if !(0.0..=1.0).contains(&eta) {
        return Err(PyValueError::new_err("eta must lie in [0, 1]"));
      }
      if !(-1.0..=1.0).contains(&rho) {
        return Err(PyValueError::new_err("rho must lie in [-1, 1]"));
      }
      if [kappa, theta, sigma]
        .iter()
        .any(|p| !(p.is_finite() && *p >= 0.0))
      {
        return Err(PyValueError::new_err(
          "kappa, theta and sigma must be finite and non-negative",
        ));
      }
      if !mu.is_finite() {
        return Err(PyValueError::new_err("mu must be finite"));
      }
      if !(s0.is_finite() && s0 > 0.0) || !(v0.is_finite() && v0 >= 0.0) {
        return Err(PyValueError::new_err(
          "s0 must be finite and positive, v0 finite and non-negative",
        ));
      }
      if t.is_some_and(|t| !(t.is_finite() && t > 0.0)) {
        return Err(PyValueError::new_err("t must be finite and positive"));
      }

      let boundary = crate::python_params::boundary(boundary);
      Ok(py_build!(dtype, seed, |F, src| HestonSlv::new(
        s0 as F,
        v0 as F,
        kappa as F,
        theta as F,
        sigma as F,
        rho as F,
        mu as F,
        eta as F,
        leverage_from_py::<F>(leverage)?,
        n,
        t.map(|x| x as F),
        src,
      )
      .with_boundary(boundary)))
    })?
  }

  /// Leverage at (t, s), using the sampler's interpolation or callback.
  fn leverage(&self, py: Python<'_>, t: f64, s: f64) -> PyResult<f64> {
    stochastic_rs_distributions::python::runtime_error_on_panic(|| {
      py.detach(|| {
        py_dispatch!(self, |p| crate::python_paths::scalar(
          p.leverage.call(t as _, s as _)
        ))
      })
    })
  }
});
