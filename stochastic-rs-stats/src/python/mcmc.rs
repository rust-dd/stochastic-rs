use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;

use super::stats_error;

/// The samples, their log targets and the acceptance rate.
type Chain<'py> = (
  pyo3::Bound<'py, numpy::PyArray2<f64>>,
  pyo3::Bound<'py, numpy::PyArray1<f64>>,
  f64,
);

/// Random-walk Metropolis–Hastings on a Python `log_target(numpy.ndarray) -> float`, which may
/// return `-inf` for a hard constraint; every step calls back under the GIL, single-threaded.
#[pyfunction]
#[pyo3(signature = (initial, log_target, proposal_scale, n_samples, burn_in=1000, seed=42))]
pub fn random_walk_metropolis<'py>(
  py: Python<'py>,
  initial: super::Series<'py>,
  log_target: pyo3::Py<pyo3::PyAny>,
  proposal_scale: super::Series<'py>,
  n_samples: usize,
  burn_in: usize,
  seed: u64,
) -> PyResult<Chain<'py>> {
  use ndarray::ArrayView1;
  use numpy::IntoPyArray;
  let init_arr = initial.as_array().to_owned();
  let scale_arr = proposal_scale.as_array().to_owned();
  if !log_target.bind(py).is_callable() {
    return Err(pyo3::exceptions::PyTypeError::new_err(
      "log_target must be callable",
    ));
  }
  let target_fn = |theta: ArrayView1<f64>| -> f64 {
    Python::attach(|py| {
      let state = theta.to_owned().into_pyarray(py);
      log_target
        .call1(py, (state,))
        .and_then(|v| v.extract(py))
        .unwrap_or_else(|err| std::panic::resume_unwind(Box::new(err)))
    })
  };
  let res = super::compute(py, || {
    crate::filtering::mcmc::random_walk_metropolis(
      init_arr.view(),
      target_fn,
      scale_arr.view(),
      n_samples,
      burn_in,
      &Deterministic::new(seed),
    )
    .map_err(stats_error)
  })?;
  Ok((
    res.samples.into_pyarray(py),
    res.log_targets.into_pyarray(py),
    res.acceptance_rate,
  ))
}
