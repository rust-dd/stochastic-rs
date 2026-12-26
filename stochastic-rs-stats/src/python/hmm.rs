use pyo3::prelude::*;

use super::stats_error;

#[pyclass(name = "GaussianHmm", module = "stochastic_rs", dict)]
pub struct PyGaussianHmm {
  inner: crate::econometrics::hmm::GaussianHmm,
}

#[pymethods]
impl PyGaussianHmm {
  /// Construct a Gaussian-emission HMM with `K` hidden states.
  #[new]
  fn new<'py>(
    py: Python<'py>,
    initial: super::Series<'py>,
    transitions: super::Matrix<'py>,
    means: super::Series<'py>,
    stds: super::Series<'py>,
  ) -> pyo3::PyResult<Self> {
    let initial = initial.as_array().to_owned();
    let transitions = transitions.as_array().to_owned();
    let means = means.as_array().to_owned();
    let stds = stds.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::econometrics::hmm::GaussianHmm::new(initial, transitions, means, stds),
      })
    })
  }

  fn n_states(&self) -> usize {
    self.inner.n_states()
  }

  fn log_likelihood<'py>(
    &self,
    py: Python<'py>,
    observations: super::Series<'py>,
  ) -> PyResult<f64> {
    let observations = observations.as_array().to_owned();
    super::compute(py, || Ok(self.inner.log_likelihood(observations.view())))
  }

  fn viterbi<'py>(
    &self,
    py: Python<'py>,
    observations: super::Series<'py>,
  ) -> PyResult<pyo3::Bound<'py, numpy::PyArray1<usize>>> {
    let observations = observations.as_array().to_owned();
    use numpy::IntoPyArray;
    let path = super::compute(py, || {
      self.inner.viterbi(observations.view()).map_err(stats_error)
    })?;
    Ok(path.into_pyarray(py))
  }

  /// Train via Baum-Welch EM and return `(iterations, log_likelihood, converged)`.
  fn baum_welch<'py>(
    &mut self,
    py: Python<'py>,
    observations: super::Series<'py>,
    max_iter: usize,
    tol: f64,
  ) -> PyResult<(usize, f64, bool)> {
    let observations = observations.as_array().to_owned();
    super::compute(py, || {
      let fit = self
        .inner
        .baum_welch(observations.view(), max_iter, tol)
        .map_err(stats_error)?;
      Ok((fit.iterations, fit.log_likelihood, fit.converged))
    })
  }
}
