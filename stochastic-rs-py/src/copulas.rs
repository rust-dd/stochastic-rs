use pyo3::prelude::*;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
  use stochastic_rs_copulas::python;

  m.add_class::<python::PyAmh>()?;
  m.add_class::<python::PyBb1>()?;
  m.add_class::<python::PyBb7>()?;
  m.add_class::<python::PyCVine>()?;
  m.add_class::<python::PyClayton>()?;
  m.add_class::<python::PyDVine>()?;
  m.add_class::<python::PyEmpiricalCopula2D>()?;
  m.add_class::<python::PyFgm>()?;
  m.add_class::<python::PyFrank>()?;
  m.add_class::<python::PyGalambos>()?;
  m.add_class::<python::PyGaussianCopula>()?;
  m.add_class::<python::PyGaussianMultivariate>()?;
  m.add_class::<python::PyGumbel>()?;
  m.add_class::<python::PyHuslerReiss>()?;
  m.add_class::<python::PyIndependence>()?;
  m.add_class::<python::PyJoe>()?;
  m.add_class::<python::PyMarshallOlkin>()?;
  m.add_class::<python::PyNacNode>()?;
  m.add_class::<python::PyNestedArchimedean>()?;
  m.add_class::<python::PyPlackett>()?;
  m.add_class::<python::PyRVine>()?;
  m.add_class::<python::PyTCopula>()?;
  m.add_class::<python::PyTMultivariate>()?;
  m.add_function(pyo3::wrap_pyfunction!(python::copula_gof, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::corr_to_tau, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::fit_vine, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::kendall_tau_matrix, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::pseudo_observations, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    python::tau_matrix_to_corr_matrix,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::tau_to_corr, m)?)?;
  Ok(())
}
