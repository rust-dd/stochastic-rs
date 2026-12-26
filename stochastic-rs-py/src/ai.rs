use pyo3::prelude::*;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
  use stochastic_rs_ai::python;

  m.add_class::<python::PyHestonNn>()?;
  m.add_class::<python::PyOneFactorNn>()?;
  m.add_class::<python::PyRBergomiNn>()?;
  m.add_class::<python::PySurrogateCalibrationResult>()?;
  m.add_function(pyo3::wrap_pyfunction!(python::calibrate_surrogate, m)?)?;
  Ok(())
}
