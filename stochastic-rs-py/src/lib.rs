//! Python bindings for the stochastic-rs workspace.

use pyo3::prelude::*;

#[cfg(feature = "ai")]
mod ai;
mod copulas;
mod distributions;
mod quant;
mod stats;
mod stochastic;

/// Stochastic processes, distributions, option pricing, copulas and statistical estimation.
#[pymodule]
#[pyo3(name = "stochastic_rs", gil_used = false)]
fn stochastic_rs_python(m: &Bound<'_, PyModule>) -> PyResult<()> {
  distributions::register(m)?;
  stochastic::register(m)?;
  quant::register(m)?;
  copulas::register(m)?;
  stats::register(m)?;
  #[cfg(feature = "ai")]
  ai::register(m)?;
  Ok(())
}
