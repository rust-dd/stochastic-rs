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
#[pyo3(name = "_native", gil_used = false)]
fn stochastic_rs_python(m: &Bound<'_, PyModule>) -> PyResult<()> {
  let mut sections = Vec::new();
  macro_rules! register {
    ($module:ident) => {{
      $module::register(m)?;
      sections.push((stringify!($module), m.index()?.len()));
    }};
  }
  register!(distributions);
  register!(stochastic);
  register!(quant);
  register!(copulas);
  register!(stats);
  #[cfg(feature = "ai")]
  register!(ai);
  m.setattr("_sections", sections)?;
  m.setattr(
    "__version__",
    env!("CARGO_PKG_VERSION").replace("-rc.", "rc"),
  )?;
  Ok(())
}
