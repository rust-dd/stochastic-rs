use super::*;

/// `scheme` is `"euler"` (default) or `"qe"`, Andersen's (2008) quadratic-exponential variance
/// step.
/// Sample Heston paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Heston", module = "stochastic_rs", dict)]
pub struct PyHeston {
  inner_f32: Option<Heston<f32>>,
  inner_f64: Option<Heston<f64>>,
  seeded_f32: Option<Heston<f32, Euler, crate::python_device::SharedSeed>>,
  seeded_f64: Option<Heston<f64, Euler, crate::python_device::SharedSeed>>,
  /// The device the class samples on, chosen at construction.
  device: crate::python_device::Device,
  qe: Option<PyHestonQe>,
}

/// The [`AndersenQe`] twins of [`PyHeston`]'s slots, named for the dispatch macros.
struct PyHestonQe {
  inner_f32: Option<Heston<f32, AndersenQe>>,
  inner_f64: Option<Heston<f64, AndersenQe>>,
  seeded_f32: Option<Heston<f32, AndersenQe, crate::python_device::SharedSeed>>,
  seeded_f64: Option<Heston<f64, AndersenQe, crate::python_device::SharedSeed>>,
  device: crate::python_device::Device,
}

macro_rules! py_heston_dispatch {
  ($self:expr, |$p:ident| $body:expr) => {
    match &$self.qe {
      Some(qe) => py_device_dispatch!(qe, |$p| $body),
      None => py_device_dispatch!($self, |$p| $body),
    }
  };
}

py_process_methods!(PyHeston, pair, py_heston_dispatch, {
  /// Last spot of each CPU path in sample_par order, as an array of shape (m,).
  fn sample_terminal_spot(
    &self,
    py: pyo3::Python<'_>,
    m: usize,
  ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
    match &self.qe {
      Some(qe) => py_terminal!(qe, py, m, sample_terminal_spot),
      None => py_terminal!(self, py, m, sample_terminal_spot),
    }
  }

  #[new]
  #[pyo3(signature = (kappa, theta, sigma, rho, mu, n, s0, v0, t=None, pow=None, boundary=None, seed=None, dtype=None, device=None, scheme="euler"))]
  fn new(
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    mu: f64,
    n: usize,
    s0: f64,
    v0: f64,
    t: Option<f64>,
    pow: Option<&str>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
    device: Option<&str>,
    scheme: &str,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> pyo3::PyResult<Self> {
      let device = crate::python_device::Device::parse(device, dtype.unwrap_or_default().as_str())?;
      let boundary = crate::python_params::boundary(boundary);
      let hp = match pow.unwrap_or("sqrt").to_ascii_lowercase().as_str() {
        "sqrt" => HestonPow::Sqrt,
        "three_halves" | "3/2" => HestonPow::ThreeHalves,
        other => {
          return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "pow must be 'sqrt' or '3/2', got '{other}'"
          )));
        }
      };
      let qe = match scheme.to_ascii_lowercase().as_str() {
        "euler" => false,
        "qe" => true,
        other => {
          return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "scheme must be 'euler' or 'qe', got '{other}'"
          )));
        }
      };
      let mut s = Self {
        inner_f32: None,
        inner_f64: None,
        seeded_f32: None,
        seeded_f64: None,
        device,
        qe: None,
      };
      match (seed, dtype.unwrap_or_default().as_str()) {
        (Some(sd), "f32") => {
          s.seeded_f32 = Some(Heston::new(
            s0 as f32,
            v0 as f32,
            kappa as f32,
            theta as f32,
            sigma as f32,
            rho as f32,
            mu as f32,
            n,
            t.map(|v| v as f32),
            hp,
            boundary,
            crate::python_device::SharedSeed::new(sd),
          ));
        }
        (Some(sd), _) => {
          s.seeded_f64 = Some(Heston::new(
            s0,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            mu,
            n,
            t,
            hp,
            boundary,
            crate::python_device::SharedSeed::new(sd),
          ));
        }
        (None, "f32") => {
          s.inner_f32 = Some(Heston::new(
            s0 as f32,
            v0 as f32,
            kappa as f32,
            theta as f32,
            sigma as f32,
            rho as f32,
            mu as f32,
            n,
            t.map(|v| v as f32),
            hp,
            boundary,
            Unseeded,
          ));
        }
        (None, _) => {
          s.inner_f64 = Some(Heston::new(
            s0, v0, kappa, theta, sigma, rho, mu, n, t, hp, boundary, Unseeded,
          ));
        }
      }
      if qe {
        s.qe = Some(PyHestonQe {
          inner_f32: s.inner_f32.take().map(Heston::qe),
          inner_f64: s.inner_f64.take().map(Heston::qe),
          seeded_f32: s.seeded_f32.take().map(Heston::qe),
          seeded_f64: s.seeded_f64.take().map(Heston::qe),
          device: s.device,
        });
      }
      Ok(s)
    })?
  }
});
