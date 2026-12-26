use super::*;

/// `theta_r` is a Python callable of time, `rho` a `4 × 4` array in the order `(x, v, r, u)`,
/// `scheme` `"euler"` (default) or `"qe"`, Andersen's (2008) quadratic-exponential variance step.
/// Sample HestonHullWhite2F paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "HestonHullWhite2F", module = "stochastic_rs", dict)]
pub struct PyHestonHullWhite2F {
  inner_f32: Option<HestonHullWhite2F<f32>>,
  inner_f64: Option<HestonHullWhite2F<f64>>,
  seeded_f32: Option<HestonHullWhite2F<f32, Euler, crate::python_device::SharedSeed>>,
  seeded_f64: Option<HestonHullWhite2F<f64, Euler, crate::python_device::SharedSeed>>,
  /// The device the class samples on, chosen at construction.
  device: crate::python_device::Device,
  qe: Option<PyHestonHullWhite2FQe>,
}

/// The [`AndersenQe`] twins of [`PyHestonHullWhite2F`]'s slots, named for the dispatch macro.
struct PyHestonHullWhite2FQe {
  inner_f32: Option<HestonHullWhite2F<f32, AndersenQe>>,
  inner_f64: Option<HestonHullWhite2F<f64, AndersenQe>>,
  seeded_f32: Option<HestonHullWhite2F<f32, AndersenQe, crate::python_device::SharedSeed>>,
  seeded_f64: Option<HestonHullWhite2F<f64, AndersenQe, crate::python_device::SharedSeed>>,
  device: crate::python_device::Device,
}

macro_rules! py_hybrid_dispatch {
  ($self:expr, |$p:ident| $body:expr) => {
    match &$self.qe {
      Some(qe) => py_device_dispatch!(qe, |$p| $body),
      None => py_device_dispatch!($self, |$p| $body),
    }
  };
}

fn build<T: FloatExt, S: SeedExt>(
  args: &Args,
  theta_r: pyo3::Py<pyo3::PyAny>,
  seed: S,
) -> HestonHullWhite2F<T, Euler, S> {
  let f = |x: f64| T::from_f64_fast(x);
  HestonHullWhite2F::new(
    f(args.s0),
    f(args.v0),
    f(args.kappa),
    f(args.theta),
    f(args.sigma),
    Fn1D::Py(theta_r),
    f(args.a),
    f(args.sigma1),
    f(args.sigma2),
    f(args.b),
    args.rho.mapv(f),
    args.r0.map(f),
    args.n,
    args.t.map(f),
    seed,
  )
  .with_boundary(args.boundary)
}

/// The scalar arguments of the constructor, carried once for both widths.
struct Args {
  kappa: f64,
  theta: f64,
  sigma: f64,
  a: f64,
  sigma1: f64,
  sigma2: f64,
  b: f64,
  rho: Array2<f64>,
  n: usize,
  s0: f64,
  v0: f64,
  r0: Option<f64>,
  t: Option<f64>,
  boundary: VarianceBoundary,
}

py_process_methods!(
  PyHestonHullWhite2F,
  py_hybrid_dispatch,
  |p| Some(&[5, p.n][..]),
  {
    fn __traverse__(
      &self,
      visit: pyo3::class::gc::PyVisit<'_>,
    ) -> Result<(), pyo3::class::gc::PyTraverseError> {
      use crate::python_gc::PythonCallback;
      match &self.qe {
        Some(qe) => py_dispatch!(qe, |p| visit.call(p.theta_r.python_callback())),
        None => py_dispatch!(self, |p| visit.call(p.theta_r.python_callback())),
      }
    }

    /// Euler variance boundary. Choose "full_truncation" (default), "absorption" or "reflect".
    #[new]
    #[pyo3(signature = (kappa, theta, sigma, theta_r, a, sigma1, sigma2, b, rho, n, s0, v0, r0=None, t=None, seed=None, dtype=None, device=None, scheme="euler", *, boundary=None))]
    fn new(
      kappa: f64,
      theta: f64,
      sigma: f64,
      theta_r: crate::python_params::Callable,
      a: f64,
      sigma1: f64,
      sigma2: f64,
      b: f64,
      rho: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
      n: usize,
      s0: f64,
      v0: f64,
      r0: Option<f64>,
      t: Option<f64>,
      seed: Option<u64>,
      dtype: Option<stochastic_rs_core::python::Dtype>,
      device: Option<&str>,
      scheme: &str,
      boundary: Option<crate::python_params::PyVarianceBoundary>,
    ) -> pyo3::PyResult<Self> {
      let theta_r = theta_r.0;
      let args = Args {
        kappa,
        theta,
        sigma,
        a,
        sigma1,
        sigma2,
        b,
        rho: rho.as_array().to_owned(),
        n,
        s0,
        v0,
        r0,
        t,
        boundary: crate::python_params::boundary(boundary),
      };
      stochastic_rs_distributions::python::value_error_on_panic(|| -> pyo3::PyResult<Self> {
        let qe = match scheme.to_ascii_lowercase().as_str() {
          "euler" => false,
          "qe" => true,
          other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
              "scheme must be 'euler' or 'qe', got '{other}'"
            )));
          }
        };
        if qe && boundary.is_some() {
          return Err(pyo3::exceptions::PyValueError::new_err(
            "boundary applies only to the Euler scheme",
          ));
        }
        let dtype = dtype.unwrap_or_default().as_str();

        let device = crate::python_device::Device::parse(device, dtype)?;
        let mut s = Self {
          inner_f32: None,
          inner_f64: None,
          seeded_f32: None,
          seeded_f64: None,
          device,
          qe: None,
        };
        match (seed, dtype) {
          (Some(sd), "f32") => {
            s.seeded_f32 = Some(build(
              &args,
              theta_r,
              crate::python_device::SharedSeed::new(sd),
            ));
          }
          (Some(sd), _) => {
            s.seeded_f64 = Some(build(
              &args,
              theta_r,
              crate::python_device::SharedSeed::new(sd),
            ));
          }
          (None, "f32") => s.inner_f32 = Some(build(&args, theta_r, Unseeded)),
          (None, _) => s.inner_f64 = Some(build(&args, theta_r, Unseeded)),
        }
        if qe {
          s.qe = Some(PyHestonHullWhite2FQe {
            inner_f32: s.inner_f32.take().map(HestonHullWhite2F::qe),
            inner_f64: s.inner_f64.take().map(HestonHullWhite2F::qe),
            seeded_f32: s.seeded_f32.take().map(HestonHullWhite2F::qe),
            seeded_f64: s.seeded_f64.take().map(HestonHullWhite2F::qe),
            device: s.device,
          });
        }
        Ok(s)
      })?
    }
  }
);
