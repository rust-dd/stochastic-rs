use super::*;

use super::runtime::Runtime;
use crate::python_device::Device;
use crate::python_device::SharedSeed;
use crate::python_params::PyVarianceBoundary;

// Keep the const-sized native launches on the device. Larger models use the same host
// stepping loop as Rust without a compile-time upper bound on the number of factors.
#[derive(Clone)]
enum Model<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  One(Box<MultifactorHeston<T, 1, S, B>>),
  Two(Box<MultifactorHeston<T, 2, S, B>>),
  Many(Box<Runtime<T, S>>),
}

impl<T: FloatExt, S: SeedExt> Model<T, S> {
  fn new(
    s0: T,
    v0: Vec<T>,
    kappa: Vec<T>,
    theta: Vec<T>,
    sigma: Vec<T>,
    rho: Vec<T>,
    mu: T,
    n: usize,
    t: Option<T>,
    boundary: VarianceBoundary,
    seed: S,
  ) -> Self {
    for values in [&kappa, &theta, &sigma, &rho] {
      assert_eq!(
        values.len(),
        v0.len(),
        "v0, kappa, theta, sigma and rho must have the same length"
      );
    }
    macro_rules! fixed {
      ($variant:ident) => {
        Self::$variant(Box::new(
          MultifactorHeston::new(
            s0,
            v0.try_into().unwrap(),
            kappa.try_into().unwrap(),
            theta.try_into().unwrap(),
            sigma.try_into().unwrap(),
            rho.try_into().unwrap(),
            mu,
            n,
            t,
            seed,
          )
          .with_boundary(boundary),
        ))
      };
    }
    match v0.len() {
      1 => fixed!(One),
      2 => fixed!(Two),
      _ => Self::Many(Box::new(Runtime::new(
        s0, v0, kappa, theta, sigma, rho, mu, n, t, boundary, seed,
      ))),
    }
  }

  #[cfg(any(accelerate_backend, feature = "cuda", metal_backend))]
  fn with_backend<B: crate::euler::EulerBackend<T>>(self, backend: B) -> Model<T, S, B> {
    match self {
      Self::One(p) => Model::One(Box::new(p.with_backend(backend))),
      Self::Two(p) => Model::Two(Box::new(p.with_backend(backend))),
      Self::Many(p) => Model::Many(p),
    }
  }
}

macro_rules! py_factors {
  ($self:expr, |$p:ident| $body:expr) => {
    py_device_dispatch!($self, |model| match model {
      Model::One($p) => $body,
      Model::Two($p) => $body,
      Model::Many($p) => $body,
    })
  };
}

/// Spot followed by one variance path per entry of the equally sized factor vectors.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "MultifactorHeston", module = "stochastic_rs", dict)]
pub struct PyMultifactorHeston {
  inner_f32: Option<Model<f32>>,
  inner_f64: Option<Model<f64>>,
  seeded_f32: Option<Model<f32, SharedSeed>>,
  seeded_f64: Option<Model<f64, SharedSeed>>,
  device: Device,
}

py_process_methods!(
  PyMultifactorHeston,
  py_factors,
  |p| Some(&[1 + p.v0.len(), p.n][..]),
  {
    #[new]
    #[pyo3(signature = (s0, v0, kappa, theta, sigma, rho, mu, n, t=None, boundary=None, seed=None, dtype=None, device=None))]
    fn new(
      s0: f64,
      v0: Vec<f64>,
      kappa: Vec<f64>,
      theta: Vec<f64>,
      sigma: Vec<f64>,
      rho: Vec<f64>,
      mu: f64,
      n: usize,
      t: Option<f64>,
      boundary: Option<PyVarianceBoundary>,
      seed: Option<u64>,
      dtype: Option<stochastic_rs_core::python::Dtype>,
      device: Option<&str>,
    ) -> pyo3::PyResult<Self> {
      let device = Device::parse(device, dtype.unwrap_or_default().as_str())?;
      stochastic_rs_distributions::python::value_error_on_panic(|| {
        py_build!(dtype, seed, device, |F, source| {
          let cast = |values: Vec<f64>| values.into_iter().map(|x| x as F).collect();
          Model::new(
            s0 as F,
            cast(v0),
            cast(kappa),
            cast(theta),
            cast(sigma),
            cast(rho),
            mu as F,
            n,
            t.map(|x| x as F),
            crate::python_params::boundary(boundary),
            source,
          )
        })
      })
    }
  }
);
