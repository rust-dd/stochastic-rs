use super::*;

/// Sample CompoundPoisson paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "CompoundPoisson", module = "stochastic_rs", dict)]
pub struct PyCompoundPoisson {
  inner_f32: Option<CompoundPoisson<f32, crate::traits::CallableDist<f32>>>,
  inner_f64: Option<CompoundPoisson<f64, crate::traits::CallableDist<f64>>>,
  seeded_f32: Option<
    CompoundPoisson<
      f32,
      crate::traits::CallableDist<f32>,
      stochastic_rs_core::simd_rng::Deterministic,
    >,
  >,
  seeded_f64: Option<
    CompoundPoisson<
      f64,
      crate::traits::CallableDist<f64>,
      stochastic_rs_core::simd_rng::Deterministic,
    >,
  >,
}

py_process_methods!(
  PyCompoundPoisson,
  py_dispatch,
  |p| crate::python_paths::compound(p.poisson.horizon)
    .as_ref()
    .map(|shape| &shape[..]),
  {
    callbacks: [distribution],
    #[new]
    #[pyo3(signature = (distribution, lambda_, n=None, t_max=None, seed=None, dtype=None))]
    fn new(
      distribution: crate::python_params::Callable,
      lambda_: f64,
      n: Option<usize>,
      t_max: Option<f64>,
      seed: Option<u64>,
      dtype: Option<stochastic_rs_core::python::Dtype>,
    ) -> pyo3::PyResult<Self> {
      let horizon = crate::python_params::horizon_from_kwargs(n, t_max)?;
      stochastic_rs_distributions::python::value_error_on_panic(|| {
        py_build!(dtype, seed, |F, src| CompoundPoisson::new(
          crate::traits::CallableDist::new(distribution.0),
          Poisson::new(
            lambda_ as F,
            match horizon {
              crate::params::Horizon::Events(n) => crate::params::Horizon::Events(n),
              crate::params::Horizon::Until(t) => crate::params::Horizon::Until(t as F),
            },
            Unseeded
          ),
          src
        ))
      })
    }
  }
);
