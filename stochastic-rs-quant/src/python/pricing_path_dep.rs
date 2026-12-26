use pyo3::prelude::*;
use stochastic_rs_distributions::python::value_error_on_panic;

use super::query::model_methods;

use super::pricing_exotic::parse_barrier_type;
use super::query::Input;
use super::query::Sides;
use super::query::broadcast;
use super::query::prices;
use crate::OptionType;
use crate::pricing::barrier::BarrierType;
use crate::pricing::barrier::McBarrierPricer;
use crate::pricing::exotic::BarrierOption;

/// Average-price option under geometric Brownian motion.
#[pyclass(dict, module = "stochastic_rs", name = "AsianPricer", frozen)]
pub struct PyAsianPricer {
  inner: crate::pricing::asian::AsianPricer,
}

model_methods!(PyAsianPricer, {
  #[new]
  fn new(sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::asian::AsianPricer::new(sigma),
    })
  }
});

/// Bjerksund–Stensland approximation for American exercise.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "BjerksundStensland2002Pricer",
  frozen
)]
pub struct PyBjerksundStensland2002Pricer {
  inner: crate::pricing::bjerksund_stensland::BjerksundStensland2002Pricer,
}

model_methods!(PyBjerksundStensland2002Pricer, {
  #[new]
  fn new(sigma: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::bjerksund_stensland::BjerksundStensland2002Pricer::new(sigma),
    })
  }
});

/// Monte Carlo estimate: the mean, its standard error, and the sample
/// count, with the 95% confidence interval derived on demand.
#[pyclass(dict, module = "stochastic_rs", name = "McEstimate")]
pub struct PyMcEstimate {
  inner: stochastic_rs_stochastic::mc::McEstimate<f64>,
}

impl From<stochastic_rs_stochastic::mc::McEstimate<f64>> for PyMcEstimate {
  fn from(inner: stochastic_rs_stochastic::mc::McEstimate<f64>) -> Self {
    Self { inner }
  }
}

#[pymethods]
impl PyMcEstimate {
  #[new]
  fn new(mean: f64, std_err: f64, n_samples: usize) -> Self {
    stochastic_rs_stochastic::mc::McEstimate::new(mean, std_err, n_samples).into()
  }

  #[getter]
  fn mean(&self) -> f64 {
    self.inner.mean
  }

  #[getter]
  fn std_err(&self) -> f64 {
    self.inner.std_err
  }

  #[getter]
  fn n_samples(&self) -> usize {
    self.inner.n_samples
  }

  /// Symmetric confidence interval `[mean ± z * std_err]`.
  #[pyo3(signature = (z = 1.96))]
  fn confidence_interval(&self, z: f64) -> (f64, f64) {
    self.inner.confidence_interval(z)
  }

  fn ci_95(&self) -> (f64, f64) {
    self.inner.ci_95()
  }

  fn __repr__(&self) -> String {
    format!("{}", self.inner)
  }
}

/// Monte Carlo barrier pricing with a common seed across a grid of market queries.
#[pyclass(dict, module = "stochastic_rs", name = "McBarrierPricer", frozen)]
pub struct PyMcBarrierPricer {
  inner: McBarrierPricer,
  h: f64,
  barrier_type: BarrierType,
  seed: Option<u64>,
}

#[pymethods]
impl PyMcBarrierPricer {
  #[new]
  #[pyo3(signature = (sigma, h, barrier_type, n_paths=10_000, n_steps=252, seed=None))]
  fn new(
    sigma: f64,
    h: f64,
    barrier_type: &str,
    n_paths: usize,
    n_steps: usize,
    seed: Option<u64>,
  ) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| McBarrierPricer::new(sigma, n_paths, n_steps))?,
      h,
      barrier_type: parse_barrier_type(barrier_type)?,
      seed,
    })
  }

  /// A scalar McEstimate or a NumPy object array of estimates.
  #[pyo3(
    signature = (s, k, r, q, tau, option_type=Sides::call()),
    text_signature = "($self, s, k, r, q, tau, option_type='call')"
  )]
  fn price(
    &self,
    py: Python<'_>,
    s: Input,
    k: Input,
    r: Input,
    q: Input,
    tau: Input,
    option_type: Sides,
  ) -> PyResult<Py<PyAny>> {
    use numpy::IntoPyArray;
    use pyo3::IntoPyObjectExt;
    let results = broadcast(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, option_type| {
        let option = BarrierOption {
          strike: k,
          barrier: self.h,
          rebate: 0.0,
          barrier_type: self.barrier_type,
          option_type,
        };
        let estimate = match self.seed {
          Some(seed) => self
            .inner
            .with_seed(stochastic_rs_core::simd_rng::Deterministic::new(seed))
            .price(&option, s, r, q, tau),
          None => self.inner.price(&option, s, r, q, tau),
        };
        PyMcEstimate::from(estimate)
      },
    )?;
    if results.ndim() == 0 {
      return results
        .into_iter()
        .next()
        .expect("a scalar estimate")
        .into_py_any(py);
    }
    let shape = results.raw_dim();
    let values = results
      .into_iter()
      .map(|value| value.into_py_any(py))
      .collect::<PyResult<Vec<_>>>()?;
    let array = ndarray::ArrayD::from_shape_vec(shape, values).expect("one estimate per query");
    Ok(array.into_pyarray(py).into_any().unbind())
  }
}

/// Kirk spread option on two correlated futures.
#[pyclass(dict, module = "stochastic_rs", name = "KirkSpreadPricer", frozen)]
pub struct PyKirkSpreadPricer {
  inner: crate::pricing::kirk::KirkSpreadPricer,
}

#[pymethods]
impl PyKirkSpreadPricer {
  #[new]
  fn new(sigma1: f64, sigma2: f64, rho: f64) -> PyResult<Self> {
    value_error_on_panic(|| Self {
      inner: crate::pricing::kirk::KirkSpreadPricer::new(sigma1, sigma2, rho),
    })
  }

  #[pyo3(
    signature = (f1, f2, k, r, tau, option_type=Sides::call()),
    text_signature = "($self, f1, f2, k, r, tau, option_type='call')"
  )]
  fn price(
    &self,
    py: Python<'_>,
    f1: Input,
    f2: Input,
    k: Input,
    r: Input,
    tau: Input,
    option_type: Sides,
  ) -> PyResult<Py<PyAny>> {
    prices(
      py,
      [f1, f2, k, r, tau],
      option_type,
      |f1, f2, k, r, tau, side| match side {
        OptionType::Call => self.inner.spread_call(f1, f2, k, r, tau),
        OptionType::Put => self.inner.spread_put(f1, f2, k, r, tau),
      },
    )
  }
}
