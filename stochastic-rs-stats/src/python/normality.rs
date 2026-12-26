use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;

use super::stats_error;

/// Test normality using sample skewness and excess kurtosis.
#[pyclass(name = "JarqueBera", module = "stochastic_rs", dict)]
pub struct PyJarqueBera {
  inner: crate::normality::jarque_bera::JarqueBeraTest,
}

#[pymethods]
impl PyJarqueBera {
  #[new]
  #[pyo3(signature = (sample, alpha=0.05))]
  fn new<'py>(py: Python<'py>, sample: super::Series<'py>, alpha: f64) -> pyo3::PyResult<Self> {
    let sample = sample.as_array().to_owned();
    super::compute(py, || {
      let cfg = crate::normality::jarque_bera::JarqueBeraConfig::default().with_alpha(alpha);
      let view = sample.view();
      let inner =
        crate::normality::jarque_bera::jarque_bera_test(view, cfg).map_err(stats_error)?;
      Ok(Self { inner })
    })
  }

  #[getter]
  fn statistic(&self) -> f64 {
    self.inner.statistic
  }

  #[getter]
  fn p_value(&self) -> Option<f64> {
    self.inner.p_value
  }

  #[getter]
  fn skewness(&self) -> f64 {
    self.inner.skewness
  }

  #[getter]
  fn excess_kurtosis(&self) -> f64 {
    self.inner.excess_kurtosis
  }

  #[getter]
  fn reject_normality(&self) -> bool {
    self.inner.rejects_null
  }
}

/// Test normality with the tail-sensitive Anderson–Darling statistic.
#[pyclass(name = "AndersonDarling", module = "stochastic_rs", dict)]
pub struct PyAndersonDarling {
  inner: crate::normality::anderson_darling::AndersonDarlingTest,
}

#[pymethods]
impl PyAndersonDarling {
  #[new]
  #[pyo3(signature = (sample, alpha=0.05))]
  fn new<'py>(py: Python<'py>, sample: super::Series<'py>, alpha: f64) -> pyo3::PyResult<Self> {
    let sample = sample.as_array().to_owned();
    super::compute(py, || {
      let cfg =
        crate::normality::anderson_darling::AndersonDarlingConfig::default().with_alpha(alpha);
      let view = sample.view();
      let inner = crate::normality::anderson_darling::anderson_darling_normal_test(view, cfg)
        .map_err(stats_error)?;
      Ok(Self { inner })
    })
  }

  #[getter]
  fn statistic(&self) -> f64 {
    self.inner.statistic
  }

  #[getter]
  fn adjusted_statistic(&self) -> f64 {
    self.inner.adjusted_statistic
  }

  #[getter]
  fn p_value(&self) -> Option<f64> {
    self.inner.p_value
  }

  #[getter]
  fn reject_normality(&self) -> bool {
    self.inner.rejects_null
  }
}

/// Test normality against ordered normal quantiles with a seeded bootstrap.
#[pyclass(name = "ShapiroFrancia", module = "stochastic_rs", dict)]
pub struct PyShapiroFrancia {
  inner: crate::normality::shapiro_francia::ShapiroFranciaTest,
}

#[pymethods]
impl PyShapiroFrancia {
  #[new]
  #[pyo3(signature = (sample, alpha=0.05, bootstrap_samples=512, bootstrap_seed=42))]
  fn new<'py>(
    py: Python<'py>,
    sample: super::Series<'py>,
    alpha: f64,
    bootstrap_samples: usize,
    bootstrap_seed: u64,
  ) -> pyo3::PyResult<Self> {
    let sample = sample.as_array().to_owned();
    super::compute(py, || {
      let cfg = crate::normality::shapiro_francia::ShapiroFranciaConfig::default()
        .with_alpha(alpha)
        .with_bootstrap_samples(bootstrap_samples)
        .with_bootstrap_seed(Deterministic::new(bootstrap_seed));
      let view = sample.view();
      let inner =
        crate::normality::shapiro_francia::shapiro_francia_test(view, cfg).map_err(stats_error)?;
      Ok(Self { inner })
    })
  }

  #[getter]
  fn statistic(&self) -> f64 {
    self.inner.statistic
  }

  #[getter]
  fn p_value(&self) -> Option<f64> {
    self.inner.p_value
  }

  #[getter]
  fn reject_normality(&self) -> bool {
    self.inner.rejects_null
  }
}
