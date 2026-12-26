use pyo3::prelude::*;

use super::stats_error;

macro_rules! fit_class {
  ($py:ident, $name:literal, $inner:path, $fit:path, $doc:literal, [$(($getter:ident, $field:ident)),+]) => {
    #[doc = $doc]
    #[pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $py {
      inner: $inner,
    }

    #[pymethods]
    impl $py {
      #[new]
      fn new<'py>(py: Python<'py>, data: super::Series<'py>) -> PyResult<Self> {
        let data = data.as_array().to_owned();
        super::compute(py, || {
          Ok(Self {
            inner: $fit(data.view()).map_err(stats_error)?,
          })
        })
      }

      /// Standard errors in the parameter order of the getters.
      fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
        use numpy::IntoPyArray;
        self.inner.std_errors.clone().into_pyarray(py)
      }

      fn covariance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
        use numpy::IntoPyArray;
        self.inner.covariance.clone().into_pyarray(py)
      }
      $(
        #[getter]
        fn $getter(&self) -> f64 {
          self.inner.$field
        }
      )+
      #[getter]
      fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
      }

      #[getter]
      fn aic(&self) -> f64 {
        self.inner.aic
      }

      #[getter]
      fn bic(&self) -> f64 {
        self.inner.bic
      }

      #[getter]
      fn nobs(&self) -> usize {
        self.inner.nobs
      }

      #[getter]
      fn iterations(&self) -> usize {
        self.inner.iterations
      }

      /// Whether no step along a parameter gains in the likelihood and no limit law fits as well.
      #[getter]
      fn converged(&self) -> bool {
        self.inner.converged
      }

      /// `converged`, or why not: `not stationary`, `stopped at the bound of <name>`,
      /// `<name> is not identified` (a limit law fits as well) or `iteration cap reached`.
      #[getter]
      fn message(&self) -> &str {
        &self.inner.message
      }
    }
  };
}

fit_class!(
  PyJohnsonSuFit,
  "JohnsonSuFit",
  crate::distfit::JohnsonSuFit,
  crate::distfit::fit_johnson_su,
  "Johnson SU maximum-likelihood fit; parameters `gamma`, `delta`, `xi`, `lambda_`.",
  [(gamma, gamma), (delta, delta), (xi, xi), (lambda_, lambda)]
);

fit_class!(
  PySkewTFit,
  "SkewTFit",
  crate::distfit::SkewTFit,
  crate::distfit::fit_skew_t,
  "Hansen skew-t maximum-likelihood fit for `mu`, `sigma`, `eta` and `lambda_`.",
  [(mu, mu), (sigma, sigma), (eta, eta), (lambda_, lambda)]
);

fit_class!(
  PyVarianceGammaFit,
  "VarianceGammaFit",
  crate::distfit::VarianceGammaFit,
  crate::distfit::fit_variance_gamma,
  "Variance-gamma maximum-likelihood fit; parameters `sigma`, `nu`, `theta`, `mu`.",
  [(sigma, sigma), (nu, nu), (theta, theta), (mu, mu)]
);

/// Hosking-Wallis probability-weighted-moment GPD estimate on excesses.
#[pyclass(name = "GpdPwm", module = "stochastic_rs", dict)]
pub struct PyGpdPwm {
  inner: crate::evt::GpdPwmFit,
}

#[pymethods]
impl PyGpdPwm {
  #[new]
  fn new<'py>(py: Python<'py>, exceedances: super::Series<'py>) -> pyo3::PyResult<Self> {
    let exceedances = exceedances.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::evt::fit_gpd_pwm(exceedances.view()).map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn sigma(&self) -> f64 {
    self.inner.sigma
  }

  #[getter]
  fn xi(&self) -> f64 {
    self.inner.xi
  }

  #[getter]
  fn a0(&self) -> f64 {
    self.inner.a0
  }

  #[getter]
  fn a1(&self) -> f64 {
    self.inner.a1
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}
