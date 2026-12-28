use pyo3::prelude::*;

use super::stats_error;

pub(super) fn check_uncertainty(
  width: usize,
  std_errors: &super::Series<'_>,
  covariance: &super::Matrix<'_>,
) -> PyResult<()> {
  if std_errors.as_array().len() != width || covariance.as_array().dim() != (width, width) {
    return Err(pyo3::exceptions::PyValueError::new_err(format!(
      "fit snapshot requires {width} standard errors and a {width} by {width} covariance matrix"
    )));
  }
  Ok(())
}

macro_rules! fit_class {
  ($py:ident, $name:literal, $inner:path, $fit:path, $doc:literal, [$($field:ident),+ $(; $getter:ident => $renamed:ident)?]) => {
    #[doc = $doc]
    #[pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $py {
      inner: $inner,
    }

    #[pymethods]
    impl $py {
      #[staticmethod]
      fn _from_snapshot(
        $($field: f64,)+ $($getter: f64,)?
        std_errors: super::Series<'_>, covariance: super::Matrix<'_>,
        log_likelihood: f64, aic: f64, bic: f64, nobs: usize,
        iterations: usize, converged: bool, message: String,
      ) -> PyResult<Self> {
        type Fit = $inner;
        check_uncertainty([$($field,)+ $($getter,)?].len(), &std_errors, &covariance)?;
        Ok(Self {
          inner: Fit {
            $($field,)+ $($renamed: $getter,)?
            std_errors: std_errors.as_array().to_owned(),
            covariance: covariance.as_array().to_owned(),
            log_likelihood, aic, bic, nobs, iterations, converged, message,
          },
        })
      }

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
        fn $field(&self) -> f64 {
          self.inner.$field
        }
      )+
      $(
        #[getter]
        fn $getter(&self) -> f64 {
          self.inner.$renamed
        }
      )?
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
  [gamma, delta, xi; lambda_ => lambda]
);

fit_class!(
  PySkewTFit,
  "SkewTFit",
  crate::distfit::SkewTFit,
  crate::distfit::fit_skew_t,
  "Hansen skew-t maximum-likelihood fit for `mu`, `sigma`, `eta` and `lambda_`.",
  [mu, sigma, eta; lambda_ => lambda]
);

fit_class!(
  PyVarianceGammaFit,
  "VarianceGammaFit",
  crate::distfit::VarianceGammaFit,
  crate::distfit::fit_variance_gamma,
  "Variance-gamma maximum-likelihood fit; parameters `sigma`, `nu`, `theta`, `mu`.",
  [sigma, nu, theta, mu]
);

/// Hosking-Wallis probability-weighted-moment GPD estimate on excesses.
#[pyclass(name = "GpdPwm", module = "stochastic_rs", dict)]
pub struct PyGpdPwm {
  inner: crate::evt::GpdPwmFit,
}

#[pymethods]
impl PyGpdPwm {
  #[staticmethod]
  fn _from_snapshot(sigma: f64, xi: f64, a0: f64, a1: f64, nobs: usize) -> Self {
    Self {
      inner: crate::evt::GpdPwmFit {
        sigma,
        xi,
        a0,
        a1,
        nobs,
      },
    }
  }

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
