//! Elliptical copulas, vines, and nested generators.

use super::*;
use crate::bivariate::BivariateFamily;
use crate::multivariate::gaussian::GaussianMultivariate;
use crate::multivariate::nac::NacNode;
use crate::multivariate::nac::NestedArchimedean;
use crate::multivariate::t::TMultivariate;
use crate::traits::MultivariateExt;

macro_rules! multivariate {
  ($class:ident, $model:ident, $name:literal, { $($specific:tt)* }) => {
    #[doc = concat!($name, " multivariate copula with fitted or supplied dependence parameters.")]
    #[pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $class {
      inner: $model,
    }

    #[pymethods]
    impl $class {
      $($specific)*

      /// Estimate dependence from one row of pseudo-observations per observation.
      fn fit(&mut self, py: Python<'_>, x: Matrix<'_>) -> PyResult<()> {
        let data = x.as_array().to_owned();
        compute(py, || self.inner.fit(data.view()))
      }

      fn pdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.pdf(x))
      }

      fn log_pdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.log_pdf(x))
      }

      fn cdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.cdf(x))
      }

      /// Draw n rows of uniforms, with one column per marginal.
      #[pyo3(signature = (n, seed=None))]
      fn sample<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> PyResult<Samples<'py>> {
        let arr = compute(py, || match seed {
          Some(s) => self.inner.sample(n, &Deterministic::new(s)),
          None => self.inner.sample(n, &Unseeded),
        })?;
        Ok(arr.into_pyarray(py))
      }
    }
  };
}

multivariate!(
  PyGaussianMultivariate,
  GaussianMultivariate,
  "GaussianMultivariate",
  {
    #[new]
    #[pyo3(signature = (corr=None))]
    fn new(py: Python<'_>, corr: Option<Matrix<'_>>) -> PyResult<Self> {
      let corr = corr.map(|x| x.as_array().to_owned());
      let inner =
        compute(py, || corr.map(GaussianMultivariate::try_new).transpose())?.unwrap_or_default();
      Ok(Self { inner })
    }

    #[getter]
    fn corr<'py>(&self, py: Python<'py>) -> Option<Samples<'py>> {
      self
        .inner
        .correlation()
        .cloned()
        .map(|x| x.into_pyarray(py))
    }
  }
);

multivariate!(PyTMultivariate, TMultivariate, "TMultivariate", {
  /// An explicit nu stays fixed during fitting. Omit it to estimate nu on each fit.
  #[new]
  #[pyo3(signature = (corr=None, nu=None))]
  fn new(py: Python<'_>, corr: Option<Matrix<'_>>, nu: Option<f64>) -> PyResult<Self> {
    Self::_from_snapshot(
      py,
      corr,
      nu.unwrap_or_else(|| TMultivariate::default().nu()),
      nu.is_some(),
    )
  }

  fn _snapshot<'py>(&self, py: Python<'py>) -> (Option<Samples<'py>>, f64, bool) {
    (self.corr(py), self.nu(), self.inner.fixed_nu())
  }

  #[staticmethod]
  #[pyo3(signature = (corr, nu, fixed_nu))]
  fn _from_snapshot(
    py: Python<'_>,
    corr: Option<Matrix<'_>>,
    nu: f64,
    fixed_nu: bool,
  ) -> PyResult<Self> {
    let corr = corr.map(|x| x.as_array().to_owned());
    let inner = compute(py, || TMultivariate::from_parameters(corr, nu, fixed_nu))?;
    Ok(Self { inner })
  }

  #[getter]
  fn corr<'py>(&self, py: Python<'py>) -> Option<Samples<'py>> {
    self
      .inner
      .correlation()
      .cloned()
      .map(|x| x.into_pyarray(py))
  }

  #[getter]
  fn nu(&self) -> f64 {
    self.inner.nu()
  }
});

/// A generator parameter with its direct marginal indices and nested child groups.
#[pyclass(name = "NacNode", module = "stochastic_rs", dict, frozen)]
pub struct PyNacNode {
  inner: NacNode,
}

#[pymethods]
impl PyNacNode {
  #[new]
  #[pyo3(signature = (theta, leaves, children=None))]
  fn new(theta: f64, leaves: Vec<usize>, children: Option<Vec<PyRef<'_, Self>>>) -> Self {
    let nodes = children
      .unwrap_or_default()
      .into_iter()
      .map(|c| c.inner.clone())
      .collect();
    Self {
      inner: NacNode::branch(theta, leaves, nodes),
    }
  }

  #[getter]
  fn theta(&self) -> f64 {
    self.inner.theta
  }

  #[getter]
  fn leaves(&self) -> Vec<usize> {
    self.inner.leaves.clone()
  }

  #[getter]
  fn children(&self) -> Vec<Self> {
    self
      .inner
      .children
      .iter()
      .cloned()
      .map(|inner| Self { inner })
      .collect()
  }
}

multivariate!(
  PyNestedArchimedean,
  NestedArchimedean,
  "NestedArchimedean",
  {
    #[new]
    #[pyo3(signature = (family, root=None, dim=None))]
    fn new(
      py: Python<'_>,
      family: &str,
      root: Option<&PyNacNode>,
      dim: Option<usize>,
    ) -> PyResult<Self> {
      let family = match family.to_ascii_lowercase().as_str() {
        "clayton" => BivariateFamily::Clayton,
        "gumbel" => BivariateFamily::Gumbel,
        _ => return Err(PyValueError::new_err("family must be clayton or gumbel")),
      };
      let inner = match (root, dim) {
        (Some(root), Some(d)) => {
          compute(py, || NestedArchimedean::new(family, root.inner.clone(), d))?
        }
        (None, None) => NestedArchimedean::unfitted(family).map_err(err_to_py)?,
        _ => {
          return Err(PyValueError::new_err(
            "root and dim must be provided together",
          ));
        }
      };
      Ok(Self { inner })
    }

    #[getter]
    fn root(&self) -> Option<PyNacNode> {
      self.inner.root().cloned().map(|inner| PyNacNode { inner })
    }

    #[getter]
    fn dim(&self) -> Option<usize> {
      self.inner.root().map(|_| self.inner.dim())
    }

    #[getter]
    fn family(&self) -> String {
      format!("{:?}", self.inner.generator_family()).to_ascii_lowercase()
    }
  }
);

mod vines;
pub use vines::*;
