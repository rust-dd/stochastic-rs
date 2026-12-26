//! Python classes for bivariate, empirical and multivariate copulas.

#![cfg(feature = "python")]

use numpy::AllowTypeChange;
use numpy::IntoPyArray;
use numpy::PyArrayLike2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::python::value_error_on_panic;

use crate::error::CopulaError;
use crate::traits::BivariateExt;

mod bivariate;
pub use bivariate::*;
mod multivariate;
pub use multivariate::*;

type Matrix<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type Samples<'py> = Bound<'py, numpy::PyArray2<f64>>;
type Vector<'py> = Bound<'py, numpy::PyArray1<f64>>;

fn err_to_py(e: CopulaError) -> PyErr {
  PyValueError::new_err(e.to_string())
}

fn compute<T: Send>(
  py: Python<'_>,
  f: impl FnOnce() -> Result<T, CopulaError> + Send,
) -> PyResult<T> {
  py.detach(|| value_error_on_panic(f))?.map_err(err_to_py)
}

fn evaluate<'py>(
  py: Python<'py>,
  x: Matrix<'py>,
  f: impl FnOnce(ndarray::ArrayView2<'_, f64>) -> Result<ndarray::Array1<f64>, CopulaError> + Send,
) -> PyResult<Vector<'py>> {
  let data = x.as_array().to_owned();
  Ok(compute(py, || f(data.view()))?.into_pyarray(py))
}

/// Estimate a bivariate copula from paired observations and their empirical ranks.
#[pyclass(name = "EmpiricalCopula2D", module = "stochastic_rs", dict)]
pub struct PyEmpiricalCopula2D {
  inner: crate::empirical::EmpiricalCopula2D,
}

#[pymethods]
impl PyEmpiricalCopula2D {
  /// Build a 2D empirical copula from two equal-length series via rank-transform.
  #[new]
  fn new<'py>(
    py: Python<'py>,
    x: numpy::PyArrayLike1<'py, f64, AllowTypeChange>,
    y: numpy::PyArrayLike1<'py, f64, AllowTypeChange>,
  ) -> pyo3::PyResult<Self> {
    let (a, b) = (x.as_array().to_owned(), y.as_array().to_owned());
    Ok(Self {
      inner: compute(py, || {
        crate::empirical::EmpiricalCopula2D::new(a.view(), b.view())
      })?,
    })
  }

  fn rank_data<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    self.inner.rank_data().to_owned().into_pyarray(py)
  }

  #[pyo3(signature = (n, seed=None))]
  fn sample<'py>(
    &self,
    py: Python<'py>,
    n: usize,
    seed: Option<u64>,
  ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray2<f64>>> {
    let rows = py.detach(|| {
      stochastic_rs_distributions::python::runtime_error_on_panic(|| match seed {
        Some(s) => self.inner.sample(n, &Deterministic::new(s)),
        None => self.inner.sample(n, &Unseeded),
      })
    })?;
    Ok(rows.into_pyarray(py))
  }
}

/// Kendall's τ-b pairwise matrix from an `(n, k)` data matrix.
#[pyfunction]
pub fn kendall_tau_matrix<'py>(
  py: Python<'py>,
  data: Matrix<'py>,
) -> PyResult<pyo3::Bound<'py, numpy::PyArray2<f64>>> {
  let data = data.as_array().to_owned();
  let out = compute(py, || crate::correlation::kendall_tau(data.view()))?;
  Ok(out.into_pyarray(py))
}

/// Convert a Kendall τ matrix to a Gaussian copula correlation matrix
/// elementwise via $\rho_{ij} = \sin(\pi \tau_{ij} / 2)$.
#[pyfunction]
pub fn tau_matrix_to_corr_matrix<'py>(
  py: Python<'py>,
  tau: Matrix<'py>,
) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
  let out = crate::correlation::tau_matrix_to_corr_matrix(tau.as_array());
  out.into_pyarray(py)
}

/// Map Kendall’s tau to the correlation parameter of an elliptical copula.
#[pyfunction]
pub fn tau_to_corr(tau: f64) -> f64 {
  crate::correlation::tau_to_corr(tau)
}

/// Map an elliptical copula correlation to Kendall’s tau.
#[pyfunction]
pub fn corr_to_tau(rho: f64) -> f64 {
  crate::correlation::corr_to_tau(rho)
}

fn parse_family(name: &str) -> PyResult<crate::bivariate::BivariateFamily> {
  use crate::bivariate::BivariateFamily;
  Ok(match name.to_ascii_lowercase().as_str() {
    "independence" => BivariateFamily::Independence,
    "gaussian" => BivariateFamily::Gaussian,
    "student_t" | "studentt" | "t" => BivariateFamily::TCopula,
    "clayton" => BivariateFamily::Clayton,
    "frank" => BivariateFamily::Frank,
    "bb1" => BivariateFamily::Bb1,
    "bb7" => BivariateFamily::Bb7,
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown pair-copula family {other:?}"
      )));
    }
  })
}

fn pair_description(pair: &crate::multivariate::dvine::PairCopula) -> (String, Vec<f64>) {
  use crate::multivariate::dvine::PairCopula;
  match *pair {
    PairCopula::Independence => ("independence".into(), vec![]),
    PairCopula::Gaussian { rho } => ("gaussian".into(), vec![rho]),
    PairCopula::StudentT { rho, nu } => ("student_t".into(), vec![rho, nu]),
    PairCopula::Clayton { theta } => ("clayton".into(), vec![theta]),
    PairCopula::Frank { theta } => ("frank".into(), vec![theta]),
    PairCopula::Bb1 { theta, delta } => ("bb1".into(), vec![theta, delta]),
    PairCopula::Bb7 { theta, delta } => ("bb7".into(), vec![theta, delta]),
  }
}

/// Fits a D- or C-vine to pseudo-observations `u` by AIC/BIC selection; returns a dict of `order`,
/// `families`, `parameters` (per tree, edge), `log_likelihood`, `parameter_count`, `aic` and `bic`.
#[pyfunction]
#[pyo3(signature = (u, structure="dvine", criterion="aic", families=None))]
pub fn fit_vine<'py>(
  py: Python<'py>,
  u: Matrix<'py>,
  structure: &str,
  criterion: &str,
  families: Option<Vec<String>>,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyDict>> {
  use pyo3::types::PyDict;

  use crate::bivariate::BivariateFamily;
  use crate::multivariate::fit::SelectionCriterion;
  use crate::multivariate::fit::VineStructure;
  use crate::multivariate::fit::fit_vine;
  use crate::multivariate::rvine::RVine;
  let structure = match structure.to_ascii_lowercase().as_str() {
    "dvine" | "d" => VineStructure::DVine,
    "cvine" | "c" => VineStructure::CVine,
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown vine structure {other:?}"
      )));
    }
  };
  let criterion = match criterion.to_ascii_lowercase().as_str() {
    "aic" => SelectionCriterion::Aic,
    "bic" => SelectionCriterion::Bic,
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown criterion {other:?}"
      )));
    }
  };
  let families: Vec<BivariateFamily> = match families {
    Some(names) => names
      .iter()
      .map(|n| parse_family(n))
      .collect::<PyResult<_>>()?,
    None => BivariateFamily::VINE_CANDIDATES.to_vec(),
  };
  let data = u.as_array().to_owned();
  let fit = compute(py, || {
    fit_vine(data.view(), structure, &families, criterion)
  })?;
  let trees: &[Vec<crate::multivariate::dvine::PairCopula>] = match &fit.vine {
    RVine::D(d) => d.pair_copulas(),
    RVine::C(c) => c.pair_copulas(),
  };
  let described: Vec<Vec<(String, Vec<f64>)>> = trees
    .iter()
    .map(|t| t.iter().map(pair_description).collect())
    .collect();
  let out = PyDict::new(py);
  out.set_item(
    "structure",
    match structure {
      VineStructure::DVine => "dvine",
      VineStructure::CVine => "cvine",
    },
  )?;
  out.set_item("order", fit.vine.order().to_vec())?;
  out.set_item(
    "families",
    described
      .iter()
      .map(|t| t.iter().map(|(f, _)| f.clone()).collect::<Vec<_>>())
      .collect::<Vec<_>>(),
  )?;
  out.set_item(
    "parameters",
    described
      .iter()
      .map(|t| t.iter().map(|(_, p)| p.clone()).collect::<Vec<_>>())
      .collect::<Vec<_>>(),
  )?;
  out.set_item("log_likelihood", fit.log_likelihood)?;
  out.set_item("parameter_count", fit.parameter_count)?;
  out.set_item("aic", fit.aic)?;
  out.set_item("bic", fit.bic)?;
  Ok(out)
}

/// Parametric-bootstrap Cramér–von Mises test of `family` (`clayton`, `gumbel`, `frank`,
/// `gaussian`, `bb1`, `bb7`) fitted to pseudo-observations `u`, giving `(statistic, p_value)`.
#[pyfunction]
#[pyo3(signature = (family, u, replications=200, seed=42, alpha=0.05))]
pub fn copula_gof<'py>(
  py: Python<'py>,
  family: &str,
  u: Matrix<'py>,
  replications: usize,
  seed: u64,
  alpha: f64,
) -> PyResult<(f64, f64)> {
  use crate::gof::GofConfig;
  use crate::gof::gof_cramer_von_mises;
  let data = u.as_array().to_owned();
  macro_rules! run {
    ($ctor:expr) => {{
      let mut copula = $ctor;
      copula.fit(data.view()).map_err(err_to_py)?;
      stochastic_rs_distributions::python::value_error_on_panic(|| {
        py.detach(|| {
          gof_cramer_von_mises(
            &copula,
            data.view(),
            GofConfig::default()
              .with_replications(replications)
              .with_alpha(alpha),
            &Deterministic::new(seed),
            |c, x| c.fit(x),
          )
        })
      })?
      .map_err(err_to_py)?
    }};
  }
  let result = match family.to_ascii_lowercase().as_str() {
    "clayton" => run!(crate::bivariate::clayton::Clayton::default()),
    "gumbel" => run!(crate::bivariate::gumbel::Gumbel::default()),
    "frank" => run!(crate::bivariate::frank::Frank::default()),
    "gaussian" => run!(crate::bivariate::gaussian::GaussianCopula::default()),
    "bb1" => run!(crate::bivariate::bb1::Bb1::default()),
    "bb7" => run!(crate::bivariate::bb7::Bb7::default()),
    other => {
      return Err(PyValueError::new_err(format!(
        "unsupported family {other:?}"
      )));
    }
  };
  Ok((result.statistic, result.p_value))
}

/// Pseudo-observations `rank / (n + 1)` of every column of raw data, ties sharing their mean rank —
/// the input every copula `fit`, `fit_vine` and `copula_gof` expects.
#[pyfunction]
pub fn pseudo_observations<'py>(
  py: Python<'py>,
  x: Matrix<'py>,
) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
  let data = x.as_array().to_owned();
  py.detach(|| crate::gof::pseudo_observations(data.view()))
    .into_pyarray(py)
}
