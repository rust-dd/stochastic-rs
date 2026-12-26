//! Constructor pairs use the same family names and parameter order as fit_vine.

use super::*;
use crate::multivariate::cvine::CVine;
use crate::multivariate::dvine::DVine;
use crate::multivariate::dvine::PairCopula;
use crate::multivariate::rvine::RVine;

type Trees = Vec<Vec<(String, Vec<f64>)>>;

fn decode((name, params): (String, Vec<f64>)) -> PyResult<PairCopula> {
  Ok(match (parse_family(&name)?, params.as_slice()) {
    (BivariateFamily::Independence, []) => PairCopula::Independence,
    (BivariateFamily::Gaussian, &[rho]) => PairCopula::Gaussian { rho },
    (BivariateFamily::TCopula, &[rho, nu]) => PairCopula::StudentT { rho, nu },
    (BivariateFamily::Clayton, &[theta]) => PairCopula::Clayton { theta },
    (BivariateFamily::Frank, &[theta]) => PairCopula::Frank { theta },
    (BivariateFamily::Bb1, &[theta, delta]) => PairCopula::Bb1 { theta, delta },
    (BivariateFamily::Bb7, &[theta, delta]) => PairCopula::Bb7 { theta, delta },
    _ => {
      return Err(PyValueError::new_err(format!(
        "wrong parameter count for {name}"
      )));
    }
  })
}

fn describe(pairs: &[Vec<PairCopula>]) -> Trees {
  pairs
    .iter()
    .map(|tree| tree.iter().map(pair_description).collect())
    .collect()
}

fn parse(pairs: Option<Trees>) -> PyResult<Option<Vec<Vec<PairCopula>>>> {
  pairs
    .map(|trees| {
      trees
        .into_iter()
        .map(|tree| tree.into_iter().map(decode).collect())
        .collect()
    })
    .transpose()
}

macro_rules! vine {
  ($class:ident, $model:ident, $name:literal) => {
    multivariate!($class, $model, $name, {
      #[new]
      #[pyo3(signature = (dim, pairs=None, order=None))]
      fn new(
        py: Python<'_>,
        dim: usize,
        pairs: Option<Trees>,
        order: Option<Vec<usize>>,
      ) -> PyResult<Self> {
        let pairs = parse(pairs)?;
        let inner = compute(py, || {
          let mut law = match pairs {
            Some(trees) => $model::new(dim, trees)?,
            None => $model::independence(dim)?,
          };
          if let Some(order) = order {
            law = law.with_order(order);
          }
          Ok(law)
        })?;
        Ok(Self { inner })
      }

      #[getter]
      fn dim(&self) -> usize {
        self.inner.dim()
      }

      #[getter]
      fn order(&self) -> Vec<usize> {
        self.inner.order().to_vec()
      }

      #[getter]
      fn pairs(&self) -> Trees {
        describe(self.inner.pair_copulas())
      }

      /// Conditional probabilities in vine order.
      fn rosenblatt<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Samples<'py>> {
        let data = x.as_array().to_owned();
        Ok(compute(py, || self.inner.rosenblatt(data.view()))?.into_pyarray(py))
      }
    });
  };
}

vine!(PyCVine, CVine, "CVine");
vine!(PyDVine, DVine, "DVine");

multivariate!(PyRVine, RVine, "RVine", {
  #[new]
  #[pyo3(signature = (dim, structure="dvine", pairs=None, order=None))]
  fn new(
    py: Python<'_>,
    dim: usize,
    structure: &str,
    pairs: Option<Trees>,
    order: Option<Vec<usize>>,
  ) -> PyResult<Self> {
    let inner = match structure.to_ascii_lowercase().as_str() {
      "dvine" | "d" => RVine::from_dvine(PyDVine::new(py, dim, pairs, order)?.inner),
      "cvine" | "c" => RVine::from_cvine(PyCVine::new(py, dim, pairs, order)?.inner),
      _ => return Err(PyValueError::new_err("structure must be dvine or cvine")),
    };
    Ok(Self { inner })
  }

  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim()
  }

  #[getter]
  fn order(&self) -> Vec<usize> {
    self.inner.order().to_vec()
  }

  #[getter]
  fn structure(&self) -> &'static str {
    match self.inner {
      RVine::D(_) => "dvine",
      RVine::C(_) => "cvine",
    }
  }

  #[getter]
  fn pairs(&self) -> Trees {
    match &self.inner {
      RVine::D(d) => describe(d.pair_copulas()),
      RVine::C(c) => describe(c.pair_copulas()),
    }
  }

  /// Conditional probabilities in vine order.
  fn rosenblatt<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Samples<'py>> {
    let data = x.as_array().to_owned();
    Ok(
      compute(py, || match &self.inner {
        RVine::D(d) => d.rosenblatt(data.view()),
        RVine::C(c) => c.rosenblatt(data.view()),
      })?
      .into_pyarray(py),
    )
  }
});
