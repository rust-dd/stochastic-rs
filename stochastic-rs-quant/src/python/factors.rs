use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Estimate covariance with Ledoit–Wolf shrinkage from rows of observations.
#[pyfunction]
pub fn ledoit_wolf_shrinkage<'py>(
  py: Python<'py>,
  returns: numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
) -> PyResult<(pyo3::Bound<'py, numpy::PyArray2<f64>>, f64)> {
  use numpy::IntoPyArray;
  let returns = returns.as_array().to_owned();
  let res = super::query::detached(py, || {
    crate::factors::shrinkage::ledoit_wolf_shrinkage(returns.view())
  })?;
  Ok((res.covariance.into_pyarray(py), res.alpha))
}

/// Compute sample covariance across the columns of a data matrix.
#[pyfunction]
pub fn sample_covariance<'py>(
  py: Python<'py>,
  returns: numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
) -> PyResult<pyo3::Bound<'py, numpy::PyArray2<f64>>> {
  use numpy::IntoPyArray;
  let returns = returns.as_array().to_owned();
  let res = super::query::detached(py, || {
    crate::factors::shrinkage::sample_covariance(returns.view())
  })?;
  Ok(res.into_pyarray(py))
}

/// Principal components and explained variance of a matrix of returns.
#[pyclass(dict, module = "stochastic_rs", name = "Pca")]
pub struct PyPca {
  inner: crate::factors::pca::PcaResult,
}

#[pymethods]
impl PyPca {
  /// PCA on a `(T, N)` returns matrix; `k=0` keeps all factors.
  #[new]
  #[pyo3(signature = (returns, k=0))]
  fn new<'py>(
    py: Python<'py>,
    returns: numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
    k: usize,
  ) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    Ok(Self {
      inner: super::query::detached(py, || {
        crate::factors::pca::try_pca_decompose(returns.view(), k)
      })?
      .map_err(|e| PyValueError::new_err(e.to_string()))?,
    })
  }

  fn singular_values<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.singular_values.clone().into_pyarray(py)
  }

  fn eigenvalues<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.eigenvalues.clone().into_pyarray(py)
  }

  fn explained_variance_ratio<'py>(
    &self,
    py: Python<'py>,
  ) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.explained_variance_ratio.clone().into_pyarray(py)
  }

  fn loadings<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.loadings.clone().into_pyarray(py)
  }

  fn scores<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.scores.clone().into_pyarray(py)
  }
}

/// Two-pass Fama–MacBeth regression of returns on risk factors.
#[pyclass(dict, module = "stochastic_rs", name = "FamaMacBeth")]
pub struct PyFamaMacBeth {
  inner: crate::factors::fama_macbeth::FamaMacBethResult,
}

#[pymethods]
impl PyFamaMacBeth {
  /// Two-pass Fama-MacBeth cross-sectional regression on `(T, N)` returns
  /// and `(T, K)` factors.
  #[new]
  fn new<'py>(
    py: Python<'py>,
    returns: numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
    factors: numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>,
  ) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    let factors = factors.as_array().to_owned();
    Ok(Self {
      inner: super::query::detached(py, || {
        crate::factors::fama_macbeth::try_fama_macbeth(returns.view(), factors.view())
      })?
      .map_err(|e| PyValueError::new_err(e.to_string()))?,
    })
  }

  fn gamma<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.gamma.clone().into_pyarray(py)
  }

  fn std_errors<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.std_errors.clone().into_pyarray(py)
  }

  fn t_statistics<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.t_statistics.clone().into_pyarray(py)
  }

  fn betas<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray2<f64>> {
    use numpy::IntoPyArray;
    self.inner.betas.clone().into_pyarray(py)
  }
}

/// Mean-reversion trading signals from the fitted spread of two price series.
#[pyclass(dict, module = "stochastic_rs", name = "PairsStrategy")]
pub struct PyPairsStrategy {
  inner: crate::factors::pairs::PairsStrategy,
}

#[pymethods]
impl PyPairsStrategy {
  /// Build a pairs-trading strategy from cointegration regression of `y` on `x`.
  /// `entry_z`: enter when `|z| ≥ entry_z`. `exit_z`: close when `|z| ≤ exit_z`.
  #[new]
  #[pyo3(signature = (y, x, entry_z=2.0, exit_z=0.5))]
  fn new<'py>(
    py: Python<'py>,
    y: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
    x: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
    entry_z: f64,
    exit_z: f64,
  ) -> pyo3::PyResult<Self> {
    let y = y.as_array().to_owned();
    let x = x.as_array().to_owned();
    Ok(Self {
      inner: super::query::detached(py, || {
        crate::factors::pairs::try_pairs_signals(y.view(), x.view(), entry_z, exit_z)
      })?
      .map_err(|e| PyValueError::new_err(e.to_string()))?,
    })
  }

  #[getter]
  fn alpha(&self) -> f64 {
    self.inner.alpha
  }

  #[getter]
  fn beta(&self) -> f64 {
    self.inner.beta
  }

  #[getter]
  fn spread_mean(&self) -> f64 {
    self.inner.spread_mean
  }

  #[getter]
  fn spread_std(&self) -> f64 {
    self.inner.spread_std
  }

  fn spread<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.spread.clone().into_pyarray(py)
  }

  fn z_score<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.z_score.clone().into_pyarray(py)
  }

  /// Returns signals as an integer array: -1 = ShortSpread, 0 = Flat, +1 = LongSpread.
  fn signals<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<i64>> {
    use numpy::IntoPyArray;
    let arr: ndarray::Array1<i64> = self
      .inner
      .signals
      .iter()
      .map(|s| match s {
        crate::factors::pairs::PairsSignal::LongSpread => 1i64,
        crate::factors::pairs::PairsSignal::ShortSpread => -1i64,
        crate::factors::pairs::PairsSignal::Flat => 0i64,
      })
      .collect();
    arr.into_pyarray(py)
  }
}

/// Tail mean of the losses `−returns` over their worst `alpha` share (`0.05`: the worst 5 %, not a
/// confidence level); `ValueError` for an empty or non-finite sample or `alpha` outside `(0, 0.5)`.
#[pyfunction]
#[pyo3(signature = (returns, alpha))]
pub fn empirical_cvar<'py>(
  py: Python<'py>,
  returns: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
  alpha: f64,
) -> PyResult<f64> {
  let mut returns_vec: Vec<f64> = returns.as_array().to_vec();
  super::query::detached(py, || {
    crate::portfolio::optimizers::empirical_cvar(&mut returns_vec, alpha)
  })?
  .map_err(|e| PyValueError::new_err(e.to_string()))
}
