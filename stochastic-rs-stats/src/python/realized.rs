use ndarray::ArrayView1;
use pyo3::prelude::*;

use super::stats_error;

/// Realised variance, volatility, skewness, kurtosis and quarticity of a log-return series;
/// `annualisation` multiplies the volatility (252.0 for daily to annual).
#[pyclass(name = "RealizedMoments", module = "stochastic_rs", dict)]
pub struct PyRealizedMoments {
  rv: f64,
  rvol: f64,
  skew: f64,
  kurt: f64,
  rq: f64,
}

#[pymethods]
impl PyRealizedMoments {
  #[new]
  #[pyo3(signature = (returns, annualisation=1.0))]
  fn new<'py>(
    py: Python<'py>,
    returns: super::Series<'py>,
    annualisation: f64,
  ) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      let view: ArrayView1<f64> = returns.view();
      Ok(Self {
        rv: crate::realized::variance::realized_variance(view),
        rvol: crate::realized::variance::realized_volatility(view, annualisation),
        skew: crate::realized::variance::realized_skewness(view),
        kurt: crate::realized::variance::realized_kurtosis(view),
        rq: crate::realized::variance::realized_quarticity(view),
      })
    })
  }

  #[getter]
  fn variance(&self) -> f64 {
    self.rv
  }

  #[getter]
  fn volatility(&self) -> f64 {
    self.rvol
  }

  #[getter]
  fn skewness(&self) -> f64 {
    self.skew
  }

  #[getter]
  fn kurtosis(&self) -> f64 {
    self.kurt
  }

  #[getter]
  fn quarticity(&self) -> f64 {
    self.rq
  }
}

/// Compute jump-robust bipower variation, minRV, medRV and tripower quarticity
/// from a log-return series.
#[pyclass(name = "BipowerVariation", module = "stochastic_rs", dict)]
pub struct PyBipowerVariation {
  bv: f64,
  minrv: f64,
  medrv: f64,
  tpq: f64,
}

#[pymethods]
impl PyBipowerVariation {
  #[new]
  fn new<'py>(py: Python<'py>, returns: super::Series<'py>) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      let view: ArrayView1<f64> = returns.view();
      Ok(Self {
        bv: crate::realized::bipower::bipower_variation(view),
        minrv: crate::realized::bipower::minrv(view),
        medrv: crate::realized::bipower::medrv(view),
        tpq: crate::realized::bipower::tripower_quarticity(view),
      })
    })
  }

  #[getter]
  fn bipower(&self) -> f64 {
    self.bv
  }

  #[getter]
  fn minrv(&self) -> f64 {
    self.minrv
  }

  #[getter]
  fn medrv(&self) -> f64 {
    self.medrv
  }

  #[getter]
  fn tripower_quarticity(&self) -> f64 {
    self.tpq
  }
}

/// Barndorff-Nielsen / Shephard jump test on a log-return series.
#[pyclass(name = "BnsJumpTest", module = "stochastic_rs", dict)]
pub struct PyBNSJumpTest {
  inner: crate::realized::bipower::BnsJumpTest,
}

#[pymethods]
impl PyBNSJumpTest {
  #[new]
  #[pyo3(signature = (returns, alpha=0.05))]
  fn new<'py>(py: Python<'py>, returns: super::Series<'py>, alpha: f64) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::realized::bipower::bns_jump_test(returns.view(), alpha)
          .map_err(stats_error)?,
      })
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
  fn reject_no_jump(&self) -> bool {
    self.inner.rejects_null
  }
}

/// Lee–Mykland jump test of every return, its local volatility from the `window` observations
/// before it; `alpha` defaults to the paper's 1% level.
#[pyclass(name = "LeeMyklandJumpTest", module = "stochastic_rs", dict)]
pub struct PyLeeMyklandJumpTest {
  inner: crate::realized::lee_mykland::LeeMyklandTest,
}

#[pymethods]
impl PyLeeMyklandJumpTest {
  #[new]
  #[pyo3(signature = (returns, window, alpha=0.01))]
  fn new<'py>(
    py: Python<'py>,
    returns: super::Series<'py>,
    window: usize,
    alpha: f64,
  ) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::realized::lee_mykland::lee_mykland_test(returns.view(), window, alpha)
          .map_err(stats_error)?,
      })
    })
  }

  /// The paper's window rule: the smallest integer above
  /// `sqrt(252 * observations_per_day)` (16 for daily data).
  #[staticmethod]
  fn recommended_window(observations_per_day: usize) -> usize {
    crate::realized::lee_mykland::lee_mykland_window(observations_per_day)
  }

  /// Statistics aligned with the input; NaN over the first `window - 1`
  /// returns.
  fn statistics<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.statistics.clone().into_pyarray(py)
  }

  /// Local volatility behind each statistic, NaN where the statistic is.
  fn local_volatility<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.local_volatility.clone().into_pyarray(py)
  }

  #[getter]
  fn jump_indices(&self) -> Vec<usize> {
    self.inner.jump_indices.clone()
  }

  #[getter]
  fn threshold(&self) -> f64 {
    self.inner.threshold
  }

  #[getter]
  fn c_n(&self) -> f64 {
    self.inner.c_n
  }

  #[getter]
  fn s_n(&self) -> f64 {
    self.inner.s_n
  }

  #[getter]
  fn beta_star(&self) -> f64 {
    self.inner.beta_star
  }

  #[getter]
  fn window(&self) -> usize {
    self.inner.window
  }

  #[getter]
  fn alpha(&self) -> f64 {
    self.inner.alpha
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}

/// Realised kernel (Barndorff-Nielsen et al. 2008) with `kernel` "parzen" (default), "bartlett",
/// "tukey_hanning", "tukey_hanning2", "cubic" or "quadratic_spectral"; no `bandwidth` is Parzen.
#[pyclass(name = "RealizedKernel", module = "stochastic_rs", dict)]
pub struct PyRealizedKernel {
  rk: f64,
  bandwidth: usize,
}

#[pymethods]
impl PyRealizedKernel {
  #[new]
  #[pyo3(signature = (returns, kernel="parzen", bandwidth=None))]
  fn new<'py>(
    py: Python<'py>,
    returns: super::Series<'py>,
    kernel: &str,
    bandwidth: Option<usize>,
  ) -> PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      use crate::realized::kernel::KernelType;
      let kt = match kernel.to_ascii_lowercase().as_str() {
        "parzen" => KernelType::Parzen,
        "bartlett" => KernelType::Bartlett,
        "tukey_hanning" | "th" => KernelType::TukeyHanning,
        "tukey_hanning2" | "th2" => KernelType::TukeyHanning2,
        "cubic" => KernelType::Cubic,
        "quadratic_spectral" | "qs" => KernelType::QuadraticSpectral,
        o => {
          return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "kernel must be one of parzen/bartlett/tukey_hanning/tukey_hanning2/cubic/quadratic_spectral, got '{o}'"
          )));
        }
      };
      let n = returns.view().len();
      let h =
        bandwidth.unwrap_or_else(|| crate::realized::kernel::parzen_default_bandwidth(n, 1.0));
      Ok(Self {
        rk: crate::realized::kernel::realized_kernel(returns.view(), kt, h),
        bandwidth: h,
      })
    })
  }

  #[getter]
  fn realised(&self) -> f64 {
    self.rk
  }

  #[getter]
  fn bandwidth(&self) -> usize {
    self.bandwidth
  }
}

/// Two-scale realised variance (Zhang-Mykland-Aït-Sahalia 2005).
/// `prices`: log-price series; `k`: subsample step, at least 2.
#[pyclass(name = "TwoScaleRv", module = "stochastic_rs", dict)]
pub struct PyTwoScaleRV {
  rv: f64,
}

#[pymethods]
impl PyTwoScaleRV {
  #[new]
  fn new<'py>(py: Python<'py>, prices: super::Series<'py>, k: usize) -> pyo3::PyResult<Self> {
    let prices = prices.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        rv: crate::realized::two_scale::two_scale_rv(prices.view(), k),
      })
    })
  }

  #[getter]
  fn variance(&self) -> f64 {
    self.rv
  }
}

/// Pre-averaging realised variance (Jacod et al. 2009) with explicit `theta`.
#[pyclass(name = "PreAveragedVariance", module = "stochastic_rs", dict)]
pub struct PyPreAveragedVariance {
  value: f64,
}

#[pymethods]
impl PyPreAveragedVariance {
  #[new]
  fn new<'py>(py: Python<'py>, returns: super::Series<'py>, theta: f64) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        value: crate::realized::pre_averaging::pre_averaged_variance(returns.view(), theta),
      })
    })
  }

  #[getter]
  fn variance(&self) -> f64 {
    self.value
  }
}

/// Exponentially weighted conditional variance of a return series.
#[pyclass(name = "EwmaVariance", module = "stochastic_rs", dict)]
pub struct PyEwmaVariance {
  inner: crate::realized::ewma::EwmaResult,
}

#[pymethods]
impl PyEwmaVariance {
  /// EWMA (RiskMetrics) conditional variance of a return series;
  /// `lambda_` defaults to the RiskMetrics daily decay 0.94.
  #[new]
  #[pyo3(signature = (returns, lambda_=0.94))]
  fn new<'py>(py: Python<'py>, returns: super::Series<'py>, lambda_: f64) -> pyo3::PyResult<Self> {
    let returns = returns.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::realized::ewma::ewma_variance(returns.view(), lambda_)
          .map_err(stats_error)?,
      })
    })
  }

  /// Conditional variance series (same length as the input).
  fn variance<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.variance.clone().into_pyarray(py)
  }

  #[getter]
  fn forecast(&self) -> f64 {
    self.inner.forecast
  }

  #[getter]
  fn lambda_(&self) -> f64 {
    self.inner.lambda
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.nobs
  }
}

/// Fit HAR-RV (Corsi 2009) on a daily realised-variance history.
#[pyclass(name = "HarRv", module = "stochastic_rs", dict)]
pub struct PyHarRv {
  inner: crate::realized::har::HarRv,
}

#[pymethods]
impl PyHarRv {
  #[new]
  fn new<'py>(py: Python<'py>, daily_rv: super::Series<'py>) -> pyo3::PyResult<Self> {
    let daily_rv = daily_rv.as_array().to_owned();
    super::compute(py, || {
      Ok(Self {
        inner: crate::realized::har::HarRv::fit(daily_rv.view()).map_err(stats_error)?,
      })
    })
  }

  #[getter]
  fn intercept(&self) -> f64 {
    self.inner.fit.intercept
  }

  #[getter]
  fn beta_d(&self) -> f64 {
    self.inner.fit.beta_d
  }

  #[getter]
  fn beta_w(&self) -> f64 {
    self.inner.fit.beta_w
  }

  #[getter]
  fn beta_m(&self) -> f64 {
    self.inner.fit.beta_m
  }

  #[getter]
  fn r_squared(&self) -> f64 {
    self.inner.fit.r_squared
  }

  #[getter]
  fn nobs(&self) -> usize {
    self.inner.fit.nobs
  }

  /// One-step-ahead point forecast given recent daily-RV history.
  fn forecast<'py>(&self, py: Python<'py>, recent_daily_rv: super::Series<'py>) -> PyResult<f64> {
    let recent_daily_rv = recent_daily_rv.as_array().to_owned();
    super::compute(py, || {
      self
        .inner
        .forecast(recent_daily_rv.view())
        .map_err(stats_error)
    })
  }
}
