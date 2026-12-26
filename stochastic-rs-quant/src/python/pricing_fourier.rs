use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::parse_option_type;
use super::query::Input;
use super::query::Sides;
use super::query::detached;
use super::query::model_methods;
use super::query::prices;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::HkdeParams;
use crate::pricing::fourier::SvjParams;
use crate::pricing::heston::HestonParams;

/// Black–Scholes pricer using the log-return characteristic function.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "BsmFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyBsmFourier {
  pub inner: crate::pricing::fourier::BsmFourier,
}

model_methods!(PyBsmFourier, {
  #[new]
  pub fn new(sigma: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::BsmFourier::new(sigma),
    })
  }
});

/// Fourier pricer for the Heston stochastic variance model.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "HestonFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyHestonFourier {
  pub inner: crate::pricing::fourier::HestonFourier,
}

model_methods!(PyHestonFourier, {
  #[new]
  pub fn new(v0: f64, kappa: f64, theta: f64, sigma: f64, rho: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::HestonFourier::new(HestonParams::new(
        v0, kappa, theta, sigma, rho,
      )),
    })
  }
});

/// Fourier pricer for the variance gamma process.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "VarianceGammaFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyVarianceGammaFourier {
  pub inner: crate::pricing::fourier::VarianceGammaFourier,
}

model_methods!(PyVarianceGammaFourier, {
  #[new]
  pub fn new(sigma: f64, theta: f64, nu: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::VarianceGammaFourier::new(sigma, theta, nu),
    })
  }
});

/// Fourier pricer for a CGMY tempered stable jump process.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "CgmyFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyCgmyFourier {
  pub inner: crate::pricing::fourier::CgmyFourier,
}

model_methods!(PyCgmyFourier, {
  #[new]
  pub fn new(c: f64, g: f64, m: f64, y: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::CgmyFourier::new(c, g, m, y),
    })
  }
});

/// Fourier pricer for Merton’s lognormal jump diffusion.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "MertonJdFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyMertonJdFourier {
  pub inner: crate::pricing::fourier::MertonJdFourier,
}

model_methods!(PyMertonJdFourier, {
  #[new]
  pub fn new(sigma: f64, lambda_: f64, mu_j: f64, sigma_j: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::MertonJdFourier::new(sigma, lambda_, mu_j, sigma_j),
    })
  }
});

/// Fourier pricer for Kou’s double-exponential jump diffusion.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "KouFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyKouFourier {
  pub inner: crate::pricing::fourier::KouFourier,
}

model_methods!(PyKouFourier, {
  #[new]
  pub fn new(sigma: f64, lambda_: f64, p_up: f64, eta1: f64, eta2: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::KouFourier::new(sigma, lambda_, p_up, eta1, eta2),
    })
  }
});

/// Fourier pricer combining Heston volatility and lognormal jumps.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "BatesFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyBatesFourier {
  pub inner: crate::pricing::fourier::BatesFourier,
}

model_methods!(PyBatesFourier, {
  #[new]
  pub fn new(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    lambda_: f64,
    mu_j: f64,
    sigma_j: f64,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::BatesFourier::new(SvjParams::new(
        HestonParams::new(v0, kappa, theta, sigma, rho),
        lambda_,
        mu_j,
        sigma_j,
      )),
    })
  }
});

/// Carr–Madan Fourier inversion with an FFT grid and damping coefficient.
#[pyclass(dict, module = "stochastic_rs", name = "CarrMadanPricer")]
pub struct PyCarrMadanPricer {
  inner: crate::pricing::fourier::CarrMadanPricer,
}

#[pymethods]
impl PyCarrMadanPricer {
  /// FFT price from the selected characteristic function. Returns NaN outside its grid.
  #[pyo3(
    signature = (model, s, k, r, q, tau, option_type=Sides::call()),
    text_signature = "($self, model, s, k, r, q, tau, option_type='call')"
  )]
  fn price(
    &self,
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    s: Input,
    k: Input,
    r: Input,
    q: Input,
    tau: Input,
    option_type: Sides,
  ) -> PyResult<Py<PyAny>> {
    let model = Fourier(fourier_model(model)?);
    prices(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, side| match side {
        crate::OptionType::Call => self.inner.price_call(&model, s, k, r, q, tau),
        crate::OptionType::Put => self.inner.price_put(&model, s, k, r, q, tau),
      },
    )
  }

  #[new]
  #[pyo3(signature = (n=4096, alpha=0.75))]
  fn new(n: usize, alpha: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::CarrMadanPricer::new(n, alpha),
    })
  }

  /// Heston call price; `nan` for a strike outside the FFT grid (widen it with a larger `n`, or
  /// test the strike with `strike_in_grid_heston`).
  fn price_heston_call(
    &self,
    py: Python<'_>,
    model: &PyHestonFourier,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<f64> {
    detached(py, || self.inner.price_call(&model.inner, s, k, r, q, tau))
  }

  /// Price a Bates call. See `price_heston_call` for the NaN convention.
  fn price_bates_call(
    &self,
    py: Python<'_>,
    model: &PyBatesFourier,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<f64> {
    detached(py, || self.inner.price_call(&model.inner, s, k, r, q, tau))
  }

  /// Price a Kou call. See `price_heston_call` for the NaN convention.
  fn price_kou_call(
    &self,
    py: Python<'_>,
    model: &PyKouFourier,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<f64> {
    detached(py, || self.inner.price_call(&model.inner, s, k, r, q, tau))
  }

  /// Whether `k` lies in the FFT log-strike grid for this Heston model and market, to widen the
  /// grid before `price_heston_call` instead of meeting `NaN`.
  fn strike_in_grid_heston(
    &self,
    py: Python<'_>,
    model: &PyHestonFourier,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<bool> {
    detached(py, || {
      self.inner.strike_in_grid(&model.inner, s, k, r, q, tau)
    })
  }
}

/// NIG (Normal Inverse Gaussian) Lévy model for Fourier pricing: tail heaviness `alpha > 0`,
/// skewness `|beta| < alpha` and scale `delta > 0`.
#[pyclass(dict, module = "stochastic_rs", name = "NigFourier", from_py_object)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyNigFourier {
  pub inner: crate::pricing::fourier::NigFourier,
}

model_methods!(PyNigFourier, {
  #[new]
  pub fn new(alpha: f64, beta: f64, delta: f64) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      if alpha <= 0.0 {
        return Err(PyValueError::new_err("alpha must be > 0"));
      }
      if beta.abs() >= alpha {
        return Err(PyValueError::new_err("|beta| must be < alpha"));
      }
      if delta <= 0.0 {
        return Err(PyValueError::new_err("delta must be > 0"));
      }
      Ok(Self {
        inner: crate::pricing::fourier::NigFourier::new(alpha, beta, delta),
      })
    })?
  }
});

/// Fourier pricer for two independent Heston volatility factors.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "DoubleHestonFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyDoubleHestonFourier {
  pub inner: crate::pricing::fourier::DoubleHestonFourier,
}

model_methods!(PyDoubleHestonFourier, {
  #[new]
  pub fn new(
    v1_0: f64,
    kappa1: f64,
    theta1: f64,
    sigma1: f64,
    rho1: f64,
    v2_0: f64,
    kappa2: f64,
    theta2: f64,
    sigma2: f64,
    rho2: f64,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::DoubleHestonFourier::new(
        HestonParams::new(v1_0, kappa1, theta1, sigma1, rho1),
        HestonParams::new(v2_0, kappa2, theta2, sigma2, rho2),
      ),
    })
  }
});

/// Fourier pricer for Heston volatility with double-exponential jumps.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "HkdeFourier",
  skip_from_py_object
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PyHkdeFourier {
  pub inner: crate::pricing::fourier::HkdeFourier,
}

model_methods!(PyHkdeFourier, {
  #[new]
  pub fn new(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma: f64,
    rho: f64,
    lambda_: f64,
    p_up: f64,
    eta1: f64,
    eta2: f64,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::pricing::fourier::HkdeFourier::new(HkdeParams::new(
        HestonParams::new(v0, kappa, theta, sigma, rho),
        lambda_,
        p_up,
        eta1,
        eta2,
      )),
    })
  }
});

struct Fourier(Box<dyn FourierModelExt + Send + Sync>);
impl FourierModelExt for Fourier {
  fn chf(&self, t: f64, xi: num_complex::Complex64) -> num_complex::Complex64 {
    self.0.chf(t, xi)
  }

  fn cumulants(&self, t: f64) -> crate::pricing::fourier::Cumulants {
    self.0.cumulants(t)
  }
}

fn fourier_model(model: &Bound<'_, PyAny>) -> PyResult<Box<dyn FourierModelExt + Send + Sync>> {
  macro_rules! model_of {
    ($($wrapper:ty),+ $(,)?) => {{
      $(
        if let Ok(wrapper) = model.extract::<PyRef<'_, $wrapper>>() {
          return Ok(Box::new(wrapper.inner.clone()));
        }
      )+
      [$(<$wrapper as pyo3::PyClass>::NAME),+]
    }};
  }
  let names = model_of!(
    PyBsmFourier,
    PyHestonFourier,
    PyDoubleHestonFourier,
    PyBatesFourier,
    PyHkdeFourier,
    PyVarianceGammaFourier,
    PyCgmyFourier,
    PyMertonJdFourier,
    PyKouFourier,
    PyNigFourier,
    super::PyRoughHeston,
  );
  Err(PyTypeError::new_err(format!(
    "model must be one of the Fourier models ({}), got {}",
    names.join(", "),
    model.get_type().name()?
  )))
}

/// Fang-Oosterlee (2008) COS pricer; `n=None`, the default, adds terms until the chf has decayed.
/// `l` is their L: the range spans `l` cumulant standard deviations either side, 10 by default.
#[pyclass(dict, module = "stochastic_rs", name = "CosEngine")]
pub struct PyCosEngine {
  inner: crate::pricing::fourier::CosEngine,
}

#[pymethods]
impl PyCosEngine {
  #[new]
  #[pyo3(signature = (n=None, l=10.0))]
  fn new(n: Option<usize>, l: f64) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: match n {
        Some(n) => crate::pricing::fourier::CosEngine::new(n, l),
        None => crate::pricing::fourier::CosEngine::adaptive(l),
      },
    })
  }

  /// European option price from the selected characteristic function.
  #[pyo3(
    signature = (model, s, k, r, q, tau, option_type=Sides::call()),
    text_signature = "($self, model, s, k, r, q, tau, option_type='call')"
  )]
  fn price(
    &self,
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    s: Input,
    k: Input,
    r: Input,
    q: Input,
    tau: Input,
    option_type: Sides,
  ) -> PyResult<Py<PyAny>> {
    let model = fourier_model(model)?;
    prices(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, side| self.inner.price(model.as_ref(), s, k, r, q, tau, side),
    )
  }

  /// `price` at each strike of an array, bit for bit, on one pass over the characteristic function.
  #[pyo3(signature = (model, s, strikes, r, q, tau, option_type="call"))]
  fn price_strikes<'py>(
    &self,
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    s: f64,
    strikes: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
    r: f64,
    q: f64,
    tau: f64,
    option_type: &str,
  ) -> PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    let model = fourier_model(model)?;
    let option_type = parse_option_type(option_type)?;
    let strikes = strikes.as_array().to_owned();
    Ok(
      detached(py, || {
        self
          .inner
          .price_strikes(model.as_ref(), s, strikes.view(), r, q, tau, option_type)
      })?
      .into_pyarray(py),
    )
  }
}
