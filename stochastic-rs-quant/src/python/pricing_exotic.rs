use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use stochastic_rs_distributions::python::value_error_on_panic;

use super::query::Input;
use super::query::Sides;
use super::query::detached;
use super::query::prices;
use crate::pricing::barrier::BarrierPricer;
use crate::pricing::barrier::BarrierType;
use crate::pricing::barrier::DoubleBarrierPricer;
use crate::pricing::chooser::ChooserPricer;
use crate::pricing::cliquet::CliquetPricer;
use crate::pricing::compound::CompoundPricer;
use crate::pricing::compound::CompoundType;
use crate::pricing::exotic::BarrierOption;
use crate::pricing::exotic::ChooserOption;
use crate::pricing::exotic::CliquetOption;
use crate::pricing::exotic::CompoundOption;
use crate::pricing::exotic::DoubleBarrierOption;
use crate::pricing::exotic::LookbackOption;
use crate::pricing::heston::HestonParams;
use crate::pricing::lookback::LookbackPricer;
use crate::pricing::variance_swap::VarianceSwapPricer;

pub(super) fn parse_barrier_type(name: &str) -> PyResult<BarrierType> {
  Ok(match name.to_ascii_lowercase().as_str() {
    "up_in" | "ui" | "upandin" => BarrierType::UpAndIn,
    "up_out" | "uo" | "upandout" => BarrierType::UpAndOut,
    "down_in" | "di" | "downandin" => BarrierType::DownAndIn,
    "down_out" | "do" | "downandout" => BarrierType::DownAndOut,
    other => {
      return Err(PyValueError::new_err(format!(
        "barrier_type must be one of up_in/up_out/down_in/down_out, got '{other}'"
      )));
    }
  })
}

/// Single barrier with a rebate in cash units.
#[pyclass(dict, module = "stochastic_rs", name = "BarrierPricer", frozen)]
pub struct PyBarrierPricer {
  inner: BarrierPricer,
  h: f64,
  barrier_type: BarrierType,
  rebate: f64,
}

#[pymethods]
impl PyBarrierPricer {
  #[new]
  #[pyo3(signature = (sigma, h, barrier_type, rebate=0.0))]
  fn new(sigma: f64, h: f64, barrier_type: &str, rebate: f64) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| BarrierPricer::new(sigma))?,
      h,
      barrier_type: parse_barrier_type(barrier_type)?,
      rebate,
    })
  }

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
    prices(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, option_type| {
        self.inner.price(
          &BarrierOption::new(k, self.h, self.rebate, self.barrier_type, option_type),
          s,
          r,
          q,
          tau,
        )
      },
    )
  }
}

/// Double knock-out between lower and upper barriers.
#[pyclass(dict, module = "stochastic_rs", name = "DoubleBarrierPricer", frozen)]
pub struct PyDoubleBarrierPricer {
  inner: DoubleBarrierPricer,
  h_upper: f64,
  h_lower: f64,
}

#[pymethods]
impl PyDoubleBarrierPricer {
  #[new]

  fn new(sigma: f64, h_upper: f64, h_lower: f64) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| DoubleBarrierPricer::new(sigma))?,
      h_upper,
      h_lower,
    })
  }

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
    prices(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, option_type| {
        self.inner.price(
          &DoubleBarrierOption::new(k, self.h_lower, self.h_upper, option_type),
          s,
          r,
          q,
          tau,
        )
      },
    )
  }
}

/// Floating-strike lookback with optional running extrema.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "FloatingLookbackPricer",
  frozen
)]
pub struct PyFloatingLookbackPricer {
  inner: LookbackPricer,
  s_min: Option<f64>,
  s_max: Option<f64>,
}

#[pymethods]
impl PyFloatingLookbackPricer {
  #[new]
  #[pyo3(signature = (sigma, s_min=None, s_max=None))]
  fn new(sigma: f64, s_min: Option<f64>, s_max: Option<f64>) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| LookbackPricer::new(sigma))?,
      s_min,
      s_max,
    })
  }

  #[pyo3(
    signature = (s, r, q, tau, option_type=Sides::call()),
    text_signature = "($self, s, r, q, tau, option_type='call')"
  )]
  fn price(
    &self,
    py: Python<'_>,
    s: Input,
    r: Input,
    q: Input,
    tau: Input,
    option_type: Sides,
  ) -> PyResult<Py<PyAny>> {
    prices(
      py,
      [s, Input::constant(0.0), r, q, tau],
      option_type,
      |s, _, r, q, tau, option_type| {
        self.inner.price(
          &LookbackOption::new(None, self.s_min, self.s_max, option_type),
          s,
          r,
          q,
          tau,
        )
      },
    )
  }
}

/// Fixed-strike lookback with optional running extrema.
#[pyclass(dict, module = "stochastic_rs", name = "FixedLookbackPricer", frozen)]
pub struct PyFixedLookbackPricer {
  inner: LookbackPricer,
  s_min: Option<f64>,
  s_max: Option<f64>,
}

#[pymethods]
impl PyFixedLookbackPricer {
  #[new]
  #[pyo3(signature = (sigma, s_min=None, s_max=None))]
  fn new(sigma: f64, s_min: Option<f64>, s_max: Option<f64>) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| LookbackPricer::new(sigma))?,
      s_min,
      s_max,
    })
  }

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
    prices(
      py,
      [s, k, r, q, tau],
      option_type,
      |s, k, r, q, tau, option_type| {
        self.inner.price(
          &LookbackOption::new(Some(k), self.s_min, self.s_max, option_type),
          s,
          r,
          q,
          tau,
        )
      },
    )
  }
}

/// Choose a put or call at choice_time, in years from today.
#[pyclass(dict, module = "stochastic_rs", name = "SimpleChooserPricer", frozen)]
pub struct PySimpleChooserPricer {
  inner: ChooserPricer,
  choice_time: f64,
}

#[pymethods]
impl PySimpleChooserPricer {
  #[new]

  fn new(sigma: f64, choice_time: f64) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| ChooserPricer::new(sigma))?,
      choice_time,
    })
  }

  fn price(
    &self,
    py: Python<'_>,
    s: Input,
    k: Input,
    r: Input,
    q: Input,
    tau: Input,
  ) -> PyResult<Py<PyAny>> {
    prices(
      py,
      [s, k, r, q, tau],
      Sides::call(),
      |s, k, r, q, tau, _| {
        self
          .inner
          .price_simple(&ChooserOption::new(k, self.choice_time), s, r, q, tau)
      },
    )
  }
}

/// Option on another option, with the inner strike and expiry supplied at pricing.
#[pyclass(dict, module = "stochastic_rs", name = "CompoundPricer", frozen)]
pub struct PyCompoundPricer {
  inner: CompoundPricer,
  outer_strike: f64,
  outer_tau: f64,
  compound_type: CompoundType,
}

#[pymethods]
impl PyCompoundPricer {
  #[new]

  fn new(sigma: f64, outer_strike: f64, outer_tau: f64, compound_type: &str) -> PyResult<Self> {
    let compound_type = match compound_type.to_ascii_lowercase().as_str() {
      "call_on_call" | "coc" => CompoundType::CallOnCall,
      "call_on_put" | "cop" => CompoundType::CallOnPut,
      "put_on_call" | "poc" => CompoundType::PutOnCall,
      "put_on_put" | "pop" => CompoundType::PutOnPut,
      o => {
        return Err(PyValueError::new_err(format!(
          "compound_type must be one of call_on_call/call_on_put/put_on_call/put_on_put, got '{o}'"
        )));
      }
    };

    Ok(Self {
      inner: value_error_on_panic(|| CompoundPricer::new(sigma))?,
      outer_strike,
      outer_tau,
      compound_type,
    })
  }

  fn price(
    &self,
    py: Python<'_>,
    s: Input,
    k: Input,
    r: Input,
    q: Input,
    tau: Input,
  ) -> PyResult<Py<PyAny>> {
    prices(
      py,
      [s, k, r, q, tau],
      Sides::call(),
      |s, k, r, q, tau, _| {
        self.inner.price(
          &CompoundOption::new(self.outer_strike, self.outer_tau, k, self.compound_type),
          s,
          r,
          q,
          tau,
        )
      },
    )
  }
}

/// Equal-period returns with optional local caps and floors.
#[pyclass(dict, module = "stochastic_rs", name = "CliquetPricer", frozen)]
pub struct PyCliquetPricer {
  inner: CliquetPricer,
  contract: CliquetOption,
}

#[pymethods]
impl PyCliquetPricer {
  #[new]
  #[pyo3(signature = (sigma, notional, m, local_floor=None, local_cap=None))]
  fn new(
    sigma: f64,
    notional: f64,
    m: usize,
    local_floor: Option<f64>,
    local_cap: Option<f64>,
  ) -> PyResult<Self> {
    Ok(Self {
      inner: value_error_on_panic(|| CliquetPricer::new(sigma))?,
      contract: CliquetOption::new(notional, m, local_floor, local_cap, None, None),
    })
  }

  fn price(&self, py: Python<'_>, r: Input, q: Input, tau: Input) -> PyResult<Py<PyAny>> {
    prices(
      py,
      [Input::constant(0.0), Input::constant(0.0), r, q, tau],
      Sides::call(),
      |_, _, r, q, tau, _| self.inner.price(&self.contract, r, q, tau),
    )
  }
}

/// Fair variance strikes from a diffusion model or a strip of OTM option prices.
#[pyclass(dict, module = "stochastic_rs", name = "VarianceSwapPricer", frozen)]
#[non_exhaustive]
pub struct PyVarianceSwapPricer;

#[pymethods]
impl PyVarianceSwapPricer {
  #[new]
  fn new() -> Self {
    Self
  }

  #[staticmethod]
  fn forward(s: f64, r: f64, q: f64, tau: f64) -> f64 {
    s * ((r - q) * tau).exp()
  }

  #[staticmethod]
  fn fair_strike_bsm(sigma: f64) -> f64 {
    VarianceSwapPricer::fair_strike_bsm(sigma)
  }

  #[staticmethod]
  fn fair_strike_heston(v0: f64, kappa: f64, theta: f64, tau: f64) -> PyResult<f64> {
    value_error_on_panic(|| {
      let params = HestonParams::from_array([v0, kappa, theta, 0.0, 0.0]);
      VarianceSwapPricer::fair_strike_heston(&params, tau)
    })
  }

  #[staticmethod]
  fn fair_strike_replication(
    py: Python<'_>,
    strikes: Vec<f64>,
    otm_prices: Vec<f64>,
    s: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> PyResult<f64> {
    detached(py, || {
      VarianceSwapPricer::fair_strike_replication(&strikes, &otm_prices, s, r, q, tau)
    })
  }
}
