use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Optimal trade schedule under linear price impact and a risk penalty.
#[pyclass(dict, module = "stochastic_rs", name = "AlmgrenChrissPlan")]
pub struct PyAlmgrenChrissPlan {
  inner: crate::microstructure::almgren_chriss::AlmgrenChrissPlan<f64>,
}

#[pymethods]
impl PyAlmgrenChrissPlan {
  /// Compute the Almgren-Chriss optimal-execution schedule.
  /// `direction`: "sell" (default) or "buy".
  #[new]
  #[pyo3(signature = (
    total_shares, horizon, n_intervals, volatility, gamma_, eta, lambda_,
    epsilon=0.0, direction="sell"
  ))]
  fn new(
    py: Python<'_>,
    total_shares: f64,
    horizon: f64,
    n_intervals: usize,
    volatility: f64,
    gamma_: f64,
    eta: f64,
    lambda_: f64,
    epsilon: f64,
    direction: &str,
  ) -> PyResult<Self> {
    super::query::detached(py, || -> PyResult<Self> {
      use crate::microstructure::almgren_chriss::AlmgrenChrissParams;
      use crate::microstructure::almgren_chriss::optimal_execution;
      use crate::order_book::Side;
      let dir = match direction.to_ascii_lowercase().as_str() {
        "sell" => Side::Sell,
        "buy" => Side::Buy,
        o => {
          return Err(PyValueError::new_err(format!(
            "direction must be 'sell' or 'buy', got '{o}'"
          )));
        }
      };
      let params = AlmgrenChrissParams::new(
        dir,
        total_shares,
        horizon,
        n_intervals,
        volatility,
        gamma_,
        eta,
        lambda_,
      )
      .with_epsilon(epsilon);
      Ok(Self {
        inner: optimal_execution(&params),
      })
    })?
  }

  fn inventory<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.inventory.clone().into_pyarray(py)
  }

  fn trades<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.trades.clone().into_pyarray(py)
  }

  fn rates<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    self.inner.rates.clone().into_pyarray(py)
  }

  #[getter]
  fn kappa(&self) -> f64 {
    self.inner.kappa
  }

  #[getter]
  fn expected_cost(&self) -> f64 {
    self.inner.expected_cost
  }

  #[getter]
  fn variance(&self) -> f64 {
    self.inner.variance
  }

  fn risk_adjusted_cost(&self, lambda_: f64) -> f64 {
    self.inner.risk_adjusted_cost(lambda_)
  }
}

/// Single-period Kyle equilibrium for informed trading with noise orders.
#[pyclass(dict, module = "stochastic_rs", name = "KyleEquilibrium")]
pub struct PyKyleEquilibrium {
  inner: crate::microstructure::kyle::KyleEquilibrium<f64>,
}

#[pymethods]
impl PyKyleEquilibrium {
  /// Single-period Kyle (1985) equilibrium.
  #[new]
  fn new(prior_variance: f64, noise_variance: f64) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::microstructure::kyle::single_period_kyle(prior_variance, noise_variance),
    })
  }

  #[getter]
  fn beta(&self) -> f64 {
    self.inner.beta
  }

  /// Kyle's lambda (price-impact coefficient).
  #[getter]
  fn lambda_(&self) -> f64 {
    self.inner.lambda
  }

  #[getter]
  fn posterior_variance(&self) -> f64 {
    self.inner.posterior_variance
  }

  #[getter]
  fn expected_profit(&self) -> f64 {
    self.inner.expected_profit
  }
}

/// Solve the multi-auction Kyle model for a given prior and noise variance.
#[pyfunction]
#[pyo3(signature = (prior_variance, noise_variance_per_round, n_periods))]
pub fn multi_period_kyle(
  py: Python<'_>,
  prior_variance: f64,
  noise_variance_per_round: f64,
  n_periods: usize,
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
  super::query::detached(py, || {
    let v = crate::microstructure::kyle::multi_period_kyle(
      prior_variance,
      noise_variance_per_round,
      n_periods,
    );
    v.into_iter()
      .map(|e| (e.beta, e.lambda, e.posterior_variance, e.expected_profit))
      .collect()
  })
}

/// Estimate the Roll spread from the autocovariance of price changes.
#[pyfunction]
pub fn roll_spread<'py>(
  py: Python<'py>,
  prices: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
) -> PyResult<f64> {
  let prices = prices.as_array().to_owned();
  super::query::detached(py, || {
    crate::microstructure::spread::roll_spread(prices.view())
  })
}

/// Compute effective spreads from trade prices and matching midpoint quotes.
#[pyfunction]
pub fn effective_spread<'py>(
  py: Python<'py>,
  trade_price: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
  mid: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
) -> PyResult<f64> {
  let trade_price = trade_price.as_array().to_owned();
  let mid = mid.as_array().to_owned();
  super::query::detached(py, || {
    crate::microstructure::spread::effective_spread(trade_price.view(), mid.view())
  })
}

/// Estimate the bid–ask spread from consecutive high and low prices.
#[pyfunction]
pub fn corwin_schultz_spread<'py>(
  py: Python<'py>,
  high: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
  low: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
) -> PyResult<f64> {
  let high = high.as_array().to_owned();
  let low = low.as_array().to_owned();
  super::query::detached(py, || {
    crate::microstructure::spread::corwin_schultz_spread(high.view(), low.view())
  })
}

/// Evaluate price impact from a sequence of signed trades and a decay kernel.
#[pyfunction]
#[pyo3(signature = (signed_volumes, kernel="powerlaw", g0=1.0, beta=0.5))]
pub fn propagator_price_impact<'py>(
  py: Python<'py>,
  signed_volumes: numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>,
  kernel: &str,
  g0: f64,
  beta: f64,
) -> PyResult<f64> {
  use crate::microstructure::impact::ImpactKernel;
  let k = match kernel.to_ascii_lowercase().as_str() {
    "powerlaw" | "power_law" => ImpactKernel::<f64>::PowerLaw,
    "exponential" | "exp" => ImpactKernel::<f64>::Exponential,
    o => {
      return Err(PyValueError::new_err(format!(
        "kernel must be 'powerlaw' or 'exponential', got '{o}'"
      )));
    }
  };
  let signed_volumes = signed_volumes.as_array().to_owned();
  super::query::detached(py, || {
    crate::microstructure::impact::propagator_price_impact(signed_volumes.view(), k, g0, beta)
  })
}

/// The trades an order makes, `(price, size, taker id, maker id)` each.
type Fills = Vec<(f64, f64, u64, u64)>;

/// One side of the book, `(price, total size)` per level.
type Levels = Vec<(f64, f64)>;

/// Limit order book — supports add / cancel / market-order execution.
#[pyclass(dict, module = "stochastic_rs", name = "OrderBook")]
pub struct PyOrderBook {
  inner: crate::order_book::OrderBook,
}

fn check_size(size: f64) -> PyResult<()> {
  if !(size.is_finite() && size > 0.0) {
    return Err(PyValueError::new_err("size must be finite and positive"));
  }
  Ok(())
}

fn parse_side(s: &str) -> PyResult<crate::order_book::Side> {
  match s.to_ascii_lowercase().as_str() {
    "buy" | "b" | "bid" => Ok(crate::order_book::Side::Buy),
    "sell" | "s" | "ask" | "offer" => Ok(crate::order_book::Side::Sell),
    o => Err(PyValueError::new_err(format!(
      "side must be 'buy' or 'sell', got '{o}'"
    ))),
  }
}

type RestingOrder = (u64, bool, f64, f64, u128);

#[pymethods]
impl PyOrderBook {
  fn _snapshot(&self) -> (u64, Vec<RestingOrder>) {
    let (id, orders) = self.inner.snapshot();
    let rows = orders
      .map(|o| {
        (
          o.id,
          matches!(o.side, crate::order_book::Side::Buy),
          o.price,
          o.size,
          o.timestamp,
        )
      })
      .collect();
    (id, rows)
  }

  #[staticmethod]
  fn _from_snapshot(next_id: u64, rows: Vec<RestingOrder>) -> PyResult<Self> {
    use crate::order_book::{Order, OrderBook, Side};
    let orders = rows
      .into_iter()
      .map(|(id, buy, price, size, ts)| {
        Order::new(
          id,
          if buy { Side::Buy } else { Side::Sell },
          price,
          size,
          ts,
        )
      })
      .collect();
    let inner = OrderBook::from_snapshot(next_id, orders)
      .ok_or_else(|| PyValueError::new_err("invalid order book snapshot"))?;
    Ok(Self { inner })
  }

  #[new]
  fn new() -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| Self {
      inner: crate::order_book::OrderBook::new(),
    })
  }

  /// Add a limit order. Returns
  /// `(order_id, [(price, size, taker_id, maker_id)] of immediate fills)`.
  fn add_order(&mut self, side: &str, price: f64, size: f64) -> PyResult<(u64, Fills)> {
    let s = parse_side(side)?;
    check_size(size)?;
    if !price.is_finite() {
      return Err(PyValueError::new_err("price must be finite"));
    }
    let placed = self.inner.add_order(s, price, size);
    Ok((
      placed.order_id,
      placed
        .trades
        .into_iter()
        .map(|t| (t.price, t.size, t.taker_id, t.maker_id))
        .collect(),
    ))
  }

  /// Execute a market order. Returns `(taker_id, [trades], remaining_unfilled_size)`.
  fn execute_order(&mut self, side: &str, size: f64) -> PyResult<(u64, Fills, f64)> {
    let s = parse_side(side)?;
    check_size(size)?;
    let filled = self.inner.execute_order(s, size);
    Ok((
      filled.order_id,
      filled
        .trades
        .into_iter()
        .map(|t| (t.price, t.size, t.taker_id, t.maker_id))
        .collect(),
      filled.unfilled,
    ))
  }

  fn cancel_order(&mut self, id: u64) -> bool {
    self.inner.cancel_order(id)
  }

  fn best_bid(&self) -> Option<(f64, f64)> {
    self.inner.best_bid().map(|l| (l.price, l.size))
  }

  fn best_ask(&self) -> Option<(f64, f64)> {
    self.inner.best_ask().map(|l| (l.price, l.size))
  }

  fn mid(&self) -> Option<f64> {
    self.inner.mid()
  }

  fn spread(&self) -> Option<f64> {
    self.inner.spread()
  }

  /// Returns `(bids, asks)` where each side is `[(price, total_size)]`.
  fn depth(&self) -> (Levels, Levels) {
    let side = |levels: Vec<crate::order_book::Level>| {
      levels.into_iter().map(|l| (l.price, l.size)).collect()
    };
    let depth = self.inner.depth();
    (side(depth.bids), side(depth.asks))
  }
}
