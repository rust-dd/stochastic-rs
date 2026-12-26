use jiff::civil::Date;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::curves::PyDiscountCurve;
use super::survival::survival_input;
use crate::credit::index::CdsIndex;
use crate::credit::index::IndexName;
use crate::credit::tranche::CdoTranche;
use crate::credit::tranche::PoolName;

fn parse_date(s: &str) -> PyResult<Date> {
  Date::strptime("%Y-%m-%d", s)
    .map_err(|e| PyValueError::new_err(format!("date '{s}' must be YYYY-MM-DD: {e}")))
}

/// Untranched CDS index on a running coupon; each name carries a flat hazard
/// rate or a `SurvivalCurve`.
#[pyclass(dict, module = "stochastic_rs", name = "CdsIndex")]
pub struct PyCdsIndex {
  inner: CdsIndex,
}

#[pymethods]
impl PyCdsIndex {
  /// `names` are `(weight, recovery, hazard)` triplets — `hazard` a flat rate
  /// or a `SurvivalCurve` — with weights summing to one; dates are `YYYY-MM-DD`.
  #[new]
  #[pyo3(signature = (names, coupon, notional, effective_date, maturity_date))]
  fn new(
    names: Vec<(f64, f64, Bound<'_, PyAny>)>,
    coupon: f64,
    notional: f64,
    effective_date: &str,
    maturity_date: &str,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let names = names
        .into_iter()
        .map(|(weight, recovery, hazard)| {
          Ok(IndexName {
            weight,
            recovery,
            survival: survival_input(&hazard)?,
          })
        })
        .collect::<PyResult<Vec<_>>>()?;
      Ok(Self {
        inner: CdsIndex::new(
          names,
          coupon,
          notional,
          parse_date(effective_date)?,
          parse_date(maturity_date)?,
        ),
      })
    })?
  }

  /// `(protection_leg, premium_leg, risky_annuity, fair_spread, net_npv)` from the buyer's side.
  fn valuation(
    &self,
    py: Python<'_>,
    valuation_date: &str,
    discount: &PyDiscountCurve,
  ) -> PyResult<(f64, f64, f64, f64, f64)> {
    let date = parse_date(valuation_date)?;
    let v = super::query::detached(py, || self.inner.valuation(date, &discount.inner))?;
    Ok((
      v.protection_leg_npv,
      v.premium_leg_npv,
      v.risky_annuity,
      v.fair_spread,
      v.net_npv,
    ))
  }

  fn fair_spread(
    &self,
    py: Python<'_>,
    valuation_date: &str,
    discount: &PyDiscountCurve,
  ) -> PyResult<f64> {
    let date = parse_date(valuation_date)?;
    super::query::detached(py, || self.inner.fair_spread(date, &discount.inner))
  }

  /// ISDA standard-model upfront for a quoted spread (recovery 40 % by default).
  #[pyo3(signature = (valuation_date, discount, quoted_spread, recovery=0.4))]
  fn isda_upfront(
    &self,
    py: Python<'_>,
    valuation_date: &str,
    discount: &PyDiscountCurve,
    quoted_spread: f64,
    recovery: f64,
  ) -> PyResult<f64> {
    let date = parse_date(valuation_date)?;
    super::query::detached(py, || {
      self
        .inner
        .isda_upfront(date, &discount.inner, quoted_spread, recovery)
    })
  }
}

/// Synthetic CDO tranche under the one-factor Gaussian copula; each pool
/// name carries a flat hazard rate or a `SurvivalCurve`.
#[pyclass(dict, module = "stochastic_rs", name = "CdoTranche")]
pub struct PyCdoTranche {
  inner: CdoTranche,
  pool: Vec<PoolName>,
}

#[pymethods]
impl PyCdoTranche {
  /// `pool` entries are `(weight, recovery, hazard)` — `hazard` a flat rate or
  /// a `SurvivalCurve`; `payment_times` in years.
  #[new]
  #[pyo3(signature = (pool, attachment, detachment, spread, payment_times, correlation, accrual=1.0, quadrature_nodes=40, loss_buckets=400))]
  fn new(
    pool: Vec<(f64, f64, Bound<'_, PyAny>)>,
    attachment: f64,
    detachment: f64,
    spread: f64,
    payment_times: Vec<f64>,
    correlation: f64,
    accrual: f64,
    quadrature_nodes: usize,
    loss_buckets: usize,
  ) -> PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| -> PyResult<Self> {
      let pool = pool
        .into_iter()
        .map(|(weight, recovery, hazard)| {
          Ok(PoolName {
            weight,
            recovery,
            survival: survival_input(&hazard)?,
          })
        })
        .collect::<PyResult<Vec<_>>>()?;
      Ok(Self {
        inner: CdoTranche::new(
          attachment,
          detachment,
          spread,
          payment_times,
          accrual,
          correlation,
        )
        .with_resolution(quadrature_nodes, loss_buckets),
        pool,
      })
    })?
  }

  /// Expected tranche loss at `t` per unit of pool notional.
  fn expected_tranche_loss(&self, py: Python<'_>, t: f64) -> PyResult<f64> {
    super::query::detached(py, || self.inner.expected_tranche_loss(&self.pool, t))
  }

  /// Pool loss distribution on the grid `k / loss_buckets` at `t`.
  fn loss_distribution(&self, py: Python<'_>, t: f64) -> PyResult<Vec<f64>> {
    super::query::detached(py, || self.inner.loss_distribution(&self.pool, t))
  }

  /// `(protection_leg, risky_annuity, premium_leg, fair_spread, upfront)` per unit of pool
  /// notional.
  fn valuation(
    &self,
    py: Python<'_>,
    discount: &PyDiscountCurve,
  ) -> PyResult<(f64, f64, f64, f64, f64)> {
    let v = super::query::detached(py, || self.inner.valuation(&self.pool, &discount.inner))?;
    Ok((
      v.protection_leg,
      v.risky_annuity,
      v.premium_leg,
      v.fair_spread,
      v.upfront,
    ))
  }

  /// Vasicek large-pool expected tranche loss for a homogeneous pool with
  /// default probability `p` and loss-given-default `lgd`.
  fn large_pool_expected_tranche_loss(&self, py: Python<'_>, p: f64, lgd: f64) -> PyResult<f64> {
    super::query::detached(py, || self.inner.large_pool_expected_tranche_loss(p, lgd))
  }
}
