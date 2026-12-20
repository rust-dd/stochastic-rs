//! Variogram-ratio (p-power) fractal dimension from the lag-1 and lag-2 variograms.
//!
//! $$
//! V_p(l) = \frac{1}{2(N - l)} \sum_{i=l}^{N-1} |X_i - X_{i-l}|^p,
//! \quad
//! D = 2 - \frac{1}{p} \cdot \frac{\log V_p(2) - \log V_p(1)}{\log 2}.
//! $$
//! Reference: Constantine & Hall (1994), JRSS B 56(1), 97-113, 10.1111/j.2517-6161.1994.tb01963.x

use std::f64::consts::LN_2;

use ndarray::ArrayView1;

use super::FdDiagnostic;
use super::FdFit;
use super::FractalDimEstimator;
use crate::StatsError;
use crate::hurst::to_f64_vec;
use crate::input::reject_constant;
use crate::stationarity::common::in_data_units;
use crate::stationarity::common::unit_scaled;
use crate::traits::FloatExt;

/// Variogram-ratio fractal-dimension estimator.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Variogram {
  /// p-norm of the variogram (`p > 0`).  Defaults to 2.0.
  pub p: f64,
}

impl Default for Variogram {
  fn default() -> Self {
    Self { p: 2.0 }
  }
}

impl Variogram {
  /// Uses absolute increments raised to the supplied power.
  #[must_use]
  pub fn new(p: f64) -> Self {
    Self { p }
  }

  /// Sets the power applied to absolute increments at lags one and two.
  #[must_use]
  pub fn with_p(mut self, p: f64) -> Self {
    self.p = p;
    self
  }
}

impl<T: FloatExt> FractalDimEstimator<T> for Variogram {
  fn estimate(&self, x: ArrayView1<T>) -> Result<FdFit<T>, StatsError> {
    let nobs = x.len();
    if !(self.p.is_finite() && self.p > 0.0) {
      return Err(StatsError::InvalidParameter {
        name: "p",
        value: self.p,
        constraint: "p > 0",
      });
    }
    let p_t = T::from_f64_fast(self.p);
    let (d, v1, v2) = compute_with_diagnostic::<T>(x, p_t)?;
    Ok(FdFit {
      d: T::from_f64_fast(d),
      nobs,
      diagnostic: FdDiagnostic::VariogramRatio {
        v_short: T::from_f64_fast(v1),
        v_long: T::from_f64_fast(v2),
      },
    })
  }
}

/// `(d, V₁, V₂)`; `Err` below 3 points, for a non-positive `p`, or when the lag-1 or lag-2
/// variogram is non-finite or zero (a constant path).
fn compute_with_diagnostic<T: FloatExt>(
  x: ArrayView1<T>,
  p: T,
) -> Result<(f64, f64, f64), StatsError> {
  if x.len() < 3 {
    return Err(StatsError::InsufficientData {
      needed: 3,
      got: x.len(),
    });
  }

  let p_f64 = p.to_f64().unwrap();
  if !(p_f64 > 0.0 && p_f64.is_finite()) {
    return Err(StatsError::InvalidParameter {
      name: "p",
      value: p_f64,
      constraint: "p > 0",
    });
  }
  reject_constant(&to_f64_vec(x), "constant or zero-variance path")?;
  let (scaled, unit) = unit_scaled(to_f64_vec(x));
  let x = ArrayView1::from(&scaled);

  let sum1: f64 = (1..x.len())
    .map(|i| {
      let d = x[i] - x[i - 1];
      d.abs().powf(p_f64)
    })
    .sum();
  let sum2: f64 = (2..x.len())
    .map(|i| {
      let d = x[i] - x[i - 2];
      d.abs().powf(p_f64)
    })
    .sum();

  let n = x.len();
  let v1 = sum1 / (2.0 * (n - 1) as f64);
  let v2 = sum2 / (2.0 * (n - 2) as f64);
  if !(v1.is_finite() && v2.is_finite() && v1 > 0.0 && v2 > 0.0) {
    return Err(StatsError::DegenerateData("constant or zero-variance path"));
  }

  let d = 2.0 - (1.0 / p_f64) * ((v2.ln() - v1.ln()) / LN_2);
  let in_units = |v: f64| in_data_units(v, unit, p_f64);
  Ok((d, in_units(v1)?, in_units(v2)?))
}
