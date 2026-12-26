//! A single expiry of the implied-volatility surface.

use crate::calibration::Calibrated;
use crate::vol_surface::ssvi;
use crate::vol_surface::svi;

/// A single maturity smile slice with market-observed data.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SmileSlice {
  /// Log-forward moneyness $k = \ln(K/F)$
  log_moneyness: Vec<f64>,
  /// Black implied volatility at each `log_moneyness` point.
  implied_vols: Vec<f64>,
  /// Total implied variance $w = \sigma^2 T$
  total_variance: Vec<f64>,
  /// Forward price
  forward: f64,
  /// Time to maturity in years.
  tau: f64,
}

impl SmileSlice {
  /// Build a smile from quotes in ascending log-moneyness order.
  /// Panics unless there is one volatility per coordinate. An empty slice is valid.
  pub fn new(log_moneyness: Vec<f64>, implied_vols: Vec<f64>, forward: f64, tau: f64) -> Self {
    assert!(
      implied_vols.len() == log_moneyness.len(),
      "implied_vols must satisfy `implied_vols.len() == log_moneyness.len()`, got {} and {}",
      implied_vols.len(),
      log_moneyness.len()
    );
    let total_variance = implied_vols.iter().map(|&iv| iv * iv * tau).collect();
    Self {
      log_moneyness,
      implied_vols,
      total_variance,
      forward,
      tau,
    }
  }

  /// Log-forward moneyness at each quote.
  pub fn log_moneyness(&self) -> &[f64] {
    &self.log_moneyness
  }

  /// Black implied volatilities in quote order.
  pub fn implied_vols(&self) -> &[f64] {
    &self.implied_vols
  }

  /// Total variance at each quote, computed as the squared volatility times the expiry.
  pub fn total_variance(&self) -> &[f64] {
    &self.total_variance
  }

  /// Forward price.
  pub fn forward(&self) -> f64 {
    self.forward
  }

  /// Time to maturity in years.
  pub fn tau(&self) -> f64 {
    self.tau
  }

  /// Supply ascending log-moneyness coordinates. Panics if the quote count changes.
  #[must_use]
  pub fn with_log_moneyness(self, log_moneyness: Vec<f64>) -> Self {
    Self::new(log_moneyness, self.implied_vols, self.forward, self.tau)
  }

  /// Recompute total variance for new quotes. Panics if the quote count changes.
  #[must_use]
  pub fn with_implied_vols(self, implied_vols: Vec<f64>) -> Self {
    Self::new(self.log_moneyness, implied_vols, self.forward, self.tau)
  }

  /// Change the forward at fixed log-moneyness coordinates.
  #[must_use]
  pub fn with_forward(mut self, forward: f64) -> Self {
    self.forward = forward;
    self
  }

  /// Recompute total variance for the new expiry.
  #[must_use]
  pub fn with_tau(self, tau: f64) -> Self {
    Self::new(self.log_moneyness, self.implied_vols, self.forward, tau)
  }

  /// Fit SVI raw parameters to this smile slice.
  pub fn fit_svi(
    &self,
    initial: Option<svi::SviRawParams<f64>>,
  ) -> Calibrated<svi::SviRawParams<f64>> {
    svi::calibrate_svi(&self.log_moneyness, &self.total_variance, initial)
  }

  /// Convert to an SSVI slice using the ATM total variance from the data.
  ///
  /// ATM total variance $\theta$ is interpolated at $k = 0$.
  pub fn to_ssvi_slice(&self) -> ssvi::SsviSlice<f64> {
    let theta = self.atm_total_variance();
    ssvi::SsviSlice {
      log_moneyness: self.log_moneyness.clone(),
      total_variance: self.total_variance.clone(),
      theta,
    }
  }

  /// ATM total variance (`k = 0`): interpolated between the adjacent points, or extrapolated from
  /// the two innermost ones for a one-sided smile, since an endpoint would bias SSVI's $\theta_t$.
  pub(in crate::vol_surface) fn atm_total_variance(&self) -> f64 {
    let n = self.log_moneyness.len();
    if n == 0 {
      return 0.0;
    }
    if n == 1 {
      return self.total_variance[0];
    }

    let idx = self.log_moneyness.partition_point(|&k| k < 0.0);

    if idx == 0 {
      // All strikes are k > 0 (one-sided OTM-call / ITM-put).
      // Extrapolate linearly to k=0 using the two innermost (smallest k) points.
      let k0 = self.log_moneyness[0];
      let k1 = self.log_moneyness[1];
      let w0 = self.total_variance[0];
      let w1 = self.total_variance[1];
      if (k1 - k0).abs() < 1e-14 {
        return w0;
      }
      let slope = (w1 - w0) / (k1 - k0);
      return w0 + slope * (0.0 - k0);
    }
    if idx >= n {
      // All strikes are k < 0 (one-sided ITM-call / OTM-put).
      // Extrapolate linearly to k=0 using the two innermost (largest k) points.
      let k0 = self.log_moneyness[n - 2];
      let k1 = self.log_moneyness[n - 1];
      let w0 = self.total_variance[n - 2];
      let w1 = self.total_variance[n - 1];
      if (k1 - k0).abs() < 1e-14 {
        return w1;
      }
      let slope = (w1 - w0) / (k1 - k0);
      return w1 + slope * (0.0 - k1);
    }

    let k0 = self.log_moneyness[idx - 1];
    let k1 = self.log_moneyness[idx];
    let w0 = self.total_variance[idx - 1];
    let w1 = self.total_variance[idx];

    if (k1 - k0).abs() < 1e-14 {
      return w0;
    }

    let alpha = (0.0 - k0) / (k1 - k0);
    w0 * (1.0 - alpha) + w1 * alpha
  }
}
