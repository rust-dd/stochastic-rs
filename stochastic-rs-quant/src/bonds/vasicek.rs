//! Vasicek zero-coupon bond: `theta` is the mean-reversion speed and `mu` the long-run mean, as
//! in the workspace's `Ou`, `Vasicek` process and `FouFit`.
//!
//! $$
//! dr_t=\theta(\mu-r_t)dt+\sigma dW_t
//! $$
//!
//! Reference: Vasicek (1977), equation (27), DOI 10.1016/0304-405X(77)90016-2.
use super::ou::integrated_drift;
use super::ou::loading;
use super::ou::variance_kernel;
use crate::traits::ShortRatePricer;

/// Vasicek parameters of `dR = θ(μ − R) dt + σ dW`; the short rate and the maturity are the query
/// of [`ShortRatePricer::zero_coupon_price`], so one `Vasicek` prices a maturity grid.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct Vasicek {
  /// Mean-reversion speed (κ in the SDE).
  pub theta: f64,
  /// Long-run mean of the short rate (the level `r_t` reverts to).
  pub mu: f64,
  /// Absolute (normal) volatility σ of the short rate.
  pub sigma: f64,
}

impl ShortRatePricer for Vasicek {
  fn zero_coupon_price(&self, r0: f64, tau: f64) -> f64 {
    self.log_discount(r0, tau).exp()
  }

  fn zero_yield(&self, r0: f64, tau: f64) -> f64 {
    if tau == 0.0 {
      return f64::NAN;
    }
    -self.log_discount(r0, tau) / tau
  }
}

impl Vasicek {
  fn log_discount(&self, r0: f64, tau: f64) -> f64 {
    assert!(tau >= 0.0, "tau must be non-negative (got {tau})");
    let b = loading(self.theta, tau);
    let drift = integrated_drift(self.theta, tau, b);
    let x = self.theta * tau;
    // Var ∫r = σ² ∫ B(u)² du. Scale by τ near zero and by 1/θ at large speeds.
    let (scale, kernel) = if x.abs() <= 1.0 {
      (self.sigma * tau, tau * variance_kernel(x, x))
    } else {
      (self.sigma / self.theta, drift - 0.5 * (self.theta * b) * b)
    };
    -r0 * b - self.mu * drift + 0.5 * scale * (scale * kernel)
  }

  /// Mean reversion speed, long-run short rate and absolute volatility, in that order.
  pub const fn new(theta: f64, mu: f64, sigma: f64) -> Self {
    Self { theta, mu, sigma }
  }

  /// `theta`, `mu` and `sigma` of a fractional OU fit. The bond formula assumes Brownian noise:
  /// for a fitted `H ≠ 0.5` the price is a Markov first-order approximation.
  pub fn from_fou_estimate(est: &stochastic_rs_stats::fou::FouFit) -> Self {
    Self {
      theta: est.theta,
      mu: est.mu,
      sigma: est.sigma,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn zcb_at_zero_tau_equals_one() {
    let v = Vasicek {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p = v.zero_coupon_price(0.05, 0.0);
    assert!((p - 1.0).abs() < 1e-12, "P(t,t)=1 violated: {p}");
  }

  #[test]
  fn zcb_decreases_with_rate() {
    let v = Vasicek {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p_low = v.zero_coupon_price(0.02, 1.0);
    let p_high = v.zero_coupon_price(0.08, 1.0);
    assert!(p_high < p_low, "ZCB should decrease with short rate");
  }

  #[test]
  fn zcb_positive_and_below_one() {
    let v = Vasicek {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p = v.zero_coupon_price(0.05, 5.0);
    assert!(p > 0.0 && p < 1.0, "ZCB out of range: {p}");
  }

  #[test]
  fn from_fou_estimate_maps_fields_directly() {
    let est = stochastic_rs_stats::fou::FouFit::from((0.5, 0.012, 0.035, 0.42));
    let v = Vasicek::from_fou_estimate(&est);
    assert_eq!(v.theta, 0.42);
    assert_eq!(v.mu, 0.035);
    assert_eq!(v.sigma, 0.012);
    let p = v.zero_coupon_price(0.04, 2.0);
    assert!(p > 0.0 && p < 1.0);
  }

  #[test]
  #[should_panic(expected = "tau must be non-negative")]
  fn zero_coupon_price_panics_on_negative_tau() {
    let v = Vasicek {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    v.zero_coupon_price(0.05, -1.0);
  }

  // Vasicek (1977), (27), evaluated at 150 decimal digits and in the Brownian limit.
  #[test]
  fn vasicek_prices_include_zero_and_weak_mean_reversion() {
    for (theta, tau, price) in [
      (1e-10, 1.0, 0.972064291360613),
      (0.3, 2.5, 0.9351851646530938),
      (0.0, 1.0, 0.9720642913612205),
      (1e20, 1.0, 0.9607894391523232),
    ] {
      let got = Vasicek::new(theta, 0.04, 0.1).zero_coupon_price(0.03, tau);
      assert!((got - price).abs() < 2e-15, "{theta}, {tau}: {got}");
    }
  }

  #[test]
  fn vasicek_yields_retain_exact_short_and_long_rate_limits() {
    let model = Vasicek::new(0.3, 0.04, 0.01);
    assert!((model.zero_yield(0.03, 1e-17) - 0.03).abs() < 1e-16);
    let limit = 0.04 - 0.5 * (0.01_f64 / 0.3).powi(2);
    assert!((model.zero_yield(0.03, 1e16) - limit).abs() < 1e-16);
  }
}
