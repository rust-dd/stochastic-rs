//! CIR zero-coupon bond: `theta` is the mean-reversion speed and `mu` the long-run mean (κ and θ
//! in the reference).
//!
//! $$
//! dr_t=\theta(\mu-r_t)dt+\sigma\sqrt{r_t}\\,dW_t
//! $$
//!
//! Reference: Brigo & Mercurio (2007), "Interest Rate Models: Theory and Practice", §3.2.3
//! Reference: Cox, Ingersoll and Ross (1985), equation (23), DOI 10.2307/1911242.
use super::ou::integrated_drift;
use super::ou::loading;
use crate::traits::ShortRatePricer;

/// CIR parameters of `dR = θ(μ − R) dt + σ √R dW`; the short rate and the maturity are the query
/// of [`ShortRatePricer::zero_coupon_price`], so one `Cir` prices a maturity grid.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct Cir {
  /// Mean-reversion speed (κ in the Brigo SDE).
  pub theta: f64,
  /// Long-run mean of the short rate (the level `r_t` reverts to; θ in Brigo).
  pub mu: f64,
  /// Volatility σ of the square-root diffusion term `σ√r dW`.
  pub sigma: f64,
}

impl Cir {
  fn log_discount(&self, r0: f64, tau: f64) -> f64 {
    assert!(tau >= 0.0, "tau must be non-negative (got {tau})");
    let h = self.theta.hypot(std::f64::consts::SQRT_2 * self.sigma);
    if h == 0.0 {
      return -r0 * tau;
    }
    // Divide (23) by exp(hτ). Rationalise (h−θ)/(2h) = σ²/[h(h+θ)]
    // before cancelling σ² in the exponent, including deterministic rates.
    let ratio = self.theta / h;
    let delta = (self.sigma / h).powi(2) / (1.0 + ratio);
    let z = delta * -(-h * tau).exp_m1();
    let b0 = loading(h, tau);
    let b = b0 / (1.0 - z);
    let drift = integrated_drift(h, tau, b0) - b0 * log_remainder(z);
    -r0 * b - (2.0 * ratio / (1.0 + ratio)) * self.mu * drift
  }

  /// Mean reversion speed, long-run short rate and square-root volatility, in that order.
  pub const fn new(theta: f64, mu: f64, sigma: f64) -> Self {
    Self { theta, mu, sigma }
  }
}

impl ShortRatePricer for Cir {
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

/// −log(1−z)/z − 1. The series avoids cancellation in the small volatility limit.
fn log_remainder(z: f64) -> f64 {
  if z < 1e-3 {
    return z * (0.5 + z * (1.0 / 3.0 + z * (0.25 + z * (0.2 + z / 6.0))));
  }
  -(-z).ln_1p() / z - 1.0
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn zcb_at_zero_tau_equals_one() {
    let c = Cir {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p = c.zero_coupon_price(0.05, 0.0);
    assert!((p - 1.0).abs() < 1e-10, "P(t,t)=1 violated: {p}");
  }

  #[test]
  fn zcb_finite_at_short_tau() {
    let c = Cir {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p = c.zero_coupon_price(0.05, 1.0);
    assert!(
      p.is_finite() && p > 0.0,
      "ZCB must be finite-positive, got {p}"
    );
  }

  #[test]
  fn zcb_decreases_with_rate() {
    let c = Cir {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p_low = c.zero_coupon_price(0.02, 1.0);
    let p_high = c.zero_coupon_price(0.08, 1.0);
    assert!(
      p_high < p_low,
      "ZCB should decrease with short rate: p(0.02)={p_low} vs p(0.08)={p_high}"
    );
  }

  #[test]
  fn zcb_below_one_for_positive_tau() {
    let c = Cir {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    let p = c.zero_coupon_price(0.05, 5.0);
    assert!(p > 0.0 && p < 1.0, "ZCB out of range: {p}");
  }

  #[test]
  #[should_panic(expected = "tau must be non-negative")]
  fn zero_coupon_price_panics_on_negative_tau() {
    let c = Cir {
      theta: 0.5,
      mu: 0.04,
      sigma: 0.01,
    };
    c.zero_coupon_price(0.05, -1.0);
  }

  // Cox, Ingersoll and Ross (1985), (23), evaluated at 150 decimal digits.
  #[test]
  fn long_horizons_and_small_volatilities_match_the_affine_solution() {
    for (theta, sigma, tau, price) in [
      (20.0, 0.1, 40.0, 0.20200152254695766),
      (1e4, 0.1, 20.0, 0.4493294134643834),
      (1e5, 1e5, 40.0, 0.3099695160053469),
      (0.3, 0.1, 2.5, 0.9213393766979091),
      (0.3, 1e-14, 30.0, 0.311401942910204),
      (0.3, 0.0, 30.0, 0.311401942910204),
    ] {
      let got = Cir::new(theta, 0.04, sigma).zero_coupon_price(0.03, tau);
      assert!(
        (got - price).abs() < 2e-15,
        "{theta}, {sigma}, {tau}: {got}"
      );
    }
  }

  #[test]
  fn cir_yield_is_resolved_when_the_discount_factor_rounds_to_one_or_zero() {
    let model = Cir::new(0.3, 0.04, 0.1);
    assert!((model.zero_yield(0.03, 1e-17) - 0.03).abs() < 1e-16);
    let limit = 2.0 * 0.3 * 0.04 / (0.3 + 0.11_f64.sqrt());
    assert!((model.zero_yield(0.03, 1e16) - limit).abs() < 1e-16);
  }
}
