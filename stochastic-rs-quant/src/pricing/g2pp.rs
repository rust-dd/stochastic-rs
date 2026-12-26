//! European rate options under G2++ with zero initial factors and a constant shift.
//!
//! The single-curve model uses its own discount factors for both projection and discounting.
//! Times are year fractions from today. Each accrual is the coupon's day-count fraction.
//!
//! Reference: Brigo & Mercurio, *Interest Rate Models — Theory and Practice* (2006), §4.2,
//! DOI 10.1007/978-3-540-34604-3. Mahler & Ruckdeschel (2026), eq. (12), arXiv:2606.20420.
//!
//! ```
//! use stochastic_rs_quant::instruments::{InterestRateOptionKind::Cap, SwaptionDirection::Payer};
//! use stochastic_rs_quant::pricing::{G2ppParams, G2ppPricer};
//!
//! let model = G2ppPricer::new(G2ppParams::new(0.1, 0.3, 0.01, 0.015, -0.65, 0.025));
//! let times = [1.5, 2.0, 2.5];
//! let accruals = [0.5; 3];
//! let cap = model.price_cap_floor(Cap, 0.03, 1.0, &times, &accruals);
//! let payer = model.price_swaption(Payer, 0.03, 1.0, &times, &accruals);
//! assert!(cap >= payer && payer > 0.0);
//! ```

use crate::error::check_finite;
use crate::error::check_nonnegative;
use crate::instruments::InterestRateOptionKind;
use crate::instruments::SwaptionDirection;

mod european;
pub(crate) use european::g2pp_european_swaption;

/// G2++ `(a, b, σ, η, ρ)` and the shift `phi` the fit prices on and keeps fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct G2ppParams {
  /// Reversion speed of the first Gaussian factor.
  pub mean_reversion_x: f64,
  /// Reversion speed of the second Gaussian factor.
  pub mean_reversion_y: f64,
  /// Volatility of the first Gaussian factor.
  pub sigma_x: f64,
  /// Volatility of the second Gaussian factor.
  pub sigma_y: f64,
  /// Correlation between the driving innovations.
  pub rho: f64,
  /// Constant shift φ with both factors started at zero; fixed during the fit.
  pub phi: f64,
}

impl G2ppParams {
  /// The fit varies both reversions, both volatilities and their correlation at fixed `phi`.
  pub const fn new(
    mean_reversion_x: f64,
    mean_reversion_y: f64,
    sigma_x: f64,
    sigma_y: f64,
    rho: f64,
    phi: f64,
  ) -> Self {
    Self {
      mean_reversion_x,
      mean_reversion_y,
      sigma_x,
      sigma_y,
      rho,
      phi,
    }
  }

  /// Equal decay rates make the sum an OU process. Keep the random factor in y for conditioning.
  fn reduced(self) -> Self {
    let (a, b) = (self.mean_reversion_x, self.mean_reversion_y);
    let (x, y) = (self.sigma_x, self.sigma_y);
    if a == b {
      let vol = (x - y).hypot((2.0 * (1.0 + self.rho)).sqrt() * x.sqrt() * y.sqrt());
      Self::new(a, a, 0.0, vol, 0.0, self.phi)
    } else if y == 0.0 {
      Self::new(a, a, 0.0, x, 0.0, self.phi)
    } else {
      self
    }
  }
}

/// G2++ zero-coupon bonds, European swaptions and caps or floors per unit notional.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct G2ppPricer {
  params: G2ppParams,
}

impl G2ppPricer {
  /// Panics unless the inputs are finite, both speeds and volatilities nonnegative and |ρ| ≤ 1.
  #[track_caller]
  pub fn new(params: G2ppParams) -> Self {
    check_nonnegative("mean_reversion_x", params.mean_reversion_x);
    check_nonnegative("mean_reversion_y", params.mean_reversion_y);
    check_nonnegative("sigma_x", params.sigma_x);
    check_nonnegative("sigma_y", params.sigma_y);
    let rho = params.rho;
    assert!(
      (-1.0..=1.0).contains(&rho),
      "rho must satisfy `(-1.0..=1.0).contains(&rho)`, got rho = {rho:?}"
    );
    check_finite("phi", params.phi);
    Self { params }
  }

  checked_inputs! {
    /// The two factors, correlation and constant shift.
    params: G2ppParams => with_params,
  }

  /// Today’s model discount factor at `tau` years. Negative or nonfinite times return NaN.
  pub fn zero_coupon_price(&self, tau: f64) -> f64 {
    if !tau.is_finite() || tau < 0.0 {
      return f64::NAN;
    }
    european::bond(&self.params.reduced(), tau)
  }

  /// Spot-starting swap at exercise `tau`. Returns NaN for nonfinite inputs, negative expiry,
  /// empty or non-increasing payments after expiry, or missing, extra or nonpositive accruals.
  pub fn price_swaption(
    &self,
    direction: SwaptionDirection,
    strike: f64,
    tau: f64,
    coupon_times: &[f64],
    accruals: &[f64],
  ) -> f64 {
    if !valid_schedule(strike, tau, coupon_times, accruals) {
      return f64::NAN;
    }
    g2pp_european_swaption(&self.params, direction, strike, tau, coupon_times, |i| {
      accruals[i]
    })
  }

  /// The first period resets at `start`, later ones at the preceding payment. Returns NaN
  /// for invalid inputs under the same schedule rules as [`Self::price_swaption`].
  pub fn price_cap_floor(
    &self,
    kind: InterestRateOptionKind,
    strike: f64,
    start: f64,
    coupon_times: &[f64],
    accruals: &[f64],
  ) -> f64 {
    if !valid_schedule(strike, start, coupon_times, accruals) {
      return f64::NAN;
    }
    let direction = match kind {
      InterestRateOptionKind::Cap => SwaptionDirection::Payer,
      InterestRateOptionKind::Floor => SwaptionDirection::Receiver,
    };
    let p = self.params.reduced();
    let mut reset = start;
    let mut total = 0.0;
    for (&payment, &accrual) in coupon_times.iter().zip(accruals) {
      total += european::one_period(&p, direction, strike, reset, payment, accrual);
      reset = payment;
    }
    total
  }
}

fn valid_schedule(strike: f64, start: f64, times: &[f64], accruals: &[f64]) -> bool {
  if !(strike.is_finite() && start.is_finite() && start >= 0.0)
    || times.is_empty()
    || times.len() != accruals.len()
  {
    return false;
  }
  let mut previous = start;
  for (&time, &accrual) in times.iter().zip(accruals) {
    if !(time.is_finite() && time > previous && accrual.is_finite() && accrual > 0.0) {
      return false;
    }
    previous = time;
  }
  true
}

#[cfg(test)]
mod tests;
