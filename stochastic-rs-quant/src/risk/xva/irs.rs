//! Exposure of a payer swap under Hull–White: `r_t = x_t + α(t)` with `dx = −a x dt + σ dW`,
//! revalued on its payment dates by `V = N[1 − P(t, T_n) − K Σ_{T_i > t} δ_i P(t, T_i)]`.
//!
//! $$
//! \alpha(t) = f(0, t) + \frac{\sigma^2}{2a^2}\left(1 - e^{-at}\right)^2
//! $$
//!
//! Reference: Brigo & Mercurio (2006), "Interest Rate Models", 2nd ed., §3.3, eq. 3.36
//! Reference: Gregory (2015), "The xVA Challenge", Ch. 7

use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_stochastic::interest::hull_white::HullWhite as HullWhiteProcess;
use stochastic_rs_stochastic::traits::ProcessExt;

use super::ExposureProfile;
use crate::bonds::HullWhite;
use crate::curves::DiscountCurve;
use crate::traits::ShortRatePricer;

fn zero_drift(_t: f64) -> f64 {
  0.0
}

/// Payer swap exposure under a Hull–White short rate calibrated to `curve`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HullWhiteSwapExposure {
  pub(crate) mean_reversion: f64,
  pub(crate) sigma: f64,
  pub(crate) notional: f64,
  pub(crate) fixed_rate: f64,
  pub(crate) payment_times: Vec<f64>,
  pub(crate) accrual: f64,
  pub(crate) steps_per_year: usize,
}

impl HullWhiteSwapExposure {
  /// Panics unless every float is finite, `mean_reversion > 0`, `sigma >= 0` and `payment_times`
  /// is positive and strictly increasing.
  pub fn new(
    mean_reversion: f64,
    sigma: f64,
    notional: f64,
    fixed_rate: f64,
    payment_times: Vec<f64>,
    accrual: f64,
  ) -> Self {
    assert!(
      mean_reversion.is_finite() && mean_reversion > 0.0,
      "mean_reversion must satisfy `mean_reversion.is_finite() && mean_reversion > 0.0`, got \
       mean_reversion = {mean_reversion:?}"
    );
    assert!(
      sigma.is_finite() && sigma >= 0.0,
      "sigma must satisfy `sigma.is_finite() && sigma >= 0.0`, got sigma = {sigma:?}"
    );
    assert!(
      notional.is_finite(),
      "notional must satisfy `notional.is_finite()`, got notional = {notional:?}"
    );
    assert!(
      fixed_rate.is_finite(),
      "fixed_rate must satisfy `fixed_rate.is_finite()`, got fixed_rate = {fixed_rate:?}"
    );
    assert!(
      accrual.is_finite(),
      "accrual must satisfy `accrual.is_finite()`, got accrual = {accrual:?}"
    );
    let first = payment_times.first().copied();
    assert!(
      first.is_some_and(|t| t.is_finite() && t > 0.0),
      "payment_times must satisfy `payment_times[0].is_finite() && payment_times[0] > 0.0`, got \
       payment_times[0] = {first:?}"
    );
    for (i, w) in payment_times.windows(2).enumerate() {
      assert!(
        w[0] < w[1] && w[1].is_finite(),
        "payment_times must satisfy `payment_times[i] < payment_times[i + 1]` for every i, got \
         payment_times[{i}] = {:?} and payment_times[{}] = {:?}",
        w[0],
        i + 1,
        w[1]
      );
    }
    Self {
      mean_reversion,
      sigma,
      notional,
      fixed_rate,
      payment_times,
      accrual,
      steps_per_year: 52,
    }
  }

  checked_inputs! {
    |p| Self {
      steps_per_year: p.steps_per_year,
      ..Self::new(p.mean_reversion, p.sigma, p.notional, p.fixed_rate, p.payment_times, p.accrual)
    };
    /// Hull–White mean-reversion speed `a`.
    mean_reversion: f64 => with_mean_reversion,
    /// Short-rate volatility `σ`.
    sigma: f64 => with_sigma,
    /// Notional of the payer swap.
    notional: f64 => with_notional,
    /// Fixed rate `K`.
    fixed_rate: f64 => with_fixed_rate,
    /// Payment times of the fixed leg (increasing, the last one the maturity).
    payment_times: Vec<f64> => with_payment_times as [f64],
    /// Fixed-leg accrual fraction per period.
    accrual: f64 => with_accrual,
  }

  /// Simulation steps per year of the short rate.
  pub fn steps_per_year(&self) -> usize {
    self.steps_per_year
  }

  /// Simulation resolution of the short rate; panics unless `steps_per_year >= 1`.
  pub fn with_steps_per_year(mut self, steps_per_year: usize) -> Self {
    assert!(
      steps_per_year >= 1,
      "steps_per_year must satisfy `steps_per_year >= 1`, got steps_per_year = {steps_per_year:?}"
    );
    self.steps_per_year = steps_per_year;
    self
  }

  /// Swap value at `t` given the short rate `r_t`, on the initial `curve`
  /// (whose knots should start no later than the first exposure date).
  pub fn value_at(&self, curve: &DiscountCurve<f64>, t: f64, r_t: f64) -> f64 {
    let remaining: Vec<f64> = self
      .payment_times
      .iter()
      .copied()
      .filter(|&ti| ti > t + 1e-12)
      .collect();
    let Some(&maturity) = remaining.last() else {
      return 0.0;
    };
    // At inception the bonds are the curve itself: it is flat below its first knot, so P(0, ·)
    // must not go through the formula's P(0, t) normalisation at t = 0.
    let bond = |tau: f64| {
      if t <= 0.0 {
        curve.discount_factor(tau)
      } else {
        HullWhite::from_curve(curve, self.mean_reversion, self.sigma, t, tau)
          .zero_coupon_price(r_t, tau)
      }
    };
    let annuity: f64 = remaining
      .iter()
      .map(|&ti| self.accrual * bond(ti - t))
      .sum();
    self.notional * (1.0 - bond(maturity - t) - self.fixed_rate * annuity)
  }

  /// Par fixed rate of the swap at inception on `curve`.
  pub fn par_rate(&self, curve: &DiscountCurve<f64>) -> f64 {
    let annuity: f64 = self
      .payment_times
      .iter()
      .map(|&ti| self.accrual * curve.discount_factor(ti))
      .sum();
    (1.0 - curve.discount_factor(*self.payment_times.last().expect("non-empty"))) / annuity
  }

  /// Mark-to-market matrix (paths × payment dates) of `paths` short-rate paths drawn from a child
  /// of `seed`, which advances.
  pub fn mtm_matrix<S: SeedExt>(
    &self,
    curve: &DiscountCurve<f64>,
    paths: usize,
    seed: &S,
  ) -> Array2<f64> {
    let maturity = *self.payment_times.last().expect("non-empty");
    let steps = ((maturity * self.steps_per_year as f64).round() as usize).max(1);
    let dt = maturity / steps as f64;
    let process = HullWhiteProcess::new(
      zero_drift as fn(f64) -> f64,
      self.mean_reversion,
      self.sigma,
      steps + 1,
      Some(0.0),
      Some(maturity),
      seed.derive(),
    );
    let factor_paths = process.sample_par(paths);
    let a = self.mean_reversion;
    let shift = |t: f64| {
      let f0 = instantaneous_forward(curve, t);
      f0 + self.sigma * self.sigma * (1.0 - (-a * t).exp()).powi(2) / (2.0 * a * a)
    };
    let mut mtm = Array2::<f64>::zeros((paths, self.payment_times.len()));
    for (p, path) in factor_paths.iter().enumerate() {
      for (c, &t) in self.payment_times.iter().enumerate() {
        let idx = ((t / dt).round() as usize).min(steps);
        let r_t = path[idx] + shift(t);
        mtm[(p, c)] = self.value_at(curve, t, r_t);
      }
    }
    mtm
  }

  /// Exposure profile on the payment dates.
  pub fn profile<S: SeedExt>(
    &self,
    curve: &DiscountCurve<f64>,
    paths: usize,
    quantile: f64,
    seed: &S,
  ) -> ExposureProfile {
    ExposureProfile::from_mtm(
      self.mtm_matrix(curve, paths, seed).view(),
      self.payment_times.clone(),
      quantile,
    )
  }
}

/// `f(0, t) = −∂_t ln P(0, t)` by a centred difference on the curve.
fn instantaneous_forward(curve: &DiscountCurve<f64>, t: f64) -> f64 {
  let h = 1e-4_f64.max(1e-4 * t);
  let lo = (t - h).max(0.0);
  let hi = t + h;
  -(curve.discount_factor(hi).ln() - curve.discount_factor(lo).ln()) / (hi - lo)
}
