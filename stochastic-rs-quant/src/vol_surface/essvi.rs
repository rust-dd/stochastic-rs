//! eSSVI: SSVI slices whose correlation varies with maturity, each with its own `(θ_t, ρ_t, ψ_t)`.
//!
//! $$
//! w_t(k) = \frac{\theta_t}{2}\left(1 + \rho_t\varphi_t k + \sqrt{(\varphi_t k + \rho_t)^2 + 1 - \rho_t^2}\right),\qquad \psi_t := \theta_t\varphi_t
//! $$
//!
//! $$\theta = \theta^\* - \rho\psi k^\*,\qquad \psi \le \min\bigl(\psi\_+(\rho, k^\*, \theta^\*),\ 4/(1+|\rho|)\bigr)$$
//!
//! Fitted forward from the nearest-the-money `(k*, θ*)`, `ψ/θ` non-increasing, `(θ, ψ, ρψ)` linear.
//! Reference: Corbetta et al. (2019), Decis. Econ. Finance 42(2), 665–677, arXiv:1804.04924
//! Reference: Hendriks & Martini (2019), J. Comput. Finance 22(5), DOI 10.21314/JCF.2019.365
//! Reference: Gatheral & Jacquier (2014), Quant. Finance 14(1), 59–71
//! Reference: Pasquazzi (2023), arXiv:2304.02106, Proposition 4.14, §2.1

mod calibrate;

pub use calibrate::calibrate_essvi;
pub use calibrate::try_calibrate_essvi;

use super::ssvi::SsviSlice;
use crate::traits::RealExt;

/// One eSSVI maturity slice `(θ, ρ, ψ)` with `ψ = θ φ`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EssviSlice<T: RealExt> {
  /// Maturity in years.
  pub maturity: T,
  /// ATM total variance θ.
  pub theta: T,
  /// Correlation ρ ∈ (−1, 1).
  pub rho: T,
  /// Curvature ψ = θ φ > 0.
  pub psi: T,
}

impl<T: RealExt> EssviSlice<T> {
  /// Uses one expiry and its ATM total variance, correlation and skew scale.
  pub fn new(maturity: T, theta: T, rho: T, psi: T) -> Self {
    Self {
      maturity,
      theta,
      rho,
      psi,
    }
  }

  /// Total variance `w(k)` of the slice.
  pub fn total_variance(&self, k: T) -> T {
    if self.theta <= T::zero() {
      return T::zero();
    }
    let one = T::one();
    let half = T::from_f64_fast(0.5);
    let phi = self.psi / self.theta;
    let u = phi * k + self.rho;
    half * self.theta * (one + self.rho * phi * k + (u * u + one - self.rho * self.rho).sqrt())
  }

  /// Implied volatility `√(w(k) / t)`.
  pub fn implied_vol(&self, k: T) -> T {
    let w = self.total_variance(k);
    if w > T::zero() && self.maturity.is_finite() && self.maturity > T::zero() {
      (w / self.maturity).sqrt()
    } else {
      T::nan()
    }
  }

  fn is_valid(&self) -> bool {
    self.maturity.is_finite()
      && self.maturity > T::zero()
      && self.theta.is_finite()
      && self.theta > T::zero()
      && self.rho.abs() < T::one()
      && self.psi.is_finite()
      && self.psi > T::zero()
  }

  /// Gatheral–Jacquier's sufficient no-butterfly conditions `θφ, θφ² ≤ 4/(1+|ρ|)`, i.e.
  /// `ψ ≤ 4/(1+|ρ|)` and `ψ² ≤ 4θ/(1+|ρ|)`.
  pub fn is_butterfly_free(&self) -> bool {
    let cap = T::from_f64_fast(4.0) / (T::one() + self.rho.abs());
    let tol = T::from_f64_fast(1e-12);
    self.is_valid() && self.psi <= cap + tol && self.psi * self.psi <= cap * self.theta + tol
  }
}

/// Hendriks–Martini conditions for two consecutive slices to be free of
/// calendar-spread arbitrage.
fn calendar_free_pair<T: RealExt>(earlier: &EssviSlice<T>, later: &EssviSlice<T>) -> bool {
  let tol = T::from_f64_fast(1e-12);
  if later.maturity <= earlier.maturity
    || later.theta + tol < earlier.theta
    || later.psi + tol < earlier.psi
  {
    return false;
  }
  let d_psi = later.psi - earlier.psi;
  let d_skew = later.rho * later.psi - earlier.rho * earlier.psi;
  if d_skew.abs() > d_psi + tol {
    return false;
  }
  let lhs = later.psi * earlier.theta;
  let rhs = earlier.psi * later.theta;
  if !lhs.is_finite() || !rhs.is_finite() {
    return false;
  }
  if lhs <= rhs {
    return true;
  }
  let bound = (later.theta - earlier.theta)
    * (later.psi * later.psi / later.theta - earlier.psi * earlier.psi / earlier.theta);
  bound.is_finite() && d_skew * d_skew <= bound + tol * tol
}

/// Extended SSVI surface: calibrated slices plus the arbitrage-free linear
/// interpolation of `(θ, ψ, ρψ)` between them.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EssviSurface<T: RealExt> {
  pub(crate) slices: Vec<EssviSlice<T>>,
}

impl<T: RealExt> EssviSurface<T> {
  /// Panics unless the slices are nonempty and their maturities strictly increase.
  pub fn new(slices: Vec<EssviSlice<T>>) -> Self {
    assert!(
      !slices.is_empty(),
      "slices must satisfy `!slices.is_empty()`, got slices.len() = 0"
    );
    for w in slices.windows(2) {
      assert!(
        w[0].maturity < w[1].maturity,
        "slices must satisfy `w[0].maturity < w[1].maturity`, got maturities = ({:?}, {:?})",
        w[0].maturity,
        w[1].maturity
      );
    }
    Self { slices }
  }

  checked_inputs! {
    /// Slices in ascending maturity.
    slices: Vec<EssviSlice<T>> => with_slices as [EssviSlice<T>],
  }

  /// Slice parameters at `t`: linear in `(θ, ψ, ρψ)` between slices, from `(0, 0, 0)` before the
  /// first, flat after the last. Negative or non-finite times give NaN slice parameters.
  pub fn slice_at(&self, t: T) -> EssviSlice<T> {
    let invalid = || EssviSlice::new(t, T::nan(), T::nan(), T::nan());
    if !t.is_finite() || t < T::zero() {
      return invalid();
    }
    let Some(last) = self.slices.last() else {
      return invalid();
    };
    if t >= last.maturity {
      return EssviSlice::new(t, last.theta, last.rho, last.psi);
    }
    let zero = EssviSlice::new(T::zero(), T::zero(), T::zero(), T::zero());
    let (lo, hi) = match self.slices.iter().position(|s| s.maturity >= t) {
      Some(0) => (zero, self.slices[0]),
      Some(i) => (self.slices[i - 1], self.slices[i]),
      None => return invalid(),
    };
    let span = hi.maturity - lo.maturity;
    let a = if span > T::zero() {
      (t - lo.maturity) / span
    } else {
      T::one()
    };
    let theta = lo.theta + a * (hi.theta - lo.theta);
    let psi = lo.psi + a * (hi.psi - lo.psi);
    let rho_psi = lo.rho * lo.psi + a * (hi.rho * hi.psi - lo.rho * lo.psi);
    let rho = if psi > T::zero() {
      rho_psi / psi
    } else {
      hi.rho
    };
    EssviSlice::new(t, theta, rho, psi)
  }

  /// Total variance at `(k, t)`.
  pub fn total_variance(&self, k: T, t: T) -> T {
    self.slice_at(t).total_variance(k)
  }

  /// Implied volatility at `(k, t)`.
  pub fn implied_vol(&self, k: T, t: T) -> T {
    self.slice_at(t).implied_vol(k)
  }

  /// Every slice satisfies the Gatheral–Jacquier butterfly bounds.
  pub fn is_butterfly_free(&self) -> bool {
    !self.slices.is_empty() && self.slices.iter().all(EssviSlice::is_butterfly_free)
  }

  /// Every consecutive pair satisfies the Hendriks–Martini calendar-spread
  /// conditions.
  pub fn is_calendar_spread_free(&self) -> bool {
    !self.slices.is_empty()
      && self.slices.iter().all(EssviSlice::is_valid)
      && self
        .slices
        .windows(2)
        .all(|w| calendar_free_pair(&w[0], &w[1]))
  }
}

#[cfg(test)]
mod tests;
