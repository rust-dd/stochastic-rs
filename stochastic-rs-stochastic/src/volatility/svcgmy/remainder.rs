//! What the standard CGMY's series drops past an arrival `g`, at a step's variance `v`: the
//! rates of `series_remainder` for equal scales, by a power series to `x = 3` and a fraction past.
//!
//! $$
//! V=vC\sum_s\lambda_s^{\alpha-2}\Phi_V(\lambda_s\varepsilon),\quad
//! \mu=-vC\sum_s s\,\lambda_s^{\alpha-1}\Phi_\mu(\lambda_s\varepsilon),\quad
//! \varepsilon=\Big(\frac{2CTv}{\alpha g}\Big)^{1/\alpha}
//! $$
//!
//! $$
//! \Phi_V(x)=\gamma(2-\alpha,x)-\frac{2\gamma(2,x)}{(\alpha+2)x^{\alpha}}
//! +\frac{\alpha x^{2}\Gamma(-\alpha,x)}{\alpha+2},\quad
//! \Phi_\mu(x)=\int_0^x\frac{1-e^{-t}}{t^{\alpha}}dt-\frac{x-1+e^{-x}}{(\alpha+1)x^{\alpha}}
//! +\frac{\alpha x}{\alpha+1}\int_x^\infty\frac{1-e^{-t}}{t^{\alpha+1}}dt
//! $$
//!
//! $$
//! \Phi_V=x^{2-\alpha}\sum_{k\ge0}\frac{(-x)^k a_k}{k!}+\frac{x^2B(x)}{\alpha+2},\quad
//! \Phi_\mu=x^{2-\alpha}\sum_{k\ge1}\frac{(-x)^{k-1}b_k}{k!}-\frac{xB(x)}{\alpha+1},\quad
//! B(x)=\alpha\frac{x^{1-\alpha}-1}{1-\alpha}+\frac{\alpha-\Gamma(2-\alpha)}{1-\alpha}
//! $$
//!
//! $$
//! a_k=\frac1{k+2-\alpha}-\frac2{(\alpha+2)(k+2)}
//! -\frac{\alpha\,[k\ne1]}{(\alpha+2)(k-\alpha)},\quad
//! b_k=\frac1{k+1-\alpha}-\frac1{(\alpha+1)(k+1)}
//! -\frac{\alpha\,[k\ne1]}{(\alpha+1)(k-\alpha)}
//! $$
//!
//! $$
//! \Gamma(-\alpha,x)=x^{-\alpha}e^{-x}F(x),\quad
//! F(x)=\cfrac{1}{x+\alpha+1-\cfrac{1\,(\alpha+1)}
//! {x+\alpha+3-\cfrac{2\,(\alpha+2)}{x+\alpha+5-\cdots}}}
//! $$
//!
//! Reference: Olver et al. (2010), NIST Handbook of Mathematical Functions, CUP, ISBN 978-0-521-19225-5, §8.9

use stochastic_rs_distributions::special::expm1_over;
use stochastic_rs_distributions::special::gamma;

use crate::traits::RealExt;

/// Terms of the two power series: at the switch `3^k / k!` is below `1e-18` by the last.
pub(super) const SERIES_TERMS: usize = 32;

/// Below the `i`-th bound `4 (i + 1)` terms leave the first dropped one, `x^k / k!`, under `1e-17`;
/// past the last every term is kept.
pub(super) const SERIES_BOUNDS: [f64; 7] = [1.2e-4, 2.8e-2, 0.2, 0.58, 1.17, 1.91, 2.79];

/// Where the fraction takes over from the series, as `ln x`.
const LN_SWITCH: f64 = 1.098_612_288_668_109_8;

/// Past this `e^{−x}` is under `1e-304` and dropped, as `x` is where `ln x` is under its negative.
const TEMPERING_FLOOR: f64 = 700.0;

/// The Euler–Mascheroni constant.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// `(α − Γ(2 − α)) / (1 − α)`, by `Γ(1 + δ) = 1 − γδ + (γ²/2 + π²/12) δ² + O(δ³)` near `α = 1`.
pub(super) fn centring(alpha: f64) -> f64 {
  let delta = 1.0 - alpha;
  if delta.abs() < 1e-4 {
    let second = 0.5 * EULER_GAMMA * EULER_GAMMA + std::f64::consts::PI.powi(2) / 12.0;
    EULER_GAMMA - 1.0 - second * delta
  } else {
    (alpha - gamma(2.0 - alpha)) / delta
  }
}

/// One side's sign, `ln λ`, and its weights `C λ^{α−2}`, `C λ^{α−1}` and `λ^{−α}`.
#[derive(Debug, Clone, Copy)]
struct Side {
  sign: f64,
  ln_lambda: f64,
  variance_weight: f64,
  drift_weight: f64,
  inverse_power: f64,
}

/// The remainder of `Z`'s series at any variance: `unit_rate = α / (2 C T)`, and the drift it
/// returns carries Kim's `b_m`, `compensator` per unit variance.
#[derive(Debug, Clone)]
pub(super) struct StepRemainder {
  alpha: f64,
  unit_rate: f64,
  compensator: f64,
  gamma2: f64,
  centring: f64,
  sides: [Side; 2],
  variance_series: [f64; SERIES_TERMS],
  drift_series: [f64; SERIES_TERMS],
}

impl StepRemainder {
  pub(super) fn new(
    alpha: f64,
    lambda_plus: f64,
    lambda_minus: f64,
    scale: f64,
    unit_rate: f64,
    compensator: f64,
  ) -> Self {
    let side = |sign: f64, lambda: f64| Side {
      sign,
      ln_lambda: lambda.ln(),
      variance_weight: scale * lambda.powf(alpha - 2.0),
      drift_weight: scale * lambda.powf(alpha - 1.0),
      inverse_power: lambda.powf(-alpha),
    };
    let (mut variance_series, mut drift_series) = ([0.0; SERIES_TERMS], [0.0; SERIES_TERMS]);
    let mut factorial = 1.0;
    for k in 0..=SERIES_TERMS {
      let at = k as f64;
      factorial *= at.max(1.0);
      // The `k = 1` pole at `α = 1` is in `B`, with the pole of `Γ(−α)` it cancels.
      let pole = |shift: f64| {
        if k == 1 {
          0.0
        } else {
          alpha / (shift * (at - alpha))
        }
      };
      if k < SERIES_TERMS {
        variance_series[k] =
          (1.0 / (at + 2.0 - alpha) - 2.0 / ((alpha + 2.0) * (at + 2.0)) - pole(alpha + 2.0))
            / factorial;
      }
      if k > 0 {
        drift_series[k - 1] =
          (1.0 / (at + 1.0 - alpha) - 1.0 / ((alpha + 1.0) * (at + 1.0)) - pole(alpha + 1.0))
            / factorial;
      }
    }
    Self {
      alpha,
      unit_rate,
      compensator,
      gamma2: gamma(2.0 - alpha),
      centring: centring(alpha),
      sides: [side(1.0, lambda_plus), side(-1.0, lambda_minus)],
      variance_series,
      drift_series,
    }
  }

  /// `(x^{1−α} − 1) / (1 − α)` from `ln x`, the logarithm itself at `α = 1`.
  fn power_quotient(&self, ln_x: f64) -> f64 {
    ln_x * expm1_over((1.0 - self.alpha) * ln_x)
  }

  /// `Φ_V` and `Φ_μ` by their series, at `x ≤ 3`.
  fn below(&self, ln_x: f64) -> (f64, f64) {
    if ln_x < -TEMPERING_FLOOR {
      return (0.0, 0.0);
    }
    let x = ln_x.exp();
    let terms = 4 * (1 + SERIES_BOUNDS.partition_point(|&bound| bound < x));
    let sum =
      |series: &[f64; SERIES_TERMS]| series[..terms].iter().rev().fold(0.0, |s, c| c - x * s);
    let lead = ((2.0 - self.alpha) * ln_x).exp();
    let bracket = self.alpha * self.power_quotient(ln_x) + self.centring;
    (
      lead * sum(&self.variance_series) + x * x * bracket / (self.alpha + 2.0),
      lead * sum(&self.drift_series) - x * bracket / (self.alpha + 1.0),
    )
  }

  /// `Φ_V`, and `Φ_μ` less `(x^{1−α} − Γ(2 − α)) / (1 − α)`, by the fraction at `x > 3`;
  /// `tail` is `x^{−α}`, which stays exact where `x` itself overflows.
  fn above(&self, ln_x: f64, tail: f64) -> (f64, f64) {
    let (a1, a2) = (self.alpha + 1.0, self.alpha + 2.0);
    let (whole, bounded) = (self.gamma2 - 2.0 * tail / a2, tail / a1);
    let x = ln_x.exp();
    if x > TEMPERING_FLOOR {
      return (whole, bounded);
    }
    let mut b = x + a1;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut fraction = d;
    for i in 1..=500 {
      let i = i as f64;
      let an = -i * (self.alpha + i);
      b += 2.0;
      d = 1.0 / (an * d + b);
      c = b + an / c;
      let step = c * d;
      fraction *= step;
      if (step - 1.0).abs() < 1e-16 {
        break;
      }
    }
    let tempered = tail * (-x).exp();
    let partial = self.alpha * fraction;
    (
      whole
        + tempered
          * ((partial - 1.0) * (1.0 - self.alpha) - x
            + 2.0 * (1.0 + x) / a2
            + partial * x * x / a2),
      bounded + tempered * (1.0 - partial - 1.0 / a1 - partial * x / a1),
    )
  }

  /// The drift rate, `b_m` included, and the variance rate of the terms past `arrival`, both
  /// at `variance`: `v μ₁(g/v) + b v` and `v V₁(g/v)` of the unit-variance series.
  pub(super) fn rates(&self, variance: f64, arrival: f64) -> (f64, f64) {
    if variance <= 0.0 {
      return (0.0, 0.0);
    }
    let inverse_cut = arrival * self.unit_rate / variance;
    let ln_cut = -inverse_cut.ln() / self.alpha;
    let (mut spread, mut near, mut far, mut every_side_far) = (0.0, 0.0, 0.0, true);
    for side in &self.sides {
      let ln_x = side.ln_lambda + ln_cut;
      let weight = side.sign * side.drift_weight;
      if ln_x <= LN_SWITCH {
        let (phi_v, phi_mu) = self.below(ln_x);
        spread += side.variance_weight * phi_v;
        near += weight * phi_mu;
        every_side_far = false;
      } else {
        let (phi_v, bounded) = self.above(ln_x, side.inverse_power * inverse_cut);
        spread += side.variance_weight * phi_v;
        near += weight * (bounded + self.centring + 1.0 + self.power_quotient(ln_x));
        far += weight * bounded;
      }
    }
    // Past both switches the sides' `x^{1−α} / (1 − α)` cancel `b_m` exactly, so they are left out.
    let drift = if every_side_far {
      -far
    } else {
      self.compensator - near
    };
    (variance * drift, variance * spread.max_or_nan(0.0))
  }
}
