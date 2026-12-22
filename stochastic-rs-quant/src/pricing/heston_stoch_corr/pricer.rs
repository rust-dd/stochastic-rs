//! Damped Fourier inversion for [`HestonStochCorrPricer`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::FRAC_1_PI;

use num_complex::Complex64;

use super::model::HestonStochCorrPricer;
use crate::OptionQuote;
use crate::OptionType;
use crate::pricing::cf_quadrature::integrate_to_convergence;
use crate::pricing::digital::expired;
use crate::pricing::digital::not_positive;
use crate::pricing::digital::vanilla_payoff;

impl HestonStochCorrPricer {
  /// The call by damped Fourier inversion. Returns the payoff at `tau = 0`; NaN
  /// past expiry and, before it, for a spot or strike that is not positive.
  ///
  /// Use Carr and Madan's contour at α = 1.25 or Lewis's half shift for deep
  /// in-the-money calls, where the damping factor would amplify quadrature error.
  ///
  /// $$
  /// C(K)=\frac{e^{-\alpha\ln K}}{\pi}\int_0^\infty\operatorname{Re}\\!\left\[
  /// \frac{e^{-iu\ln K}\\,e^{-r\tau}\\,\varphi\bigl(u-(\alpha+1)i\bigr)}
  /// {\alpha^2+\alpha-u^2+i(2\alpha+1)u}\right\]du
  /// $$
  pub fn price_call_carr_madan(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
    if let Some(value) = expired(tau, &[r, q], || vanilla_payoff(OptionType::Call, s, k)) {
      return value;
    }
    if not_positive(&[s, k]) {
      return f64::NAN;
    }
    call(s, k, r, q, tau, |u| {
      self.char_func_complex(u, 1.0, r, q, tau)
    })
  }

  /// Each new parameter vector starts a fresh set of transforms. Strikes at one maturity
  /// share the RK4 solves at common quadrature nodes and keep their own adaptive tails.
  pub(crate) fn prices_for(&self, quotes: &[OptionQuote], s: f64, r: f64, q: f64) -> Vec<f64> {
    let mut nodes = RefCell::new(HashMap::new());
    let mut prices = Vec::with_capacity(quotes.len());
    for expiry in quotes.chunk_by(|a, b| a.tau == b.tau) {
      let tau = expiry[0].tau;
      nodes.get_mut().clear();
      let transform = |u: Complex64| {
        *nodes
          .borrow_mut()
          .entry((u.re.to_bits(), u.im.to_bits()))
          .or_insert_with(|| self.char_func_complex(u, 1.0, r, q, tau))
      };
      for quote in expiry {
        let k = quote.strike;
        let value = call(s, k, r, q, tau, transform);
        prices.push(match quote.option_type {
          OptionType::Call => value,
          OptionType::Put => put_from_call(value, s, k, r, q, tau),
        });
      }
    }
    prices
  }
}

/// Integrate in spot units so the panel and tail tolerances have the same meaning
/// after a currency conversion. The transform is that of log(S_T / S_0).
fn call(s: f64, k: f64, r: f64, q: f64, tau: f64, phi: impl Fn(Complex64) -> Complex64) -> f64 {
  const TOL: f64 = 1e-10;
  let log_k = (k / s).ln();
  // On shifting past the pole at zero damping, add back the discounted spot.
  // The half shift keeps the multiplier below one at small strikes.
  // Reference: Lewis (2001), DOI 10.2139/ssrn.282110.
  let (alpha, residue) = if (-1.25 * log_k).exp() * TOL > 1e-8 {
    (-0.5, (-q * tau).exp())
  } else {
    (1.25, 0.0)
  };
  let integrand = |u: f64| {
    let shifted = Complex64::new(u, -(alpha + 1.0));
    let disc_phi = (-r * tau).exp() * phi(shifted);
    let denom = Complex64::new(alpha * alpha + alpha - u * u, (2.0 * alpha + 1.0) * u);
    ((-Complex64::i() * u * log_k).exp() * disc_phi / denom).re
  };
  let integral = integrate_to_convergence(integrand, 0.0, TOL);
  s * floor_price(residue + (-alpha * log_k).exp() * FRAC_1_PI * integral)
}

pub(super) fn put_from_call(call: f64, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
  floor_price(call + k * (-r * tau).exp() - s * (-q * tau).exp())
}

/// Floors inversion round-off below zero at zero and lets a NaN through, which `f64::max`
/// would turn into a plausible `0.0`.
#[inline]
pub(super) fn floor_price(x: f64) -> f64 {
  if x.is_nan() { x } else { x.max(0.0) }
}
