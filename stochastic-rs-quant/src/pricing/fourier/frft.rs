//! Fractional FFT for any `γ` (Bailey–Swarztrauber, three FFTs of length `2N`) and Carr–Madan on
//! it: `γ = ηλ/2π` frees the strike step from `λη = 2π/N`, so the grid centres on `ln F_T + c₁`.
//!
//! $$
//! G_k = \sum_{j=0}^{N-1} x_j\\,e^{-2\pi i \gamma j k}
//!     = e^{-i\pi\gamma k^2}\sum_{j} \bigl(x_j\\,e^{-i\pi\gamma j^2}\bigr)\\,e^{i\pi\gamma (k-j)^2},
//! \qquad k = 0,\dots,N-1
//! $$
//!
//! Reference: Bailey & Swarztrauber (1991), SIAM Rev. 33(3), 389–404
//! Reference: Chourdakis (2005), J. Comput. Finance 8(2), 1–18
//! Reference: Lord & Kahl (2010), Math. Finance 20(4), §4

use std::f64::consts::PI;

use ndarray::Array1;
use ndarray::ArrayView1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft;
use ndrustfft::ndifft;
use num_complex::Complex64;

use super::FourierModelExt;
use super::pricer::parity_put;
use super::pricer::settled_call;
use super::pricer::settled_surface;
use crate::error::check_positive;
use crate::traits::RealExt;

struct Plan {
  gamma: u64,
  handler: FftHandler<f64>,
  chirp: Array1<Complex64>,
  kernel: Array1<Complex64>,
}

impl Plan {
  fn new(n: usize, gamma: f64) -> Self {
    let m = 2 * n;
    let handler = FftHandler::new(m);
    let mut wrap = Array1::zeros(m);
    let chirp = Array1::from_shape_fn(n, |j| {
      let phase = PI * j as f64 * j as f64 * gamma;
      wrap[j] = Complex64::new(0.0, phase).exp();
      if j != 0 {
        wrap[m - j] = wrap[j];
      }
      Complex64::new(0.0, -phase).exp()
    });
    let mut kernel = Array1::zeros(m);
    ndfft(&wrap, &mut kernel, &handler, 0);
    Self {
      gamma: gamma.to_bits(),
      handler,
      chirp,
      kernel,
    }
  }

  fn apply(&self, x: ArrayView1<Complex64>) -> Array1<Complex64> {
    let mut y = Array1::zeros(self.kernel.len());
    for (j, &v) in x.iter().enumerate() {
      y[j] = v * self.chirp[j];
    }
    let mut fy = Array1::zeros(y.len());
    ndfft(&y, &mut fy, &self.handler, 0);
    fy *= &self.kernel;
    ndifft(&fy, &mut y, &self.handler, 0);
    Array1::from_shape_fn(x.len(), |j| self.chirp[j] * y[j])
  }
}

thread_local! {
  static PLAN: std::cell::RefCell<Option<Plan>> = const { std::cell::RefCell::new(None) };
}

/// $G_k = \sum_j x_j e^{-2\pi i \gamma jk}$ by Bailey–Swarztrauber's three FFTs of length `2n`, the
/// DFT at `gamma = 1 / n`; panics unless `x.len()` is a power of two.
pub(crate) fn frft(x: ArrayView1<Complex64>, gamma: f64) -> Array1<Complex64> {
  let n = x.len();
  assert!(n.is_power_of_two(), "FRFT length must be a power of two");
  if n > super::pricer::MAX_CACHED_POINTS {
    return Plan::new(n, gamma).apply(x);
  }
  PLAN.with_borrow_mut(|slot| {
    if slot
      .as_ref()
      .is_none_or(|p| p.chirp.len() != n || p.gamma != gamma.to_bits())
    {
      *slot = Some(Plan::new(n, gamma));
    }
    slot.as_ref().unwrap().apply(x)
  })
}

/// Carr–Madan on the fractional FFT, its grid centred on the model's log-asset mean, with `eta`
/// and the log-strike step `lambda` independent, unlike [`super::pricer::CarrMadanPricer`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FrftCarrMadanPricer {
  n: usize,
  /// Carr-Madan damping parameter (typically 0.75 for calls).
  pub alpha: f64,
  eta: f64,
  lambda: f64,
}

impl Default for FrftCarrMadanPricer {
  fn default() -> Self {
    // A ±3 log-strike span around the forward (e^{±3} ≈ [0.05·S, 20·S])
    // at 4096 points with a fine η = 0.25 integration step.
    Self {
      n: 4096,
      alpha: 0.75,
      eta: 0.25,
      lambda: 6.0 / 4096.0,
    }
  }
}

impl FrftCarrMadanPricer {
  /// Panics unless the grid size is a power of two and both the integration step and the strike
  /// step are finite and positive.
  pub fn new(n: usize, alpha: f64, eta: f64, lambda: f64) -> Self {
    assert!(
      n.is_power_of_two(),
      "n must satisfy `n.is_power_of_two()`, got n = {n}"
    );
    check_positive("eta", eta);
    check_positive("lambda", lambda);
    Self {
      n,
      alpha,
      eta,
      lambda,
    }
  }

  checked_inputs! {
    |p| Self::new(p.n, p.alpha, p.eta, p.lambda);
    /// Number of FFT points (must be a power of two).
    n: usize => with_n,
    /// Integration step $\eta$ — controls the frequency-domain resolution
    /// and the truncation range $N\eta$.
    eta: f64 => with_eta,
    /// Log-strike step $\lambda$ — controls the strike-grid resolution,
    /// chosen independently of `eta`.
    lambda: f64 => with_lambda,
  }

  /// Lord–Kahl (2010) grid of half-width `Cumulants::truncation_half_width(l_factor)` about
  /// `ln F_T + c1`; panics unless `l_factor` and the model's `c2` are finite and positive.
  /// The resulting strike spacing must also be finite and positive after rounding.
  pub fn cumulant_sized(model: &impl FourierModelExt, t: f64, l_factor: f64) -> Self {
    assert!(
      l_factor.is_finite() && l_factor > 0.0,
      "l_factor must satisfy `l_factor.is_finite() && l_factor > 0.0`, got l_factor = {l_factor:?}"
    );
    let cumulants = model.cumulants(t);
    let c2 = cumulants.c2;
    assert!(
      c2.is_finite() && c2 > 0.0,
      "cumulants.c2 must satisfy `c2.is_finite() && c2 > 0.0`, got c2 = {c2:?}"
    );
    let half_width = cumulants.truncation_half_width(l_factor);
    let n = 4096_usize;
    // `Nη` spans twice `v* = √(80/c₂)`, where the Gaussian core `e^{−c₂v²/2}` is `e^{−40}`; the
    // strike step is free of `η`, so a finer `η` than reciprocity tightens the rule near the money.
    let v_max = 2.0 * (80.0 / c2).sqrt();
    let eta = (v_max / n as f64).clamp(0.005, 0.25);
    // A representable step can span a grid wider than f64::MAX.
    let half_grid = (n / 2) as f64;
    let lambda = if half_width.is_infinite() {
      cumulants.truncation_half_width(l_factor / half_grid)
    } else {
      half_width / half_grid
    };
    Self::new(n, 0.75, eta, lambda)
  }

  /// `(log_strikes, call_prices)` on the grid centred on `ln F_T + c₁`, on `ln F_T` from expiry on;
  /// NaN prices for a NaN `chf`; no finite log-strike unless `s > 0` and `s` and `t` are finite.
  pub fn price_call_surface(
    &self,
    model: &impl FourierModelExt,
    s: f64,
    r: f64,
    q: f64,
    t: f64,
  ) -> (Array1<f64>, Array1<f64>) {
    let n = self.n;
    let alpha = self.alpha;
    let eta = self.eta;
    let lambda = self.lambda;
    let gamma = eta * lambda / (2.0 * PI);

    let ln_f = s.ln() + (r - q) * t;
    let at_forward = ln_f - 0.5 * n as f64 * lambda;
    if let Some(surface) = settled_surface((n, at_forward, lambda), s, r, q, t) {
      return surface;
    }
    let cumulants = model.cumulants(t);
    // Centre the log-strike grid on the model-implied log-asset mean.
    let mu_t = ln_f + cumulants.c1;
    let b = mu_t - 0.5 * n as f64 * lambda;

    let input = super::pricer::spectrum(model, (n, alpha, eta), b, ln_f, (-r * t).exp(), t);
    let output = frft(input.view(), gamma);

    let mut log_strikes = Array1::<f64>::zeros(n);
    let mut prices = Array1::<f64>::zeros(n);
    for u in 0..n {
      let k_u = b + lambda * u as f64;
      log_strikes[u] = k_u;
      prices[u] = ((-alpha * k_u).exp() * output[u].re / PI).max_or_nan(0.0);
    }
    (log_strikes, prices)
  }

  /// The call interpolated on [`Self::price_call_surface`]: the payoff at `t = 0`; NaN past
  /// expiry and, before it, for an `s` that is not positive or a strike outside the grid.
  pub fn price_call(
    &self,
    model: &impl FourierModelExt,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    t: f64,
  ) -> f64 {
    if let Some(value) = settled_call(s, k, r, q, t) {
      return value;
    }
    let (log_strikes, prices) = self.price_call_surface(model, s, r, q, t);
    let target = k.ln();
    let n = log_strikes.len();
    if !(log_strikes[0] <= target && target <= log_strikes[n - 1]) {
      return f64::NAN;
    }
    for i in 0..n - 1 {
      if log_strikes[i] <= target && target <= log_strikes[i + 1] {
        let w = (target - log_strikes[i]) / (log_strikes[i + 1] - log_strikes[i]);
        return prices[i] * (1.0 - w) + prices[i + 1] * w;
      }
    }
    unreachable!("FRFT Carr-Madan interpolation fall-through despite grid bracketing");
  }

  /// The put by parity on [`Self::price_call`]; the payoff at `t = 0`, NaN past expiry.
  pub fn price_put(
    &self,
    model: &impl FourierModelExt,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    t: f64,
  ) -> f64 {
    parity_put(|| self.price_call(model, s, k, r, q, t), s, k, r, q, t)
  }
}

#[cfg(test)]
mod tests {
  use num_complex::Complex64;

  use super::super::GilPelaezPricer;
  use super::super::bsm::BsmFourier;
  use super::super::heston::HestonFourier;
  use super::*;
  use crate::pricing::heston::HestonParams;

  #[test]
  fn alternating_lengths_and_spacings_match_direct_sums() {
    for (n, gamma) in [
      (1, 0.0),
      (32, 0.013),
      (32, 0.013),
      (32, -0.013),
      (16, 0.013),
      (32, 0.013),
    ] {
      let x = Array1::from_shape_fn(n, |j| {
        Complex64::new((j as f64).sin(), (j as f64 * 0.27).cos())
      });
      let result = frft(x.view(), gamma);
      for (k, &actual) in result.iter().enumerate() {
        let expected = x
          .iter()
          .enumerate()
          .map(|(j, &z)| z * Complex64::new(0.0, -2.0 * PI * gamma * (j * k) as f64).exp())
          .sum::<Complex64>();
        assert!((actual - expected).norm() < 1e-11);
      }
    }
  }

  /// FRFT with γ = 1/N must reproduce the standard forward DFT.
  #[test]
  fn frft_reduces_to_dft_at_unit_gamma() {
    let n = 16usize;
    let x = Array1::from_shape_fn(n, |j| Complex64::new(j as f64, 0.5 * j as f64));
    let frft_out = frft(x.view(), 1.0 / n as f64);
    // Direct DFT.
    let mut dft = Array1::<Complex64>::zeros(n);
    for (k, slot) in dft.iter_mut().enumerate() {
      let mut acc = Complex64::new(0.0, 0.0);
      for j in 0..n {
        let ang = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
        acc += x[j] * Complex64::new(0.0, ang).exp();
      }
      *slot = acc;
    }
    for k in 0..n {
      assert!(
        (frft_out[k] - dft[k]).norm() < 1e-9,
        "FRFT(γ=1/N)[{k}] = {} vs DFT = {}",
        frft_out[k],
        dft[k]
      );
    }
  }

  /// Centred FRFT Carr–Madan against Black–Scholes' `7.94871378854164`, which the Carr–Madan, Lewis
  /// and Gil–Pelaez tests also pin, tighter than the 0-centred FFT reaches.
  #[test]
  fn frft_carr_madan_bsm_reference() {
    let model = BsmFourier { sigma: 0.15 };
    let pricer = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, 12.0);
    let price = pricer.price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
    let expected = 7.94871378854164;
    assert!(
      (price - expected).abs() < 5e-5,
      "FRFT Carr-Madan BSM: got={price}, expected={expected}"
    );
  }

  /// Centred FRFT agrees with Gil–Pelaez on a Heston strike ladder, tighter than the 0-centred FFT
  /// and its loose Fourier tolerance.
  #[test]
  fn frft_carr_madan_heston_matches_gil_pelaez() {
    let model = HestonFourier::new(HestonParams {
      v0: 0.04,
      kappa: 1.5,
      theta: 0.04,
      sigma: 0.3,
      rho: -0.7,
    });
    let s = 100.0;
    let r = 0.03;
    let t = 1.0;
    let pricer = FrftCarrMadanPricer::cumulant_sized(&model, t, 12.0);
    for k in [80.0, 90.0, 100.0, 110.0, 120.0] {
      let frft_price = pricer.price_call(&model, s, k, r, 0.0, t);
      let gp_price = GilPelaezPricer::price_call(&model, s, k, r, 0.0, t);
      assert!(
        (frft_price - gp_price).abs() < 2e-4,
        "Heston K={k}: FRFT={frft_price} vs Gil-Pelaez={gp_price}"
      );
    }
  }

  /// A NaN `chf` leaves every grid price NaN, as on the Carr–Madan grid, not a floored zero.
  #[test]
  fn frft_surface_preserves_nan_from_chf_blowup() {
    struct NanModel;

    impl FourierModelExt for NanModel {
      fn chf(&self, _t: f64, _xi: Complex64) -> Complex64 {
        Complex64::new(f64::NAN, f64::NAN)
      }

      fn cumulants(&self, _t: f64) -> super::super::Cumulants {
        super::super::Cumulants {
          c1: 0.0,
          c2: 0.04,
          c4: Some(0.0),
        }
      }
    }

    let pricer = FrftCarrMadanPricer::default();
    let (_, prices) = pricer.price_call_surface(&NanModel, 100.0, 0.05, 0.0, 1.0);
    assert!(
      prices.iter().all(|p| p.is_nan()),
      "{:?}",
      &prices.as_slice().unwrap()[..4]
    );
  }

  /// A NaN query argument prices NaN: the grid reads `r` and `q`, so a NaN misses the bracket.
  #[test]
  fn frft_nan_query_argument_prices_nan() {
    let model = BsmFourier { sigma: 0.15 };
    let pricer = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, 12.0);
    let nan = f64::NAN;
    for (name, price) in [
      ("r", pricer.price_call(&model, 100.0, 100.0, nan, 0.0, 1.0)),
      ("q", pricer.price_call(&model, 100.0, 100.0, 0.05, nan, 1.0)),
      (
        "tau",
        pricer.price_call(&model, 100.0, 100.0, 0.05, 0.0, nan),
      ),
      ("k", pricer.price_call(&model, 100.0, nan, 0.05, 0.0, 1.0)),
    ] {
      assert!(price.is_nan(), "NaN {name} must price NaN, got {price}");
    }
  }

  /// Out-of-grid strikes return NaN, not a silent zero.
  #[test]
  fn frft_out_of_grid_returns_nan() {
    let model = BsmFourier { sigma: 0.15 };
    let pricer = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, 12.0);
    let deep = pricer.price_call(&model, 100.0, 1e12, 0.05, 0.0, 1.0);
    assert!(deep.is_nan(), "out-of-grid strike must be NaN, got {deep}");
  }

  #[test]
  fn a_representable_strike_step_survives_a_wide_grid() {
    for sigma in [1.0, 2.0] {
      let model = BsmFourier::new(sigma);
      let grid = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, f64::MAX);
      assert_eq!(grid.lambda(), (f64::MAX / 2048.0) * sigma);
    }
    assert!(
      std::panic::catch_unwind(|| FrftCarrMadanPricer::new(4, 1.5, 0.1, f64::INFINITY)).is_err()
    );
    assert!(
      std::panic::catch_unwind(|| FrftCarrMadanPricer::new(4, 1.5, f64::INFINITY, 0.1)).is_err()
    );
  }

  #[test]
  #[should_panic(expected = "lambda must satisfy")]
  fn cumulant_sizing_rejects_a_step_that_rounds_to_zero() {
    let model = BsmFourier::new(1.0);
    let _ = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, f64::from_bits(1));
  }

  #[test]
  #[should_panic(
    expected = "l_factor must satisfy `l_factor.is_finite() && l_factor > 0.0`, got l_factor = NaN"
  )]
  fn cumulant_sizing_rejects_a_non_finite_l_factor() {
    let model = BsmFourier { sigma: 0.2 };
    let _ = FrftCarrMadanPricer::cumulant_sized(&model, 1.0, f64::NAN);
  }

  #[test]
  #[should_panic(expected = "cumulants.c2 must satisfy `c2.is_finite() && c2 > 0.0`, got c2 = 0.0")]
  fn cumulant_sizing_rejects_a_vanishing_second_cumulant() {
    let model = BsmFourier { sigma: 0.2 };
    let _ = FrftCarrMadanPricer::cumulant_sized(&model, 0.0, 12.0);
  }

  #[test]
  #[should_panic(expected = "n must satisfy `n.is_power_of_two()`, got n = 3")]
  fn rejects_a_non_radix_two_grid() {
    let _ = FrftCarrMadanPricer::new(3, 1.5, 0.1, 0.1);
  }

  #[test]
  #[should_panic(
    expected = "lambda must satisfy `lambda.is_finite() && lambda > 0.0`, got lambda = NaN"
  )]
  fn rejects_an_invalid_strike_step() {
    let _ = FrftCarrMadanPricer::new(4, 1.5, 0.1, f64::NAN);
  }
}
