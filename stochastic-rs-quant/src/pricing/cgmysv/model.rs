//! CGMYSV model characteristic function and Fourier integration support.
//!
//! $$
//! \phi_{L_t}(u) = \Phi_t\\!\bigl(\psi_{\mathrm{stdCGMY}}(u),\\;\rho\\,u,\\;v_0\bigr)
//! $$
//!
//! Reference: Kim, Y. S. (2021), arXiv:2101.11001, Sections 2–3.

use num_complex::Complex64;
use stochastic_rs_distributions::special::expm1_over;
use stochastic_rs_distributions::special::gamma;

use crate::error::check_finite;
use crate::error::check_nonnegative;
use crate::error::check_positive;
use crate::pricing::fourier::Cumulants;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::expm1_over_complex;

/// Within this of `α = 1` eq. (3)'s differences over `α − 1` cancel, and the `expm1` form holds the
/// digits eq. (3) keeps beyond it; an mpmath scan finds the two forms equally accurate at the edge.
const ALPHA_ONE_BAND: f64 = 0.1;

/// CGMYSV parameters (Eq. 4): a CGMY jump process `Z_t` run on the CIR clock `𝒱_t = ∫₀ᵗ v_s ds`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CgmysvParams {
  pub(crate) alpha: f64,
  pub(crate) lambda_plus: f64,
  pub(crate) lambda_minus: f64,
  pub(crate) kappa: f64,
  pub(crate) eta: f64,
  pub(crate) zeta: f64,
  pub(crate) rho: f64,
  pub(crate) v0: f64,
}

/// CGMYSV as a [`FourierModelExt`]; its `chf`, and so every price, is NaN at `λ₊ ≤ 1` and from
/// the time `E[e^{L_t}]` turns infinite on.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CgmysvModel {
  pub(crate) params: CgmysvParams,
}

impl CgmysvModel {
  /// Panics if the supplied parameters fail [`CgmysvParams::new`]'s checks.
  #[track_caller]
  pub fn new(params: CgmysvParams) -> Self {
    params.check();
    Self { params }
  }

  checked_inputs! {
    /// Model parameters associated with this evaluation.
    params: CgmysvParams => with_params as CgmysvParams,
  }
}

impl CgmysvParams {
  /// Panics unless all inputs are finite, 0 < α < 2, both tempering rates, κ and ζ are positive,
  /// and η and v₀ are nonnegative. The price coupling ρ can have any finite magnitude.
  // Three jump parameters, three CIR coefficients, the coupling and the initial variance.
  #[allow(clippy::too_many_arguments)]
  #[track_caller]
  pub fn new(
    alpha: f64,
    lambda_plus: f64,
    lambda_minus: f64,
    kappa: f64,
    eta: f64,
    zeta: f64,
    rho: f64,
    v0: f64,
  ) -> Self {
    let params = Self {
      alpha,
      lambda_plus,
      lambda_minus,
      kappa,
      eta,
      zeta,
      rho,
      v0,
    };
    params.check();
    params
  }

  checked_inputs! {
    |p| { p.check(); p };
    /// Activity parameter $\alpha \in (0,2)$ (Y in Cgmy notation).
    alpha: f64 => with_alpha,
    /// Positive tempering $\lambda_+ > 0$ (M in CGMY notation).
    lambda_plus: f64 => with_lambda_plus,
    /// Negative tempering $\lambda_- > 0$ (G in CGMY notation).
    lambda_minus: f64 => with_lambda_minus,
    /// Cir mean reversion rate $\kappa > 0$.
    kappa: f64 => with_kappa,
    /// CIR long-run mean $\eta \ge 0$.
    eta: f64 => with_eta,
    /// Cir volatility of volatility $\zeta > 0$.
    zeta: f64 => with_zeta,
    /// Coupling parameter $\rho$.
    rho: f64 => with_rho,
    /// Initial variance $v_0 \ge 0$.
    v0: f64 => with_v0,
  }

  #[track_caller]
  pub(super) fn check(&self) {
    let alpha = self.alpha;
    assert!(
      alpha > 0.0 && alpha < 2.0,
      "alpha must satisfy `alpha > 0.0 && alpha < 2.0`, got alpha = {alpha:?}"
    );
    check_positive("lambda_plus", self.lambda_plus);
    check_positive("lambda_minus", self.lambda_minus);
    check_positive("kappa", self.kappa);
    check_nonnegative("eta", self.eta);
    check_positive("zeta", self.zeta);
    check_finite("rho", self.rho);
    check_nonnegative("v0", self.v0);
  }

  /// Standard Cgmy normalising constant
  /// $C = \bigl(\Gamma(2-\alpha)(\lambda_+^{\alpha-2}+\lambda_-^{\alpha-2})\bigr)^{-1}$.
  pub fn norm_const(&self) -> f64 {
    let g2a = gamma(2.0 - self.alpha);
    1.0
      / (g2a * (self.lambda_plus.powf(self.alpha - 2.0) + self.lambda_minus.powf(self.alpha - 2.0)))
  }

  /// Lévy symbol of the standard CGMY law (eq. 3); within `ALPHA_ONE_BAND` of `α = 1` (CGMY's
  /// `Y = 1`) its terms over `α − 1` go through `x ln x·expm1(z)/z`, `z = (α − 1) ln x`.
  ///
  /// $$
  /// \psi(u) = \frac{\lambda_+^{\alpha-1}-\lambda_-^{\alpha-1}}{(\alpha-1)\\,D}\\,iu +
  ///   \frac{(\lambda_+-iu)^\alpha - \lambda_+^\alpha + (\lambda_-+iu)^\alpha - \lambda_-^\alpha}
  ///   {\alpha(\alpha-1)\\,D}
  /// $$
  pub fn psi_std_cgmy(&self, u: Complex64) -> Complex64 {
    let (a, lp, lm) = (self.alpha, self.lambda_plus, self.lambda_minus);
    let (i, excess) = (Complex64::i(), a - 1.0);
    let denom_base = lp.powf(a - 2.0) + lm.powf(a - 2.0);
    let (cp, cm) = (Complex64::from(lp), Complex64::from(lm));
    let (drift, jumps) = if excess.abs() < ALPHA_ONE_BAND {
      let rate = |x: f64| x.ln() * expm1_over(excess * x.ln());
      // `(x^α − x)/(α − 1)`: the `x` terms of the four powers cancel exactly, leaving these.
      let lifted = |x: Complex64| {
        let ln = x.ln();
        x * ln * expm1_over_complex(excess * ln)
      };
      let jumps = lifted(cp - i * u) - lifted(cp) + lifted(cm + i * u) - lifted(cm);
      ((rate(lp) - rate(lm)) / denom_base, jumps / (a * denom_base))
    } else {
      let drift = (lp.powf(excess) - lm.powf(excess)) / (excess * denom_base);
      let jumps = (cp - i * u).powf(a) - lp.powf(a) + (cm + i * u).powf(a) - lm.powf(a);
      (drift, jumps / (a * excess * denom_base))
    };
    drift * i * u + jumps
  }

  /// CIR joint chf $E\[e^{ia\mathcal V_t + ib v_t} \mid v_0 = x\]$ (Eq. 2) as one exponential over
  /// `e^{−γt}`, which neither overflows at a small `ζ` nor leaves the principal log branch.
  /// Reference: Albrecher et al. (2007), Wilmott Mag., 83–92
  pub fn cir_joint_chf(&self, t: f64, a: Complex64, b: Complex64, x: f64) -> Complex64 {
    self.log_cir_joint_chf(t, a, b, x).exp()
  }

  fn log_cir_joint_chf(&self, t: f64, a: Complex64, b: Complex64, x: f64) -> Complex64 {
    // At the absorbing state both the terminal variance and its integral vanish identically.
    if self.eta == 0.0 && x == 0.0 && t.is_finite() && a.is_finite() && b.is_finite() {
      return Complex64::ZERO;
    }
    let kappa = self.kappa;
    let zeta2 = self.zeta * self.zeta;
    let i = Complex64::i();

    let gamma = (Complex64::from(kappa * kappa) - 2.0 * zeta2 * i * a).sqrt();
    // κ − γ rationalised: the difference itself cancels to rounding as ζ → 0.
    let kappa_less_gamma = 2.0 * zeta2 * i * a / (kappa + gamma);
    let kappa_b = kappa - i * b * zeta2;
    if kappa_b + gamma == Complex64::ZERO {
      // B(0) is a root of the Riccati equation. B stays there.
      return i * b * (x + kappa * self.eta * t);
    }
    if gamma.norm_sqr() <= f64::EPSILON.sqrt() * kappa * kappa {
      // Near a repeated root 1 − g loses a quarter of the significand. Factor out 2γ
      // analytically, with h = (1 − exp(−γt))/(2γ) tending to t/2.
      let h = 0.5 * t * expm1_over_complex(-gamma * t);
      let denominator = 1.0 + (kappa_less_gamma - i * b * zeta2) * h;
      let ln_a = kappa * self.eta / zeta2 * (kappa_less_gamma * t - 2.0 * denominator.ln());
      let b_val = (i * b * (1.0 - (kappa + gamma) * h) + 2.0 * i * a * h) / denominator;
      return ln_a + b_val * x;
    }
    let g = (kappa_less_gamma - i * b * zeta2) / (kappa_b + gamma);
    let e = (-gamma * t).exp();

    let ln_a =
      kappa * self.eta / zeta2 * (kappa_less_gamma * t - 2.0 * ((1.0 - g * e) / (1.0 - g)).ln());
    let b_num = i * b * (gamma * (1.0 + e) - kappa * (1.0 - e)) + 2.0 * i * a * (1.0 - e);
    let b_val = b_num / ((kappa_b + gamma) * (1.0 - g * e));

    ln_a + b_val * x
  }

  /// Characteristic function of $L_t$ (Eq. 5).
  ///
  /// $\phi_{L_t}(u) = \Phi_t(-i\psi(u),\\,\rho u,\\,v_0)$
  pub fn chf_l(&self, t: f64, u: Complex64) -> Complex64 {
    self.log_transform(t, u, self.psi_std_cgmy(u)).exp()
  }

  fn log_transform(&self, t: f64, u: Complex64, psi: Complex64) -> Complex64 {
    let a = -Complex64::i() * psi;
    let b = Complex64::from(self.rho) * u;
    self.log_cir_joint_chf(t, a, b, self.v0)
  }

  /// Convexity correction $\omega(t) = \ln E\[e^{L_t}\]$; NaN at `λ₊ ≤ 1`, and from the CIR factor's
  /// explosion time on, where that moment is infinite.
  pub fn omega(&self, t: f64) -> f64 {
    let u = -Complex64::i();
    let psi = self.psi_std_cgmy(u);
    let limit = self.explosion_time(psi.re);
    if t >= limit || limit.is_nan() {
      return f64::NAN;
    }
    let log = self.log_transform(t, u, psi);
    // Keep the transform's rounding in range. Close to an explosion only its log may fit.
    if log.re.abs() >= -f64::MIN_POSITIVE.ln() {
      log.re
    } else {
      log.exp().ln().re
    }
  }

  /// The `t` from which `omega` is NaN, `psi` being `ψ(−i)`: 0 at `λ₊ ≤ 1`, else where the Riccati
  /// `B' = ½ζ²B² − κB + psi`, `B(0) = ρ` blows up and `E[e^{L_t}]` with it, `∞` if it never does.
  /// Reference: Andersen & Piterbarg (2007), Finance Stoch. 11(1), 29–50
  pub(crate) fn explosion_time(&self, psi: f64) -> f64 {
    if self.lambda_plus <= 1.0 {
      return 0.0;
    }
    if self.eta == 0.0 && self.v0 == 0.0 {
      return f64::INFINITY;
    }
    let zeta2 = self.zeta * self.zeta;
    let disc = self.kappa * self.kappa - 2.0 * zeta2 * psi;
    let kappa_b = self.kappa - self.rho * zeta2;
    if disc < 0.0 {
      let w = (-disc).sqrt();
      return 2.0 * w.atan2(-kappa_b) / w;
    }
    let gamma = disc.sqrt();
    if kappa_b + gamma >= 0.0 {
      f64::INFINITY
    } else if gamma == 0.0 {
      -2.0 / kappa_b
    } else {
      (-2.0 * gamma / (kappa_b + gamma)).ln_1p() / gamma
    }
  }
}

impl FourierModelExt for CgmysvModel {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let omega = self.params.omega(t);
    let i = Complex64::i();
    let shift = -i * xi * omega;
    if shift.re.abs() >= -f64::MIN_POSITIVE.ln() {
      // The normalized transform can be finite even when its factors are zero and infinity.
      let log = self
        .params
        .log_transform(t, xi, self.params.psi_std_cgmy(xi));
      // Inside the moment strip a purely imaginary frequency has a positive real transform.
      if xi.re == 0.0 && (-1.0..=0.0).contains(&xi.im) {
        return Complex64::from((shift.re + log.re).exp());
      }
      return (shift + log).exp();
    }
    shift.exp() * self.params.chf_l(t, xi)
  }

  /// `c1`, `c2` by fourth-order five-point stencils of `ln chf` at `h = 1e-2` (truncation `O(h⁴)`,
  /// rounding `ε/h²`); `c4` is not computed, its stencil's rounding over `h⁴` being noise.
  fn cumulants(&self, t: f64) -> Cumulants {
    let h = 1e-2;
    let f = |u: f64| self.chf(t, Complex64::new(u, 0.0)).ln();
    let (f2p, fp, f0, fm, f2m) = (f(2.0 * h), f(h), f(0.0), f(-h), f(-2.0 * h));
    Cumulants {
      c1: (-f2p + 8.0 * fp - 8.0 * fm + f2m).im / (12.0 * h),
      c2: -(-f2p + 16.0 * fp - 30.0 * f0 + 16.0 * fm - f2m).re / (12.0 * h * h),
      c4: None,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pricing::fourier::LewisPricer;

  fn paper() -> CgmysvParams {
    CgmysvParams {
      alpha: 0.5184,
      lambda_plus: 25.4592,
      lambda_minus: 4.6040,
      kappa: 1.0029,
      eta: 0.0711,
      zeta: 0.3443,
      rho: -2.0283,
      v0: 0.01115,
    }
  }

  /// A calibration iterate where `κ²ηt/ζ² ≈ 811` overflows `exp` and `base^(−2κη/ζ²)` underflows.
  fn small_zeta() -> CgmysvModel {
    CgmysvModel {
      params: CgmysvParams {
        alpha: 0.026903895236514812,
        lambda_plus: 99.94654878990875,
        lambda_minus: 43.88327435265859,
        kappa: 2.679354497451188,
        eta: 0.08193038626442775,
        zeta: 0.01904131284985643,
        rho: -2.638349514477035,
        v0: 0.00841920903908928,
      },
    }
  }

  /// `ψ` by mpmath at 50 digits: eq. (3)'s `Y = 1` limit at `α = 1`, and eq. (3) beside it, where
  /// its two `1/(α − 1)` terms cancel.
  #[test]
  fn psi_is_its_closed_form_at_and_around_alpha_one() {
    // [alpha, Re u, Im u, Re ψ, Im ψ]
    let rows: [[f64; 5]; 11] = [
      [1.0, 1.0, 0.0, -0.4967122709584561, 0.02923005022301507],
      [
        0.99999999,
        1.0,
        0.0,
        -0.4967122709012182,
        0.029230050605515187,
      ],
      [
        1.00000001,
        1.0,
        0.0,
        -0.4967122710156941,
        0.029230049840514954,
      ],
      [0.5184, 1.0, 0.0, -0.4934461888639707, 0.047992751533444206],
      [1.0, 5.0, 0.0, -11.02427028751554, 2.813365957405119],
      [
        0.99999999,
        5.0,
        0.0,
        -11.024270264419577,
        2.8133659890499914,
      ],
      [1.00000001, 5.0, 0.0, -11.024270310611502, 2.813365925760246],
      [1.0, 3.0, -0.5, -3.8425533134487724, 2.0231702490781864],
      [
        1.00000001,
        3.0,
        -0.5,
        -3.842553320763754,
        2.0231702431142202,
      ],
      [0.5184, 3.0, -0.5, -3.4757500636262995, 2.288153505522367],
      [1.5, 3.0, -0.5, -4.170863571884386, 1.7248497608695201],
    ];
    for [alpha, re, im, want_re, want_im] in rows {
      let params = CgmysvParams { alpha, ..paper() };
      let want = Complex64::new(want_re, want_im);
      let got = params.psi_std_cgmy(Complex64::new(re, im));
      let error = (got - want).norm() / want.norm();
      assert!(
        error < 1e-12,
        "alpha = {alpha}, u = {re} + {im}i: {got} vs {want}, {error:e}"
      );
    }
  }

  #[test]
  fn repeated_and_stationary_roots_have_their_riccati_limits() {
    let p = CgmysvParams::new(0.5, 2.0, 3.0, 1.0, 0.05, 1.0, 2.0, 0.1);
    let i = Complex64::i();
    // With ψ = 1/2 the repeated root is 1. From 2, B(t) = 1 + 1/(1 − t/2).
    assert_eq!(p.explosion_time(0.5), 2.0);
    let from_zero = p.cir_joint_chf(1.0, -0.5 * i, Complex64::ZERO, p.v0);
    assert!((from_zero - 1.0437153745225431).norm() < 1e-14);
    // With ψ = 0 the upper root is 2. From there B stays at 2.
    let stationary = p.cir_joint_chf(1.0, Complex64::ZERO, -2.0 * i, p.v0);
    assert!((stationary - 0.3_f64.exp()).norm() < 1e-14);
  }

  /// Either side of the repeated root, from Kim's unscaled transform at 70 digits.
  #[test]
  fn neighboring_clock_roots_keep_their_first_moment() {
    for (kappa, rho, t, expected) in [
      (0.026932644506870832, 0.0, 0.01, 0.018136625401309298),
      (0.02693264450687083, -5.0, 20.0, 41.52180340561556),
    ] {
      let p = CgmysvParams::new(0.01, 1.01, 100.0, kappa, 1.0, 0.01, rho, 0.5);
      assert!((p.omega(t) - expected).abs() < 1e-10);
      let moment = CgmysvModel::new(p).chf(t, -Complex64::i());
      assert!((moment - 1.0).norm() < 1e-12, "{moment}");
    }
  }

  /// A log moment around 103316, from Kim's unscaled hyperbolic transform at 60 digits.
  #[test]
  fn the_log_moment_and_normalized_chf_outlive_the_unscaled_exponential() {
    let p = CgmysvParams::new(0.01, 1.01, 100.0, 0.01, 0.001, 4.488479977217643, -5.0, 0.5);
    let omega = p.omega(0.5);
    assert!((omega / 103316.04468820979 - 1.0).abs() < 1e-6, "{omega}");
    let moment = CgmysvModel::new(p).chf(0.5, -Complex64::i());
    assert_eq!(moment, Complex64::ONE);
  }

  /// mpmath at 40 digits; the transform's Riccati ODE, integrated by RK4, agrees to 1e-18.
  #[test]
  fn a_small_zeta_chf_and_price_match_mpmath() {
    let model = small_zeta();
    for (xi, want) in [
      (
        0.5,
        Complex64::new(0.9973982291261041, -0.0050978901672321395),
      ),
      (
        5.0,
        Complex64::new(0.7722420717963142, -0.02818955767339433),
      ),
    ] {
      let got = model.chf(0.5, Complex64::new(xi, 0.0));
      assert!((got - want).norm() < 1e-12, "chf at {xi}: {got} vs {want}");
    }
    let got = model.chf(0.5, Complex64::new(3.0, -0.5));
    let want = Complex64::new(0.910175885026733, 0.002887352173093535);
    assert!(
      (got - want).norm() < 1e-12,
      "chf at 3 − i/2: {got} vs {want}"
    );
    // Lewis's ∫₀^{1e-8} head, 1.26e-6 here, is inside the tolerance.
    let call = LewisPricer::price_call(&model, 100.0, 100.0, 0.03, 0.01, 0.5);
    assert!((call - 6.1426157634621505).abs() < 2e-6, "{call}");
  }

  /// No drift-free chf exists once `E[e^{L_t}]` is infinite, past the CIR factor's blow-up (mpmath,
  /// which the Riccati ODE confirms) and at `λ₊ < 1`; the guard also takes `λ₊ = 1`.
  #[test]
  fn the_chf_is_nan_once_the_exponential_moment_explodes() {
    for (params, blow_up) in [
      (
        CgmysvParams {
          zeta: 2.0,
          ..paper()
        },
        3.6432800209919963,
      ),
      (
        CgmysvParams {
          zeta: 5.0,
          ..paper()
        },
        1.3059860516179807,
      ),
      (
        CgmysvParams {
          zeta: 1.0,
          rho: 3.0,
          ..paper()
        },
        1.0092675415357096,
      ),
    ] {
      let model = CgmysvModel { params };
      let before = model.chf(0.99 * blow_up, Complex64::new(1.0, 0.0));
      assert!(before.is_finite(), "{before} before {blow_up}");
      let after = model.chf(1.01 * blow_up, Complex64::new(1.0, 0.0));
      assert!(after.is_nan(), "{after} after {blow_up}");
    }
    let heavy = CgmysvModel {
      params: CgmysvParams {
        lambda_plus: 0.5,
        ..paper()
      },
    };
    assert!(heavy.chf(0.5, Complex64::new(1.0, 0.0)).is_nan());
    assert!(
      CgmysvModel { params: paper() }
        .chf(30.0, Complex64::new(1.0, 0.0))
        .is_finite()
    );
  }

  /// mpmath's 40-digit derivatives of `ln chf` at the paper set, which the stencils meet to 3e-12.
  #[test]
  fn cumulants_are_the_log_chf_derivatives() {
    let model = CgmysvModel { params: paper() };
    for (t, c1, c2) in [
      (0.5, -0.007229657663142576, 0.015960469141563932),
      (1.0, -0.01850432065438014, 0.04144037380264997),
    ] {
      let c = model.cumulants(t);
      assert!((c.c1 - c1).abs() < 1e-10, "t = {t}: c1 {} vs {c1}", c.c1);
      assert!((c.c2 - c2).abs() < 1e-10, "t = {t}: c2 {} vs {c2}", c.c2);
      assert!(c.c4.is_none());
    }
  }

  /// At `ζ = 2` a principal-branch power of `cosh + κ'/γ·sinh` leaves the branch the ODE follows.
  #[test]
  fn a_large_zeta_chf_stays_on_the_branch_of_its_riccati_ode() {
    let params = CgmysvParams {
      zeta: 2.0,
      ..paper()
    };
    let got = params.chf_l(0.5, Complex64::new(194.25, 0.0));
    let want = Complex64::new(0.3270656077906372, 0.1708596916589531);
    assert!((got - want).norm() < 1e-12, "{got} vs {want}");
  }
}
