//! Heston and Double-Heston Fourier models.

use num_complex::Complex64;

use super::Cumulants;
use super::FourierModelExt;
use super::exp_remainder_over_square;
use super::heston_cumulants;
use super::mean_integrated_variance;
use crate::pricing::heston::HestonParams;

/// One Heston factor's `(C, D)` at `xi`, `chf = exp(C + D·v0)`.
pub(crate) fn factor_cd(p: &HestonParams, t: f64, xi: Complex64) -> (Complex64, Complex64) {
  let HestonParams {
    kappa,
    theta,
    sigma,
    rho,
    ..
  } = *p;
  let i = Complex64::i();
  let beta = kappa - rho * sigma * i * xi;
  // The moment `iξ + ξ²` as a product: at `ξ = u − i` the sum rounds its `u²` away against 1.
  riccati_cd(beta, xi * (xi + i), kappa * theta, sigma * sigma, t)
}

/// `(C, D)` solving `C' = κθD`, `D' = ½σ²D² − βD − ½m` from zero: the Little-Trap form with `g̃`
/// multiplied out by its denominator `β + d`, which is 0 at `ξ = −i` when `ρσ > κ`.
/// Reference: Albrecher et al. (2007), "The Little Heston Trap", Wilmott, 83–92
pub(crate) fn riccati_cd(
  beta: Complex64,
  moment: Complex64,
  kappa_theta: f64,
  sigma2: f64,
  t: f64,
) -> (Complex64, Complex64) {
  // Zero forcing gives C = D = 0 even when both terms in the denominator underflow at −i.
  if moment == Complex64::ZERO && t.is_finite() {
    return (Complex64::ZERO, Complex64::ZERO);
  }
  let discriminant = beta * beta + sigma2 * moment;
  if sigma2 < f64::MIN_POSITIVE || (discriminant == Complex64::ZERO && beta.norm_sqr() == 0.0) {
    // Either σ² or both terms of d² underflow. Use the linear Riccati limit.
    let integral = |v, drift| -0.5 * moment * mean_integrated_variance(v, beta.re, drift, t);
    return (integral(0.0, kappa_theta), integral(1.0, 0.0));
  }
  // On the inversion contours Re(d²) ≥ 0. The principal root needs no angle there.
  let d = if discriminant.re > 0.0 {
    let re = discriminant.re.midpoint(discriminant.norm()).sqrt();
    Complex64::new(re, discriminant.im / (2.0 * re))
  } else {
    discriminant.sqrt()
  };
  let w = -d * t;
  let exp_dt = w.exp();
  let (decay, t_minus_decay) = if w.norm_sqr() < 1e-4 {
    // At short maturities C depends on t − (1 − exp(−dt))/d, of order dt².
    let gap = -t * w * exp_remainder_over_square(w);
    (t - gap, gap)
  } else {
    let decay = (1.0 - exp_dt) / d;
    (decay, t - decay)
  };

  // (d − β)(d + β) = σ²m. Rationalize whichever factor loses its leading digits.
  let r_minus = if beta.re < 0.0 {
    (beta - d) / sigma2
  } else {
    -moment / (beta + d)
  };
  let z = 0.5 * sigma2 * r_minus * decay;
  let denom = if beta.re < 0.0 && z.re < -0.5 {
    let beta_plus_d = sigma2 * moment / (d - beta);
    exp_dt + 0.5 * beta_plus_d * decay
  } else {
    1.0 + z
  };

  let c_val = if z.norm_sqr() < 1e-6 {
    // 1 − log(1 + z)/z through z⁵, with remainder at most |z|⁶/(7(1 − |z|)).
    let tail = (2..=6)
      .rev()
      .fold(Complex64::ZERO, |p, n| 1.0 / f64::from(n) - z * p);
    kappa_theta * r_minus * (t_minus_decay + decay * z * tail)
  } else {
    let log = if z.norm_sqr() < 0.25 {
      Complex64::new(0.5 * (2.0 * z.re + z.norm_sqr()).ln_1p(), denom.arg())
    } else {
      denom.ln()
    };
    kappa_theta * (r_minus * t - 2.0 * log / sigma2)
  };
  let numerator = -0.5 * moment * decay;
  let d_val = if denom.norm_sqr() < f64::MIN_POSITIVE {
    // The reciprocal can overflow even when the ratio is finite.
    let scale = denom.re.abs().max(denom.im.abs());
    (numerator / scale) / (denom / scale)
  } else {
    numerator / denom
  };
  (c_val, d_val)
}

/// Heston stochastic volatility model for Fourier pricing.
#[derive(Debug, Clone)]
pub struct HestonFourier {
  params: HestonParams,
}

impl HestonFourier {
  /// Panics unless `params` passes [`HestonParams::new`].
  pub fn new(params: HestonParams) -> Self {
    Self {
      params: params.checked(),
    }
  }

  /// Parameters held by this model or returned by the fit.
  pub fn params(&self) -> HestonParams {
    self.params
  }
}

impl FourierModelExt for HestonFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let (c_val, d_val) = factor_cd(&self.params, t, xi);
    (c_val + d_val * self.params.v0).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    heston_cumulants(&self.params, t)
  }
}

/// Double Heston: two independent CIR variance factors, each correlated only with its own spot
/// Brownian motion ($\rho_j$), so the chf of $\ln(S_T/F_T)$ is a sum of two Heston exponents.
/// $$
/// \begin{aligned}
/// dS_t &= (r-q)\\,S_t\\,dt + \sqrt{v_{1,t}}\\,S_t\\,dW_{1,t}^S + \sqrt{v_{2,t}}\\,S_t\\,dW_{2,t}^S \\\\
/// dv_{1,t} &= \kappa_1(\theta_1 - v_{1,t})\\,dt + \sigma_1\sqrt{v_{1,t}}\\,dW_{1,t}^v \\\\
/// dv_{2,t} &= \kappa_2(\theta_2 - v_{2,t})\\,dt + \sigma_2\sqrt{v_{2,t}}\\,dW_{2,t}^v
/// \end{aligned}
/// $$
/// $$
/// \phi_T(u) = \exp\\!\left(\sum_{j=1}^{2}\bigl\[C_j(u,T) + D_j(u,T)\\,v_{j,0}\bigr\]\right)
/// $$
/// $$
/// \begin{aligned}
/// d_j &= \sqrt{(\kappa_j - i\rho_j\sigma_j u)^2 + \sigma_j^2(u^2 + iu)} \\\\
/// g_j &= \frac{\kappa_j - i\rho_j\sigma_j u - d_j}{\kappa_j - i\rho_j\sigma_j u + d_j} \\\\
/// D_j &= \frac{\kappa_j - i\rho_j\sigma_j u - d_j}{\sigma_j^2}\cdot\frac{1 - e^{-d_j T}}{1 - g_j e^{-d_j T}} \\\\
/// C_j &= \frac{\kappa_j\theta_j}{\sigma_j^2}\left\[(\kappa_j - i\rho_j\sigma_j u - d_j)T - 2\ln\\!\left(\frac{1 - g_j e^{-d_j T}}{1 - g_j}\right)\right\]
/// \end{aligned}
/// $$
///
/// Reference: Christoffersen et al. (2009), Manag. Sci. 55, 1914–1932, DOI 10.1287/mnsc.1090.1065
/// Reference: Mehrdoust et al. (2021), J. Comput. Appl. Math. 392, DOI 10.1016/j.cam.2021.113422
#[derive(Debug, Clone)]
pub struct DoubleHestonFourier {
  first: HestonParams,
  second: HestonParams,
}

impl DoubleHestonFourier {
  /// Panics unless both factors pass [`HestonParams::new`].
  pub fn new(first: HestonParams, second: HestonParams) -> Self {
    Self {
      first: first.checked(),
      second: second.checked(),
    }
  }
}

impl FourierModelExt for DoubleHestonFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let (c1, d1) = factor_cd(&self.first, t, xi);
    let (c2, d2) = factor_cd(&self.second, t, xi);

    (c1 + c2 + d1 * self.first.v0 + d2 * self.second.v0).exp()
  }

  /// The factors are independent, so their cumulants add.
  fn cumulants(&self, t: f64) -> Cumulants {
    heston_cumulants(&self.first, t).plus(heston_cumulants(&self.second, t))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn task1_params() -> HestonFourier {
    HestonFourier::new(HestonParams {
      v0: 0.04,
      kappa: 1.5,
      theta: 0.04,
      sigma: 0.3,
      rho: -0.7,
    })
  }

  fn ln_chf(model: &HestonFourier, t: f64, u: f64) -> Complex64 {
    model.chf(t, Complex64::new(u, 0.0)).ln()
  }

  /// `c1 = −i f′(0)` and `c2 = −f″(0)` of `f = ln φ` by central differences at `h = 1e-3`, whose
  /// `O(h²)` truncation and `O(ε/h²)` cancellation both sit far below the `1e-6` tolerance.
  fn fd_c1_c2(model: &HestonFourier, t: f64) -> (f64, f64) {
    let h = 1e-3;
    let f0 = ln_chf(model, t, 0.0);
    let fp = ln_chf(model, t, h);
    let fm = ln_chf(model, t, -h);
    let i_unit = Complex64::i();
    let c1 = (-i_unit * (fp - fm) / (2.0 * h)).re;
    let c2 = (-(fp - 2.0 * f0 + fm) / (h * h)).re;
    (c1, c2)
  }

  /// `c4 = f''''(0)` by the 5-point stencil at `h = 1e-2`, whose `O(ε/h⁴)` rounding, near `1e-7`,
  /// and `O(h²)` truncation limit it to a `c4` far above `1e-7`.
  fn fd_c4(model: &HestonFourier, t: f64) -> f64 {
    let h = 1e-2;
    let f0 = ln_chf(model, t, 0.0);
    let fp1 = ln_chf(model, t, h);
    let fm1 = ln_chf(model, t, -h);
    let fp2 = ln_chf(model, t, 2.0 * h);
    let fm2 = ln_chf(model, t, -2.0 * h);
    ((fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2) / h.powi(4)).re
  }

  /// `c2` against a central finite difference of `ln chf` at `τ = 1` and at `τ = 0.1`.
  #[test]
  fn heston_c2_matches_fd_of_log_chf() {
    let model = task1_params();
    for t in [1.0, 0.1] {
      let (_, c2_fd) = fd_c1_c2(&model, t);
      let c2 = model.cumulants(t).c2;
      let rel = (c2 - c2_fd).abs() / c2_fd.abs();
      assert!(
        rel < 1e-6,
        "t={t}: cumulants().c2={c2}, fd={c2_fd}, rel={rel}"
      );
    }
  }

  /// `c1` against the same finite-difference criterion as `c2`.
  #[test]
  fn heston_c1_matches_fd_of_log_chf() {
    let model = task1_params();
    for t in [1.0, 0.1] {
      let (c1_fd, _) = fd_c1_c2(&model, t);
      let c1 = model.cumulants(t).c1;
      let rel = (c1 - c1_fd).abs() / c1_fd.abs().max(1e-12);
      assert!(
        rel < 1e-6,
        "t={t}: cumulants().c1={c1}, fd={c1_fd}, rel={rel}"
      );
    }
  }

  /// `c4` against a finite difference of `ln chf` at `τ = 1` and at `τ = 5`.
  #[test]
  fn heston_c4_matches_fd_of_log_chf() {
    let model = task1_params();
    for t in [1.0, 5.0] {
      let c4 = model.cumulants(t).c4.unwrap();
      let c4_fd = fd_c4(&model, t);
      let rel = ((c4 - c4_fd) / c4_fd).abs();
      assert!(
        rel < 1e-3,
        "t={t}: cumulants().c4={c4}, fd={c4_fd}, rel={rel}"
      );
    }
  }
}
