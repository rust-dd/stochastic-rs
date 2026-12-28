use std::f64::consts::PI;

use super::DiffusionModel;

/// The normal density; NaN at a variance not above zero.
pub(super) fn gaussian_pdf(x: f64, mean: f64, var: f64) -> f64 {
  if var.is_nan() || var <= 0.0 {
    return f64::NAN;
  }
  let z = (x - mean) / var.sqrt();
  (-0.5 * z * z).exp() / (2.0 * PI * var).sqrt()
}

/// The log of the normal density, finite in tails where the density underflows; NaN as
/// [`gaussian_pdf`].
pub(super) fn gaussian_ln_pdf(x: f64, mean: f64, var: f64) -> f64 {
  GaussianLog::default().at(x, mean, var)
}

#[derive(Default)]
struct GaussianLog {
  variance: f64,
  sigma: f64,
  log_scale: f64,
}

impl GaussianLog {
  #[inline]
  fn at(&mut self, x: f64, mean: f64, var: f64) -> f64 {
    if var.is_nan() || var <= 0.0 {
      return f64::NAN;
    }
    if var != self.variance {
      self.variance = var;
      self.sigma = var.sqrt();
      self.log_scale = 0.5 * (2.0 * PI * var).ln();
    }
    let z = (x - mean) / self.sigma;
    -0.5 * z * z - self.log_scale
  }
}

/// Transition-density approximation method.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum DensityApprox {
  /// Exact closed-form density (must be implemented by the model).
  Exact,
  /// Euler-Maruyama (Gaussian with Euler moments).
  /// Reference: Maruyama (1955), Rend. Circ. Mat. Palermo 4(1), 48-90, DOI: 10.1007/BF02846028
  Euler,
  /// Ozaki local-linearisation; NaN where a step carries the state across zero.
  /// Reference: Ozaki (1992), Stat. Sinica 2(1), 113-135, <https://www.jstor.org/stable/24304999>
  Ozaki,
  /// Shoji-Ozaki (second-order drift correction).
  /// Reference: Shoji & Ozaki (1998), Biometrika 85(1), 240-243, DOI: 10.1093/biomet/85.1.240
  ShojiOzaki,
  /// Elerian / Milstein density.
  /// Reference: Elerian et al. (2001), Econometrica 69(4), 959-993, DOI: 10.1111/1468-0262.00226
  Elerian,
  /// Kessler second-order moment expansion.
  /// Reference: Kessler (1997), Scand. J. Statist. 24(2), 211-229, DOI: 10.1111/1467-9469.00059
  Kessler,
  /// Aït-Sahalia Hermite expansion (must be implemented by the model).
  /// Reference: Aït-Sahalia (2002), Econometrica 70(1), 223-262, DOI: 10.1111/1468-0262.00274
  AitSahalia,
}

const NO_EXACT: &str = "Exact density not implemented for this model";

impl DensityApprox {
  /// The transition density `p(xt | x0)` over `dt` from `t0`: `0.0` outside the method's support,
  /// NaN where it has none, as at a variance not above zero; panics unless `model` has the method.
  pub fn density(&self, model: &dyn DiffusionModel, x0: f64, xt: f64, t0: f64, dt: f64) -> f64 {
    if let Some((mean, var)) = self.normal_moments(model, x0, t0, dt) {
      return gaussian_pdf(xt, mean, var);
    }
    match self {
      DensityApprox::Exact => model.exact_density(x0, xt, t0, dt).expect(NO_EXACT),
      DensityApprox::AitSahalia => Self::density_ait_sahalia(model, x0, xt, t0, dt),
      DensityApprox::Elerian => match Self::ln_density_milstein(model, x0, xt, t0, dt) {
        Some(ln_density) => ln_density.exp(),
        None => DensityApprox::Euler.density(model, x0, xt, t0, dt),
      },
      DensityApprox::Euler
      | DensityApprox::Ozaki
      | DensityApprox::ShojiOzaki
      | DensityApprox::Kessler => unreachable!("a normal method returned above"),
    }
  }

  /// The log of [`density`](Self::density), formed in logs for a normal law and for Elerian's, so
  /// finite where the density underflows; `−∞` outside the support, NaN and panics as `density`.
  pub fn ln_density(&self, model: &dyn DiffusionModel, x0: f64, xt: f64, t0: f64, dt: f64) -> f64 {
    self.log_steps(model, dt)(x0, xt, t0)
  }

  // Keep the normalizer for one path at one parameter vector. The variance may depend on x or t.
  #[inline]
  pub(super) fn log_steps(
    self,
    model: &dyn DiffusionModel,
    dt: f64,
  ) -> impl FnMut(f64, f64, f64) -> f64 + '_ {
    let mut normal = GaussianLog::default();
    move |x0, xt, t0| {
      if matches!(self, DensityApprox::Euler) {
        let (mean, var) = Self::moments_euler(model, x0, t0, dt);
        return normal.at(xt, mean, var);
      }
      if let Some((mean, var)) = self.normal_moments(model, x0, t0, dt) {
        return normal.at(xt, mean, var);
      }
      match self {
        DensityApprox::Exact => model.exact_ln_density(x0, xt, t0, dt).expect(NO_EXACT),
        DensityApprox::AitSahalia => Self::density_ait_sahalia(model, x0, xt, t0, dt).ln(),
        DensityApprox::Elerian => Self::ln_density_milstein(model, x0, xt, t0, dt)
          .unwrap_or_else(|| DensityApprox::Euler.ln_density(model, x0, xt, t0, dt)),
        DensityApprox::Euler
        | DensityApprox::Ozaki
        | DensityApprox::ShojiOzaki
        | DensityApprox::Kessler => unreachable!("a normal method returned above"),
      }
    }
  }

  /// The mean and variance of the four methods whose transition law is a normal.
  #[inline(always)]
  fn normal_moments(
    &self,
    model: &dyn DiffusionModel,
    x0: f64,
    t0: f64,
    dt: f64,
  ) -> Option<(f64, f64)> {
    match self {
      DensityApprox::Euler => Some(Self::moments_euler(model, x0, t0, dt)),
      DensityApprox::Ozaki => Some(Self::moments_ozaki(model, x0, t0, dt)),
      DensityApprox::ShojiOzaki => Some(Self::moments_shoji_ozaki(model, x0, t0, dt)),
      DensityApprox::Kessler => Some(Self::moments_kessler(model, x0, t0, dt)),
      DensityApprox::Exact | DensityApprox::Elerian | DensityApprox::AitSahalia => None,
    }
  }

  /// Ref: Maruyama (1955)
  #[inline]
  fn moments_euler(model: &dyn DiffusionModel, x0: f64, t0: f64, dt: f64) -> (f64, f64) {
    let mu = model.drift(x0, t0);
    let sig = model.diffusion(x0, t0);
    (x0 + mu * dt, sig * sig * dt)
  }

  /// Ozaki's (1992, eqs. 2.6-2.9) local linearisation, `σ` at `x₀` as in `sde::dcOzaki`: NaN where
  /// `K` has no logarithm; where `x₀μ_x = 0`, his eq. 2.12, the step's mean and Euler's variance.
  /// $$
  /// E = x_0 + \mu\\,\frac{e^{\mu_x\Delta}-1}{\mu_x},\qquad
  /// K = \frac{1}{\Delta}\ln\frac{E}{x_0},\qquad
  /// V = \sigma^2\\,\frac{e^{2K\Delta}-1}{2K}
  /// $$
  fn moments_ozaki(model: &dyn DiffusionModel, x0: f64, t0: f64, dt: f64) -> (f64, f64) {
    let mu = model.drift(x0, t0);
    let sig = model.diffusion(x0, t0);
    let mu_x = model.drift_x(x0, t0);
    let euler = sig * sig * dt;

    if mu_x == 0.0 {
      return (x0 + mu * dt, euler);
    }

    let step = mu * (mu_x * dt).exp_m1() / mu_x;
    let k = (step / x0).ln_1p() / dt;
    // On the drift's zero `K = 0`, and the variance is at its limit.
    let var = if x0 == 0.0 || k == 0.0 {
      euler
    } else {
      sig * sig * (2.0 * k * dt).exp_m1() / (2.0 * k)
    };

    (x0 + step, var)
  }

  /// Ref: Shoji & Ozaki (1998)
  fn moments_shoji_ozaki(model: &dyn DiffusionModel, x0: f64, t0: f64, dt: f64) -> (f64, f64) {
    let mu = model.drift(x0, t0);
    let sig = model.diffusion(x0, t0);
    let mu_x = model.drift_x(x0, t0);
    let mu_xx = model.drift_xx(x0, t0);
    let mu_t = model.drift_t(x0, t0);

    let mt = 0.5 * sig * sig * mu_xx + mu_t;
    let lt = mu_x;

    if lt.abs() > 1e-10 {
      let exp_lt = (lt * dt).exp();
      let b2 = sig * sig * ((2.0 * lt * dt).exp() - 1.0) / (2.0 * lt);
      let a = x0 + mu / lt * (exp_lt - 1.0) + mt / (lt * lt) * (exp_lt - 1.0 - lt * dt);
      (a, b2)
    } else {
      let b2 = sig * sig * dt;
      let a = x0 + mu * dt + mt * dt * dt / 2.0;
      (a, b2)
    }
  }

  /// The Milstein step's log-density (Elerian 1998, Theorem 2.1), `−∞` below its support; `None`
  /// where the diffusion is flat in `x` and the step Euler's. In logs: `cosh` overflows from 710.
  /// $$
  /// p(x) = \frac{z^{-1/2}\cosh\sqrt{cz}}{|A|\sqrt{2\pi}}\\,e^{-(c+z)/2},\quad
  /// z = \frac{x-B}{A},\quad A = \tfrac12\sigma\sigma_x\Delta,\quad
  /// B = x_0 + \mu\Delta - A - \frac{\sigma}{2\sigma_x},\quad c = \frac{1}{\sigma_x^2\Delta}
  /// $$
  fn ln_density_milstein(
    model: &dyn DiffusionModel,
    x0: f64,
    xt: f64,
    t0: f64,
    dt: f64,
  ) -> Option<f64> {
    let mu = model.drift(x0, t0);
    let sig = model.diffusion(x0, t0);
    let sig_x = model.diffusion_x(x0, t0);

    if sig_x.abs() < 1e-10 {
      return None;
    }

    let a_coeff = sig * sig_x * dt * 0.5;
    let b_coeff = -0.5 * sig / sig_x + x0 + mu * dt - a_coeff;

    if a_coeff.abs() < 1e-30 {
      return None;
    }

    let z = (xt - b_coeff) / a_coeff;
    let c = 1.0 / (sig_x * sig_x * dt);

    if z <= 0.0 {
      return Some(f64::NEG_INFINITY);
    }

    // `cosh(√(cz)) e^{−(c+z)/2} = ½ e^{−(√c − √z)²/2} (1 + e^{−2√(cz)})`.
    let gap = c.sqrt() - z.sqrt();
    let ln_kernel = -0.5 * gap * gap + (-2.0 * (c * z).sqrt()).exp().ln_1p();
    Some(-0.5 * z.ln() + ln_kernel - (2.0 * a_coeff.abs() * (2.0 * PI).sqrt()).ln())
  }

  /// Kessler's second-order moments as `sde::dcKessler` (2.0.21, with its errata) states them, the
  /// variance with its `x₀²` terms cancelled by hand; not positive, it leaves no density.
  /// $$
  /// E = x_0 + \mu\Delta + c\\,\tfrac{\Delta^2}{2},\qquad
  /// c = \mu\mu_x + \tfrac12\sigma^2\mu_{xx},
  /// $$
  /// $$
  /// V = \sigma^2\Delta +
  /// \bigl\\{2\mu\sigma\sigma_x + \sigma^2(2\mu_x + \sigma_x^2 + \sigma\sigma_{xx})\bigr\\}
  /// \tfrac{\Delta^2}{2} - \mu c\\,\Delta^3 - \tfrac14 c^2\Delta^4
  /// $$
  fn moments_kessler(model: &dyn DiffusionModel, x0: f64, t0: f64, dt: f64) -> (f64, f64) {
    let mu = model.drift(x0, t0);
    let sig = model.diffusion(x0, t0);
    let mu_x = model.drift_x(x0, t0);
    let mu_xx = model.drift_xx(x0, t0);
    let sig_x = model.diffusion_x(x0, t0);
    let sig_xx = model.diffusion_xx(x0, t0);

    let sig2 = sig * sig;
    let d = dt * dt / 2.0;
    let c = mu * mu_x + 0.5 * sig2 * mu_xx;

    let e_x = x0 + mu * dt + c * d;
    let second = 2.0 * mu * sig * sig_x + sig2 * (2.0 * mu_x + sig_x * sig_x + sig * sig_xx);
    let var = sig2 * dt + second * d - mu * c * dt.powi(3) - 0.25 * c * c * dt.powi(4);

    (e_x, var)
  }

  /// Ref: Aït-Sahalia (2002)
  fn density_ait_sahalia(model: &dyn DiffusionModel, x0: f64, xt: f64, t0: f64, dt: f64) -> f64 {
    model
      .ait_sahalia_density(x0, xt, t0, dt)
      .expect("Ait-Sahalia density not implemented for this model")
  }
}

#[cfg(test)]
mod tests;
