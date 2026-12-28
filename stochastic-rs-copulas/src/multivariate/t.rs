//! Multivariate Student-t copula: `t_{Σ,ν}` the `d`-variate t cdf of correlation `Σ`, `t_ν⁻¹` the
//! quantile, `z_j = t_ν⁻¹(u_j)`; every pair tail-dependent at finite `ν`.
//!
//! $$
//! C_{\Sigma,\nu}(u) = t_{\Sigma,\nu}\\!\big(t_\nu^{-1}(u_1), \dots, t_\nu^{-1}(u_d)\big),
//! $$
//!
//! $$
//! c_{\Sigma,\nu}(u) = \frac{f_{\Sigma,\nu}(z)}{\prod_{j=1}^{d} f_\nu(z_j)},
//! \qquad
//! f_{\Sigma,\nu}(z) = \frac{\Gamma\\!\big(\tfrac{\nu+d}{2}\big)}
//! {\Gamma\\!\big(\tfrac{\nu}{2}\big)\\,(\nu\pi)^{d/2}\\,|\Sigma|^{1/2}}
//! \left(1 + \tfrac{1}{\nu}\\,z^\top \Sigma^{-1} z\right)^{-\tfrac{\nu+d}{2}}.
//! $$
//!
//! $$
//! \lambda = 2\\,t_{\nu+1}\big(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)}\big).
//! $$
//!
//! Reference: Demarta, McNeil (2005), 73(1), 111-129, DOI 10.1111/j.1751-5823.2005.tb00254.x.
//! Reference: Embrechts et al. (2003), ch. 8, DOI 10.1016/B978-044450896-6.50010-8.
//! Reference: McNeil, Frey, Embrechts (2015), *Quantitative Risk Management*, Princeton UP, §7.5.
//! Reference: Brent, R.P. (1973), Prentice-Hall, ch. 5 (`localmin`).

use std::collections::HashMap;
use std::sync::OnceLock;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView2;
use ndarray::parallel::prelude::*;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionExt;
use stochastic_rs_distributions::RealExt;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::chi_square::SimdChiSquared;
use stochastic_rs_distributions::studentt::SimdStudentT;

use super::MultivariateFamily;
use super::check_cube;
use super::correlation_matrix::CorrelationMatrix;
use super::correlation_matrix::shrink_to_spd;
use super::genz::chi_scale;
use super::genz::mvt_upper;
use super::genz::open_coordinates;
use super::genz::prioritize;
use super::qmc::sobol_points;
use crate::bivariate::conditional::check_open;
use crate::bivariate::conditional::check_unit;
use crate::bivariate::conditional::inside;
use crate::bivariate::conditional::softplus;
use crate::bivariate::t_copula::cdf::BivariateT;
use crate::correlation::check_defined;
use crate::correlation::kendall_tau;
use crate::error::CopulaError;
use crate::multivariate::on_open_cube;
use crate::optim::localmin;
use crate::student_t;
use crate::student_t::Law;
use crate::student_t::Score;
use crate::student_t::check_nu;
use crate::student_t::ln_gamma_constant;
use crate::traits::MultivariateExt;

/// Multivariate Student-t copula. Fitting estimates ν on a default instance and holds it fixed
/// when supplied to [`Self::new`], [`Self::try_new`] or [`Self::set_nu`].
#[derive(Debug, Clone)]
pub struct TMultivariate {
  /// Degrees of freedom, `0 < nu < inf`; 4 by default.
  nu: f64,
  fixed_nu: bool,
  corr: Option<CorrelationMatrix>,
  /// The cdf's χ scales, a function of `nu` alone, built by the first query that integrates.
  chi: OnceLock<Array1<f64>>,
}

impl Default for TMultivariate {
  fn default() -> Self {
    Self {
      nu: 4.0,
      fixed_nu: false,
      corr: None,
      chi: OnceLock::new(),
    }
  }
}

impl TMultivariate {
  /// The t copula of correlation `corr` and `nu` degrees of freedom; panics unless `corr` is a
  /// correlation matrix and `0 < nu < ∞` with `nu / 2 > 0`.
  pub fn new(corr: Array2<f64>, nu: f64) -> Self {
    Self::try_new(corr, nu).unwrap_or_else(|e| panic!("{e}"))
  }

  /// `new` with the error returned instead of a panic; `nu` is checked first.
  pub fn try_new(corr: Array2<f64>, nu: f64) -> Result<Self, CopulaError> {
    Self::from_parameters(Some(corr), nu, true)
  }

  pub(crate) fn from_parameters(
    corr: Option<Array2<f64>>,
    nu: f64,
    fixed_nu: bool,
  ) -> Result<Self, CopulaError> {
    check_nu(nu)?;
    Ok(Self {
      nu,
      fixed_nu,
      corr: corr.map(CorrelationMatrix::try_new).transpose()?,
      chi: OnceLock::new(),
    })
  }

  #[cfg(feature = "python")]
  pub(crate) fn fixed_nu(&self) -> bool {
    self.fixed_nu
  }

  /// Returns a reference to the internal correlation matrix, if fitted.
  pub fn correlation(&self) -> Option<&Array2<f64>> {
    self.corr.as_ref().map(CorrelationMatrix::corr)
  }

  /// Current degrees of freedom $\nu$.
  pub fn nu(&self) -> f64 {
    self.nu
  }

  /// Overrides $\nu$, skipping the fit's own search; panics unless `0 < nu < ∞` and `nu / 2 > 0`.
  pub fn set_nu(&mut self, nu: f64) {
    check_nu(nu).unwrap_or_else(|e| panic!("{e}"));
    self.nu = nu;
    self.fixed_nu = true;
    self.chi = OnceLock::new();
  }

  fn fitted(&self) -> Result<&CorrelationMatrix, CopulaError> {
    self.corr.as_ref().ok_or(CopulaError::NotFitted)
  }

  /// $\Sigma$ from the sample Kendall τ-b matrix through $\rho_{ij} = \sin(\pi\tau_{ij}/2)$, which
  /// holds for any elliptical copula and so does not depend on $\nu$.
  fn estimate_corr_from_kendall(x: ArrayView2<f64>) -> Result<Array2<f64>, CopulaError> {
    let d = x.ncols();
    let tau = kendall_tau(x)?;
    check_defined(tau.view())?;
    let mut corr = Array2::<f64>::zeros((d, d));
    for i in 0..d {
      corr[[i, i]] = 1.0;
    }
    for i in 0..d {
      for j in (i + 1)..d {
        let rho = (0.5 * std::f64::consts::PI * tau[[i, j]]).sin();
        corr[[i, j]] = rho;
        corr[[j, i]] = rho;
      }
    }
    Ok(corr)
  }

  /// Log-likelihood of the data under `corr` at `nu`, the objective `optimise_nu` maximises with Σ
  /// held fixed.
  fn log_likelihood_for_nu(corr: &CorrelationMatrix, x: ArrayView2<f64>, nu: f64) -> f64 {
    LogDensity::new(corr, nu).rows(x).sum()
  }

  /// Brent's `localmin` on [2.1, 50] to 1e-6 (`eps = t = 1e-6`), the resolution the likelihood's
  /// rounding leaves in ν; a non-finite likelihood scores `+∞`, which the search avoids.
  fn optimise_nu(corr: &CorrelationMatrix, x: ArrayView2<f64>) -> f64 {
    let nll = |nu: f64| {
      let ll = Self::log_likelihood_for_nu(corr, x, nu);
      if ll.is_finite() { -ll } else { f64::INFINITY }
    };
    localmin(2.1, 50.0, 1e-6, 1e-6, nll).0
  }
}

impl MultivariateExt for TMultivariate {
  fn family(&self) -> MultivariateFamily {
    MultivariateFamily::TMultivariate
  }

  /// Demarta & McNeil (2005, §2.3): $X = Z/\sqrt{W}$, $U_j = t_\nu(X_j)$; the normal and $\chi^2$
  /// streams both come from `seed`, which advances between them.
  fn sample<S: SeedExt>(&self, n: usize, seed: &S) -> Result<Array2<f64>, CopulaError> {
    let mut u = self.fitted()?.normals(n, seed);
    let mut chi = SimdChiSquared::<f64>::new(self.nu).seeded(seed);
    let marginal = SimdStudentT::new(self.nu);
    let cdf = |x| inside(marginal.cdf(x).expect("the Student-t law has a cdf"));
    let mut draw_scale = || 1.0 / (chi.sample() / self.nu).max(1e-300).sqrt();
    if u.len() < 4096 {
      for mut row in u.rows_mut() {
        let scale = draw_scale();
        for z in &mut row {
          *z = cdf(*z * scale);
        }
      }
      return Ok(u);
    }

    // Keep chi-square draws in row order. Only the independent CDFs run in parallel.
    for mut row in u.rows_mut() {
      row *= draw_scale();
    }
    u.view_mut()
      .into_par_iter()
      .with_min_len(512)
      .for_each(|x| *x = cdf(*x));
    Ok(u)
  }

  /// Σ from Kendall's τ, shrunk until every eigenvalue is at least `1e-3`. Unless supplied,
  /// ν is estimated by profile likelihood on `[2.1, 50]`.
  fn fit(&mut self, x: ArrayView2<f64>) -> Result<(), CopulaError> {
    if x.ncols() < 2 {
      return Err(CopulaError::InvalidStructure(format!(
        "a t-copula needs dim >= 2, got {}",
        x.ncols()
      )));
    }
    if x.nrows() < 2 {
      return Err(CopulaError::InsufficientData {
        needed: 2,
        got: x.nrows(),
      });
    }
    check_unit(x)?;
    check_open(x)?;
    let corr = CorrelationMatrix::try_new(shrink_to_spd(Self::estimate_corr_from_kendall(x)?))?;
    if !self.fixed_nu {
      self.nu = Self::optimise_nu(&corr, x);
      self.chi = OnceLock::new();
    }
    self.corr = Some(corr);
    Ok(())
  }

  fn check_fit(&self) -> Result<(), CopulaError> {
    self.fitted().map(|_| ())
  }

  fn check_input(&self, x: ArrayView2<f64>) -> Result<(), CopulaError> {
    check_cube(x, self.fitted()?.dim())
  }

  fn pdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
    Ok(self.log_pdf(x)?.mapv(f64::exp))
  }

  fn log_pdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
    self.check_input(x)?;
    let out = LogDensity::new(self.fitted()?, self.nu).rows(x);
    Ok(on_open_cube(x, out))
  }

  /// `T_{R,ν}(t_ν⁻¹(u))` on the closed cube: a zero coordinate gives 0, a unit one drops out; two
  /// left are the bivariate closed form, more Genz–Bretz over Sobol points, prioritized.
  fn cdf(&self, uv: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
    self.check_input(uv)?;
    let corr = self.fitted()?;
    let mut points = None;
    let mut pairs = HashMap::new();
    Ok(
      uv.rows()
        .into_iter()
        .map(|u| match open_coordinates(u).as_deref() {
          None => 0.0,
          Some([]) => 1.0,
          Some(&[i]) => u[i],
          Some(&[i, j]) => pairs
            .entry((i, j))
            .or_insert_with(|| BivariateT::new(corr.corr()[[i, j]], self.nu))
            .copula_cdf(u[i], u[j]),
          Some(open) => {
            let points = points.get_or_insert_with(|| sobol_points(corr.dim()));
            let scale = self.chi.get_or_init(|| chi_scale(self.nu));
            let b: Vec<f64> = open
              .iter()
              .map(|&i| student_t::quantile(u[i], self.nu))
              .collect();
            match prioritize(corr.corr(), open, &b) {
              Some((l, b)) => mvt_upper(&l, &b, points.view(), scale.view()),
              None => {
                let b: Vec<f64> = u.iter().map(|&x| student_t::quantile(x, self.nu)).collect();
                mvt_upper(corr.chol_lower(), &b, points.view(), scale.view())
              }
            }
          }
        })
        .collect(),
    )
  }
}

/// The t copula's log-density at one `(R, ν)`, the point-free parts formed once:
/// `ln c = C_d − ½ ln|R| − ((ν + d)/2) ln(1 + zᵀR⁻¹z/ν) + ((ν + 1)/2) Σ ln(1 + z_j²/ν)`.
struct LogDensity<'a> {
  law: Law,
  inverse: &'a Array2<f64>,
  nu: f64,
  ln_nu: f64,
  /// `C_d − ½ ln|R|`, `C_d = ⌊d/2⌋G + Σ_{k<⌊d/2⌋} ln(1 + (2k + d mod 2)/ν)` from
  /// `G = student_t::ln_gamma_constant(ν)`, the gammas' logarithms cancelled in closed form.
  constant: f64,
}

impl<'a> LogDensity<'a> {
  fn new(corr: &'a CorrelationMatrix, nu: f64) -> Self {
    let d = corr.dim();
    let (pairs, odd) = (d / 2, (d % 2) as f64);
    let rising: f64 = (0..pairs)
      .map(|k| ((2 * k) as f64 + odd) / nu)
      .map(f64::ln_1p)
      .sum();
    Self {
      law: Law::new(nu),
      inverse: corr.inverse(),
      nu,
      ln_nu: nu.ln(),
      constant: pairs as f64 * ln_gamma_constant(nu) + rising - 0.5 * corr.log_det(),
    }
  }

  /// `ln c` of every row of `x`, at the scores the law forms from its body quantiles, with one
  /// buffer for all rows.
  fn rows(&self, x: ArrayView2<f64>) -> Array1<f64> {
    let body = self.law.body_quantiles(x);
    let scores: Vec<Score> = x
      .iter()
      .zip(body.iter())
      .map(|(&p, &t)| self.law.score(p, t))
      .collect();
    let mut w = vec![0.0; x.ncols()];
    scores
      .chunks(x.ncols())
      .map(|row| self.at(row, &mut w))
      .collect()
  }

  /// `ln c` at one row's scores: in the scores where they and `zᵀR⁻¹z` stay finite, else in
  /// `ln|z_j|`, scaled by the largest, so a score past `f64::MAX` keeps its terms.
  fn at(&self, scores: &[Score], w: &mut [f64]) -> f64 {
    for (w, s) in w.iter_mut().zip(scores) {
      *w = s.value;
    }
    let quadratic = self.quadratic(w);
    let (joint, margins) = if quadratic.is_finite() && w.iter().all(|x| (x * x).is_finite()) {
      let margins: f64 = w.iter().map(|&x| (x * x / self.nu).ln_1p()).sum();
      ((quadratic / self.nu).ln_1p(), margins)
    } else {
      let top = scores
        .iter()
        .fold(f64::NEG_INFINITY, |a, s| a.max_or_nan(s.ln_abs()));
      for (w, s) in w.iter_mut().zip(scores.iter()) {
        *w = s.sign() * (s.ln_abs() - top).exp();
      }
      let ln_quadratic = 2.0 * top + self.quadratic(w).ln();
      let margins: f64 = scores
        .iter()
        .map(|s| softplus(2.0 * s.ln_abs() - self.ln_nu))
        .sum();
      (softplus(ln_quadratic - self.ln_nu), margins)
    };
    let d = scores.len() as f64;
    self.constant - 0.5 * (self.nu + d) * joint + 0.5 * (self.nu + 1.0) * margins
  }

  fn quadratic(&self, w: &[f64]) -> f64 {
    w.iter()
      .enumerate()
      .map(|(i, &a)| {
        a * w
          .iter()
          .enumerate()
          .map(|(j, &b)| self.inverse[[i, j]] * b)
          .sum::<f64>()
      })
      .sum()
  }
}

#[cfg(test)]
mod tests;
