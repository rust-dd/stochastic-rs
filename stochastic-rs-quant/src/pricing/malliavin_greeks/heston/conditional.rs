//! Conditional Euler sensitivities for a call. Reference: Giles, Vibrato Monte Carlo
//! sensitivities (2009), §3.1, eq. (7). Gamma conditions on the last active step.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::special::norm_cdf;
use stochastic_rs_distributions::special::norm_pdf;
use stochastic_rs_stochastic::mc::McEstimate;
use stochastic_rs_stochastic::params::VarianceBoundary;

use super::HestonMalliavinGreeks;
use super::estimate;
use super::undefined;
use crate::OptionType;
use crate::pricing::digital::expiry_indicator;
use crate::traits::ProcessExt;

/// The standard normal density at x conditional on the variance shock being ≤ c.
/// The half value at a support edge is the symmetric density limit.
fn selected_density(x: f64, c: f64, rho: f64) -> f64 {
  if rho == 0.0 {
    return norm_pdf(x);
  }
  let gap = c - rho * x;
  let mass = if rho.abs() == 1.0 {
    if gap == 0.0 {
      0.5
    } else if gap > 0.0 {
      1.0
    } else {
      0.0
    }
  } else {
    norm_cdf(gap / ((1.0 - rho) * (1.0 + rho)).sqrt())
  };
  norm_pdf(x) * (mass / norm_cdf(c))
}

impl<S: SeedExt> HestonMalliavinGreeks<S> {
  fn recovered_variance(&self, v: f64, dt: f64, tail: usize) -> f64 {
    let p = self.params;
    v + p.kappa * (p.theta - v) * dt + (tail - 1) as f64 * (p.kappa * p.theta * dt)
  }

  /// Under perfect correlation the first active shock can be the last one. Its deterministic
  /// prefix then leaves a jump in the terminal density, even if no sampled path takes this branch.
  fn at_support_edge(&self, dt: f64) -> bool {
    let p = self.params;
    if p.rho.abs() != 1.0 || self.boundary == VarianceBoundary::Reflect || self.k == 0.0 {
      return false;
    }
    let n = self.n_steps - 1;
    let (first, v) = if p.v0 == 0.0 {
      (1, p.kappa * p.theta * dt)
    } else {
      (0, p.v0)
    };
    if v == 0.0 || n <= first + 1 {
      return false;
    }
    let tail = n - 1 - first;
    if self.boundary == VarianceBoundary::Absorption && tail > 1 && p.kappa * p.theta > 0.0 {
      return false;
    }
    let drift = 1.0 + self.r * dt;
    let cutoff = drift - p.rho * self.recovered_variance(v, dt, tail) / p.sigma;
    self.k.is_finite() && self.k == self.s * drift.powf((n - 1) as f64) * cutoff
  }

  /// Given the prefix and a positive variance, S_T/S_0 = a + bX. The gamma of a call
  /// is (K/S_0)² times the density of this ratio at K/S_0, divided by S_0.
  fn conditional_pair(&self, spot: &Array1<f64>, variance: &Array1<f64>, dt: f64) -> (f64, f64) {
    let n = self.n_steps - 1;
    let terminal = spot[n];
    if !terminal.is_finite() || self.k.is_nan() {
      return (f64::NAN, f64::NAN);
    }
    let deterministic =
      || expiry_indicator(OptionType::Call, terminal, self.k) * (terminal / self.s);
    let Some(j) = (0..n).rev().find(|&j| variance[j] > 0.) else {
      return (
        deterministic(),
        if terminal == self.k { f64::NAN } else { 0.0 },
      );
    };
    let tail = n - 1 - j;
    let drift = 1. + self.r * dt;
    let prefix = (spot[j] / self.s) * drift.powf(tail as f64);
    let a = prefix * drift;
    let v = variance[j];
    let b = prefix.abs() * v.sqrt() * dt.sqrt();
    if b == 0.0 {
      return (deterministic(), 0.0);
    }
    let strike = self.k / self.s;
    let h = (strike - a) / b;
    let (delta, density) = if tail == 0 {
      let pdf = norm_pdf(h);
      (a * norm_cdf(-h) + b * pdf, pdf)
    } else {
      // All later steps have zero observed variance iff the raw step plus the remaining
      // deterministic drift stays ≤ 0. Absorption can have tail > 1 only when κθ = 0.
      let p = self.params;
      let c = -self.recovered_variance(v, dt, tail) / (p.sigma * v.sqrt() * dt.sqrt());
      (
        deterministic(),
        selected_density(h, c, p.rho * prefix.signum()),
      )
    };
    let gamma = if density == 0.0 {
      0.0
    } else {
      (density / b) * strike * strike / self.s
    };
    (delta, gamma)
  }

  /// Call delta integrated over the final Euler stock shock.
  pub fn delta(&self) -> McEstimate<f64> {
    self.delta_gamma_single_pass().0
  }

  /// The last active shock gives gamma. Gamma and its standard error are NaN at a deterministic
  /// strike tie or a jump in the terminal density at the perfectly correlated support edge.
  pub fn gamma(&self) -> McEstimate<f64> {
    self.delta_gamma_single_pass().1
  }

  pub(super) fn delta_gamma_single_pass(&self) -> (McEstimate<f64>, McEstimate<f64>) {
    if self.degenerate_query() {
      return (undefined(), undefined());
    }
    let dt = self.tau / (self.n_steps - 1) as f64;
    let discount = (-self.r * self.tau).exp();
    let model = self.process(self.params.v0, self.seed.clone());
    let (mut sum_d, mut sq_d, mut sum_g, mut sq_g) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..self.n_paths {
      let [s, v] = model.sample();
      let (d, g) = self.conditional_pair(&s, &v, dt);
      let (d, g) = (discount * d, discount * g);
      sum_d += d;
      sq_d += d * d;
      sum_g += g;
      sq_g += g * g;
    }
    let gamma = if self.at_support_edge(dt) {
      undefined()
    } else {
      estimate(sum_g, sq_g, self.n_paths)
    };
    (estimate(sum_d, sq_d, self.n_paths), gamma)
  }
}

#[cfg(test)]
mod tests;
