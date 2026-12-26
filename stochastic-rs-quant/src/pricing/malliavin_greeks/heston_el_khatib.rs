use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::mc::McEstimate;
use stochastic_rs_stochastic::params::VarianceBoundary;

use super::HestonMalliavinGreeks;
use super::estimate;
use super::undefined;
use crate::OptionType;
use crate::pricing::digital::expiry_indicator;
use crate::pricing::digital::vanilla_payoff;

/// The shift adds ε dt to the spot driver and ρ ε dt to the variance driver.
/// Store L times each tangent so a later weight never multiplies an overflowing derivative.
struct DirectionalPath {
  spot: f64,
  carried: f64,
  exposure: f64,
  brownian: f64,
  local: f64,
  d_local: f64,
  local_d_spot: f64,
  local_d_carried: f64,
  local_d_exposure: f64,
}

impl DirectionalPath {
  fn new(spot: f64, variance: f64) -> Self {
    Self {
      spot,
      carried: variance,
      exposure: 0.0,
      brownian: 0.0,
      local: 1.0,
      d_local: 0.0,
      local_d_spot: 0.0,
      local_d_carried: 0.0,
      local_d_exposure: 0.0,
    }
  }

  /// On x > 0 the factor is 1/(1 + Var[σ ΔW/(2√x)]). Its continuous extension in |x|
  /// vanishes at the kink on both sides, so integration by parts has no boundary jump.
  fn localize(&mut self, scale: f64) {
    let x = self.carried;
    if x == 0.0 {
      self.local = 0.0;
      self.d_local = 0.0;
      self.local_d_spot = 0.0;
      self.local_d_carried = 0.0;
      self.local_d_exposure = 0.0;
      return;
    }
    let denom = x.abs() + scale;
    let factor = x.abs() / denom;
    self.d_local =
      factor * self.d_local + x.signum() * (scale / denom) * (self.local_d_carried / denom);
    self.local *= factor;
    self.local_d_spot *= factor;
    self.local_d_carried *= factor;
    self.local_d_exposure *= factor;
  }

  fn advance<S: SeedExt>(
    &mut self,
    model: &HestonMalliavinGreeks<S>,
    dt: f64,
    dw_s: f64,
    dw_v: f64,
  ) {
    let p = model.params;
    self.localize(0.25 * p.sigma * p.sigma * dt);

    let variance = self.carried.max(0.0);
    let vol = variance.sqrt();
    let (d_var, d_vol) = if self.carried > 0.0 {
      (self.local_d_carried, 0.5 * self.local_d_carried / vol)
    } else {
      (0.0, 0.0)
    };
    self.brownian += dw_s;
    self.exposure += vol * dt;
    self.local_d_exposure += d_vol * dt;

    let s = self.spot;
    let ds = self.local_d_spot;
    self.spot = s + model.r * s * dt + s * vol * dw_s;
    self.local_d_spot =
      ds + model.r * ds * dt + (ds * vol + s * d_vol) * dw_s + self.local * s * vol * dt;

    // Cozma & Reisinger, arXiv:1704.07321, (1.4)–(1.6). With full truncation a negative
    // state still carries its tangent even though drift and diffusion see zero slope.
    let dv = p.kappa * (p.theta - variance) * dt + p.sigma * vol * dw_v;
    self.carried += dv;
    self.local_d_carried +=
      -p.kappa * d_var * dt + p.sigma * (d_vol * dw_v + self.local * vol * p.rho * dt);
    match model.boundary {
      VarianceBoundary::FullTruncation => {}
      VarianceBoundary::Absorption => {
        if self.carried <= 0.0 {
          self.carried = 0.0;
          self.local_d_carried = 0.0;
        }
      }
      VarianceBoundary::Reflect => {
        if self.carried < 0.0 {
          self.carried = -self.carried;
          self.local_d_carried = -self.local_d_carried;
        }
      }
      _ => unreachable!("unsupported variance boundary"),
    }
  }

  fn delta_numerator(&self, strike: f64) -> f64 {
    let indicator = expiry_indicator(OptionType::Call, self.spot, strike);
    if self.exposure == 0.0 {
      return indicator * self.spot;
    }
    let payoff = vanilla_payoff(OptionType::Call, self.spot, strike);
    let weight = (self.local * self.brownian - self.d_local
      + self.local_d_exposure / self.exposure)
      / self.exposure;
    payoff * weight + indicator * (self.spot - self.local_d_spot / self.exposure)
  }
}

impl<S: SeedExt> HestonMalliavinGreeks<S> {
  /// Localized El-Khatib call delta (arXiv:0904.3247, Props. 4–5). The pathwise remainder avoids
  /// division by a vanishing directional derivative. For zero exposure the weight is zero.
  ///
  /// $$
  /// H=\frac{1}{\sum_j\sqrt{V_j}\,\Delta t} \prod_j\frac{|x_j|}{|x_j|+\sigma^2\Delta t/4}.
  /// $$
  ///
  /// $$
  /// \Delta = \frac{e^{-rT}}{S_0}\mathbb{E}\left[
  /// f(S_T)(H W_T - D_u H) + f'(S_T)(S_T - H D_u S_T)\right].
  /// $$
  pub fn delta_el_khatib(&self) -> McEstimate<f64> {
    if self.degenerate_query() {
      return undefined();
    }
    let dt = self.tau / (self.n_steps - 1) as f64;
    let normal = SimdNormal::new(0.0, dt.sqrt());
    let seed = self.seed.clone();
    let mut normal_s = normal.seeded(&seed.derive());
    let mut normal_perp = normal.seeded(&seed.derive());
    let rho = self.params.rho;
    let corr_scale = (1.0 - rho * rho).max(0.0).sqrt();
    let discount = (-self.r * self.tau).exp();
    let (mut sum, mut sum_sq) = (0.0, 0.0);

    for _ in 0..self.n_paths {
      let mut path = DirectionalPath::new(self.s, self.params.v0);
      for _ in 1..self.n_steps {
        let dw_s = normal_s.sample();
        let dw_v = rho * dw_s + corr_scale * normal_perp.sample();
        path.advance(self, dt, dw_s, dw_v);
      }
      let contribution = discount * (path.delta_numerator(self.k) / self.s);
      sum += contribution;
      sum_sq += contribution * contribution;
    }

    estimate(sum, sum_sq, self.n_paths)
  }
}

#[cfg(test)]
mod tests;
