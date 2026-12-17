//! Monte Carlo pricing under a pre-calibrated leverage surface.

use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::mc::McEstimate;

use super::HestonSlvParams;
use super::LeverageSurface;
use crate::OptionType;
use crate::pricing::digital::expired;
use crate::pricing::digital::not_positive;
use crate::pricing::digital::vanilla_payoff;
use crate::pricing::mc_stats::pathless;
use crate::pricing::mc_stats::std_err_from_sums;
use crate::traits::ModelPricer;
use crate::traits::RealExt;
use crate::traits::VanillaEuropeanCall;

/// A queried rate matches the calibration's up to float round-trip noise (rates are about `1e-2`),
/// not within a tolerance band.
const RATE_MATCH_TOL: f64 = 1e-12;

/// Heston-SLV Monte Carlo under a calibrated leverage surface: NaN outside the surface's `(s, tau)`
/// extent, where it would hold flat, and, from [`new`](Self::new), at rates other than its own.
#[derive(Debug, Clone)]
pub struct HestonSlvPricer<S: SeedExt = Unseeded> {
  /// Model parameters.
  pub params: HestonSlvParams,
  /// Calibrated leverage surface.
  pub leverage: LeverageSurface,
  /// The `(r, q)` [`leverage`](Self::leverage) was calibrated at, which each query's rates must
  /// match, or `None` without provenance; it never prices.
  pub calibration_rates: Option<(f64, f64)>,
  /// Number of MC paths.
  pub n_paths: usize,
  /// Time-discretization steps per year.
  pub steps_per_year: usize,
  /// Each call draws from a clone, so a `Deterministic` seed replays.
  pub seed: S,
}

impl HestonSlvPricer {
  /// A pricer for a surface calibrated at `(r, q)`, which prices NaN at any other rates: `L(S, t)`
  /// depends on the drift it was fitted under.
  pub fn new(params: HestonSlvParams, leverage: LeverageSurface, r: f64, q: f64) -> Self {
    Self {
      params,
      leverage,
      calibration_rates: Some((r, q)),
      n_paths: 100_000,
      steps_per_year: 200,
      seed: Unseeded,
    }
  }

  /// A pricer for a `leverage` with no rate provenance, rejecting no query rate; a surface
  /// calibrated at a rate and priced this way does not reprice its fit.
  pub fn unanchored(params: HestonSlvParams, leverage: LeverageSurface) -> Self {
    Self {
      params,
      leverage,
      calibration_rates: None,
      n_paths: 100_000,
      steps_per_year: 200,
      seed: Unseeded,
    }
  }
}

impl<S: SeedExt> HestonSlvPricer<S> {
  /// Sets the number of simulated paths per price estimate.
  pub fn with_paths(mut self, n: usize) -> Self {
    self.n_paths = n;
    self
  }

  /// Sets the time grid resolution in steps per year.
  pub fn with_steps_per_year(mut self, n: usize) -> Self {
    self.steps_per_year = n;
    self
  }

  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> HestonSlvPricer<S2> {
    HestonSlvPricer {
      params: self.params,
      leverage: self.leverage,
      calibration_rates: self.calibration_rates,
      n_paths: self.n_paths,
      steps_per_year: self.steps_per_year,
      seed,
    }
  }

  /// Whether `(r, q)` is the pair the surface was calibrated at; always for an unanchored pricer.
  fn rates_match(&self, r: f64, q: f64) -> bool {
    self
      .calibration_rates
      .is_none_or(|(r0, q0)| (r - r0).abs() <= RATE_MATCH_TOL && (q - q0).abs() <= RATE_MATCH_TOL)
  }

  /// The call price with its Monte Carlo error bar; with no sample, the payoff at `tau = 0` and NaN
  /// in every field where [`price_call`](ModelPricer::price_call) is NaN.
  pub fn price_call_estimate(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> McEstimate<f64> {
    if let Some(payoff) = expired(tau, &[r, q], || vanilla_payoff(OptionType::Call, s, k)) {
      return pathless(payoff);
    }
    if not_positive(&[s, k]) || !(self.rates_match(r, q) && self.leverage.covers(s, tau)) {
      return pathless(f64::NAN);
    }
    let n_steps = ((tau * self.steps_per_year as f64).round() as usize).max(1);
    let dt = tau / n_steps as f64;
    let sqrt_dt = dt.sqrt();
    let sigma_mixed = self.params.sigma_mixed();
    let rho_bar = (1.0 - self.params.heston.rho * self.params.heston.rho).sqrt();

    let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&self.seed.clone());
    let mut payoff_sum = 0.0;
    let mut payoff_sq_sum = 0.0;

    for _ in 0..self.n_paths {
      let mut x = s.ln();
      let mut v = self.params.heston.v0;

      for step in 0..n_steps {
        let t = step as f64 * dt;
        let dw_v = normals.sample() * sqrt_dt;
        let dw_ind = normals.sample() * sqrt_dt;
        let dw_x = self.params.heston.rho * dw_v + rho_bar * dw_ind;

        let v_pos = v.max(0.0);
        let sqrt_v = v_pos.sqrt();
        let s_curr = x.exp();

        let l = self.leverage.interpolate(s_curr, t);

        // Full truncation, as `HestonSlv` steps: `v` keeps its sign and every read is `v_pos`.
        v = v
          + self.params.heston.kappa * (self.params.heston.theta - v_pos) * dt
          + sigma_mixed * sqrt_v * dw_v;

        let drift = (r - q) - 0.5 * l * l * v_pos;
        x += drift * dt + l * sqrt_v * dw_x;
      }

      let s_t = x.exp();
      let payoff = (s_t - k).max_or_nan(0.0);
      payoff_sum += payoff;
      payoff_sq_sum += payoff * payoff;
    }

    let discount = (-r * tau).exp();
    McEstimate {
      mean: discount * payoff_sum / self.n_paths as f64,
      std_err: discount * std_err_from_sums(payoff_sum, payoff_sq_sum, self.n_paths),
      n_samples: self.n_paths,
    }
  }
}

impl<S: SeedExt> ModelPricer for HestonSlvPricer<S> {
  /// The payoff at `tau = 0`; NaN past expiry and, before it, at a spot or strike not positive, an
  /// `(s, tau)` off [`LeverageSurface::covers`] or rates other than its calibration's.
  fn price_call(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
    self.price_call_estimate(s, k, r, q, tau).mean
  }
}

/// European vanilla call: the particle simulation averages $(S_T-K)^+$
/// under a log-spot drifted at $r-q$, so the default forward applies.
impl<S: SeedExt> VanillaEuropeanCall for HestonSlvPricer<S> {}

#[cfg(test)]
mod tests;
