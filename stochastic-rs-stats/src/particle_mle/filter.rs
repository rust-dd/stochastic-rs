//! The particle MLE's filter: a bootstrap filter on sorted particles with Pitt's continuous
//! resampling, whose log-likelihood is continuous in the parameters at a fixed seed.
//!
//! $$
//! \tilde F(x_1)=\tfrac{\pi_1}{2},\qquad
//! \tilde F(x_{i+1})=\tilde F(x_i)+\tfrac{\pi_i+\pi_{i+1}}{2},\qquad
//! \hat\ell_t=\ln\bar\omega+\frac{s_\omega^2}{2R\\,\bar\omega^2}
//! $$
//!
//! Reference: Pitt (2002), Warwick Economic Research Paper 651, §3·1, §4, §10·1.1, §10·2

use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::traits::SimdFloatExt;

use crate::traits::RealExt;

/// Particle-filter log-likelihood of the SV model at $(\mu, \phi, \sigma_\eta)$; `pf_seed` fixes
/// its normals and resampling uniforms, so the value is continuous in the three at one seed.
pub(super) fn sv_pf_loglik(
  y: &[f64],
  mu: f64,
  phi: f64,
  sigma_eta: f64,
  n_particles: usize,
  pf_seed: u64,
) -> f64 {
  let n = n_particles as f64;
  let ln_2pi = (2.0 * std::f64::consts::PI).ln();
  let stat_sd = (sigma_eta * sigma_eta / (1.0 - phi * phi)).sqrt();
  let mut normal =
    SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(pf_seed ^ 0x1234_5678));
  let mut resample_rng = Deterministic::new(pf_seed ^ 0xA5A5_5A5A).rng();

  let mut h = (0..n_particles)
    .map(|_| mu + stat_sd * normal.sample())
    .collect::<Vec<f64>>();
  let mut drawn = vec![0.0_f64; n_particles];
  let mut weights = vec![0.0_f64; n_particles];

  let mut total = 0.0;
  for (t, &yt) in y.iter().enumerate() {
    h.sort_unstable_by(f64::total_cmp);
    let highest = observation_log_densities(&h, yt, ln_2pi, &mut weights);
    if !highest.is_finite() {
      return f64::NAN;
    }
    let (mut sum, mut squares) = (0.0, 0.0);
    for weight in weights.iter_mut() {
      *weight = (*weight - highest).exp();
      sum += *weight;
      squares += *weight * *weight;
    }
    let mean = sum / n;
    // The sample variance of the weights; one particle has none.
    let variance = if n_particles > 1 {
      (squares - n * mean * mean) / (n - 1.0)
    } else {
      0.0
    };
    total += highest + mean.ln() + 0.5 * variance / (n * mean * mean);

    let u = f64::sample_uniform_simd(&mut resample_rng);
    resample(&h, &weights, sum, u, &mut drawn);
    std::mem::swap(&mut h, &mut drawn);
    if t + 1 < y.len() {
      for hi in h.iter_mut() {
        *hi = mu + phi * (*hi - mu) + sigma_eta * normal.sample();
      }
    }
  }
  total
}

/// Writes each particle's `log p(y_t | h)` into `log_obs` and returns their maximum, NaN if any is.
pub(super) fn observation_log_densities(
  h: &[f64],
  yt: f64,
  ln_2pi: f64,
  log_obs: &mut [f64],
) -> f64 {
  for (lo, &hi) in log_obs.iter_mut().zip(h) {
    *lo = -0.5 * (hi + yt * yt * (-hi).exp() + ln_2pi);
  }
  f64::max_or_nan_fold(log_obs.iter().copied())
}

/// Pitt's continuous resampling: the ascending draws at `(j + u)/M` of the piecewise-linear
/// distribution function through the `sorted` particles, `total` the sum of their `weights`.
pub(super) fn resample(sorted: &[f64], weights: &[f64], total: f64, u: f64, drawn: &mut [f64]) {
  let (last, draws) = (sorted.len() - 1, drawn.len() as f64);
  let mass = |region: usize| 0.5 * (weights[region] + weights[region + 1]) / total;
  // The region `[x_i, x_{i+1}]` a draw falls in, and the distribution function at its left end.
  let (mut region, mut below) = (0, 0.5 * weights[0] / total);
  for (j, slot) in drawn.iter_mut().enumerate() {
    let point = (j as f64 + u) / draws;
    while region + 1 < last && point > below + mass(region) {
      below += mass(region);
      region += 1;
    }
    *slot = if region == last || point <= below {
      sorted[region]
    } else {
      let share = ((point - below) / mass(region)).min(1.0);
      sorted[region] + (sorted[region + 1] - sorted[region]) * share
    };
  }
}
