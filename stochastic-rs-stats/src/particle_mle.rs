//! Particle-filter maximum likelihood for a discrete-time stochastic-volatility model.
//!
//! $$
//! h_t = \mu + \phi(h_{t-1} - \mu) + \sigma_\eta\\,\eta_t,\qquad
//! y_t = e^{h_t/2}\\,\varepsilon_t,\qquad \eta_t, \varepsilon_t \sim \mathcal{N}(0,1)
//! $$
//!
//! $$
//! \log p(y_t \mid h_t) = -\tfrac{1}{2}\bigl(h_t + y_t^2 e^{-h_t} + \ln 2\pi\bigr),\qquad
//! \hat\ell(\mu, \phi, \sigma_\eta) = \sum_t \Bigl[\log \bar\omega_t +
//! \frac{s_t^2}{2R\\,\bar\omega_t^2}\Bigr]
//! $$
//!
//! $$
//! \text{with } \bar\omega_t \text{ and } s_t^2 \text{ the mean and the sample variance of the }
//! R \text{ weights } p(y_t \mid h_t^j)
//! $$
//!
//! One filter seed across the evaluations and a continuous resampling keep the surface continuous.
//!
//! Reference: Kitagawa (1996), JCGS 5(1), 1-25, DOI: 10.1080/10618600.1996.10474692
//! Reference: Pitt (2002), Warwick Economic Research Paper 651
//! Reference: Hürzeler & Künsch (1998), JCGS 7(2), 175-193, DOI: 10.1080/10618600.1998.10474769

use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::SeedExt;

use crate::StatsError;
use crate::input::reject_constant;
use crate::input::validate;
use crate::optim::certificate::Stop;
use crate::optim::certificate::bar;
use crate::optim::search::Coordinate;
use crate::optim::search::NO_VALUE;
use crate::optim::search::simplex_from;
use crate::traits::FloatExt;

mod filter;
mod reading;
#[cfg(test)]
mod tests;

use filter::sv_pf_loglik;

/// Iterations of the simplex at most.
const CAP: u64 = 250;

/// The simplex's first step along each coordinate, and the reading's.
const STEP: f64 = 0.1;

/// Result of a particle-filter MLE fit of the SV model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ParticleMleFit {
  /// Long-run log-variance level $\mu$.
  pub mu: f64,
  /// Log-variance persistence $\phi \in (-1, 1)$.
  pub phi: f64,
  /// Log-variance innovation standard deviation $\sigma_\eta > 0$.
  pub sigma_eta: f64,
  /// Maximised particle-filter log-likelihood.
  pub log_likelihood: f64,
  /// Nelder-Mead iterations.
  pub iterations: usize,
  /// The simplex stopped within 250 iterations, and at its point no step of ±0.1 in `μ`, `atanh φ`
  /// or `ln σ_η` gains on 32 other seeds (paired `t`, one-sided 1 % over the six): a local reading.
  pub converged: bool,
  /// `converged`, `not stationary` or `iteration cap reached`.
  pub message: String,
}

/// SV particle-filter MLE reserves 33 streams per fit. Errors on fewer than 10 returns, non-finite
/// or constant data or no finite start. Panics on zero particles. Typically uses 500–2000.
pub fn fit_sv_particle_mle<T: FloatExt>(
  returns: ArrayView1<T>,
  n_particles: usize,
  seed: &impl SeedExt,
) -> Result<ParticleMleFit, StatsError> {
  assert!(
    n_particles >= 1,
    "n_particles must satisfy `n_particles >= 1`, got n_particles = {n_particles:?}"
  );
  let y = returns
    .iter()
    .map(|v| v.to_f64().unwrap())
    .collect::<Vec<f64>>();
  validate(&y, 10)?;
  reject_constant(&y, "constant series")?;

  // Unconstrained reparameterisation: μ free, φ = tanh(p1) ∈ (-1,1),
  // σ_η = exp(p2) > 0.
  let unpack = |p: &[f64]| -> (f64, f64, f64) { (p[0], p[1].tanh(), p[2].exp()) };

  // Initial guess: μ from log of sample variance, φ persistent, σ_η modest.
  let sample_var = y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64;
  let mu0 = sample_var.ln();
  let phi0 = 0.9_f64;
  let sigma0 = 0.3_f64;
  let start = [mu0, phi0.atanh(), sigma0.ln()];

  let seed = seed.reserve_seeds(1 + reading::STREAMS);
  let on = |stream: u64, p: &[f64]| -> f64 {
    let (mu, phi, sigma_eta) = unpack(p);
    if !(mu.is_finite() && phi.abs() < 0.9999 && sigma_eta > 0.0 && sigma_eta.is_finite()) {
      return NO_VALUE;
    }
    let cost = -sv_pf_loglik(&y, mu, phi, sigma_eta, n_particles, stream);
    if cost.is_finite() { cost } else { NO_VALUE }
  };
  let neg_ll = |p: &[f64]| on(seed, p);
  // A subnormal mean square has a finite log, yet `e^{−h}` then overflows at every particle.
  if neg_ll(&start) >= NO_VALUE {
    return Err(StatsError::Numerical {
      stage: "starting point",
    });
  }

  let coordinates = [(); 3].map(|()| Coordinate::free());
  let (at, iterations, capped) = simplex_from(&neg_ll, &start, &coordinates, STEP, CAP);
  let cost = neg_ll(&at);
  let stop = if capped {
    Stop::Capped
  } else if reading::stationary(&on, &at, STEP, seed, NO_VALUE, bar(cost, y.len())) {
    Stop::Converged
  } else {
    Stop::NotStationary
  };
  let (mu, phi, sigma_eta) = unpack(&at);

  Ok(ParticleMleFit {
    mu,
    phi,
    sigma_eta,
    log_likelihood: -cost,
    iterations,
    converged: stop.converged(),
    message: stop.message(&[]),
  })
}
