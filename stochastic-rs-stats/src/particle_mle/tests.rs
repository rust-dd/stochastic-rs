use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::filter::observation_log_densities;
use super::filter::resample;
use super::reading::gains;
use super::reading::stationary;
use super::*;
use crate::optim::certificate::bar;

/// Simulate the SV model: AR(1) latent log-variance + conditionally
/// Gaussian returns.
fn simulate_sv(mu: f64, phi: f64, sigma_eta: f64, n: usize, seed: u64) -> Array1<f64> {
  let mut normal = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
  let stat_sd = (sigma_eta * sigma_eta / (1.0 - phi * phi)).sqrt();
  let mut h = mu + stat_sd * normal.sample();
  let mut y = Array1::<f64>::zeros(n);
  for t in 0..n {
    let eps = normal.sample();
    y[t] = (h / 2.0).exp() * eps;
    let eta = normal.sample();
    h = mu + phi * (h - mu) + sigma_eta * eta;
  }
  y
}

/// PF-MLE recovers the parameters of simulated SV data: `μ` is the best identified, and `φ` and
/// `σ_η` carry wider bands.
#[test]
fn particle_mle_recovers_sv_params() {
  let (mu_t, phi_t, sig_t) = (-9.0, 0.9, 0.30);
  let returns = simulate_sv(mu_t, phi_t, sig_t, 750, 17);
  let res = fit_sv_particle_mle(returns.view(), 300, &Deterministic::new(4242)).unwrap();
  assert!(res.converged, "PF-MLE optimiser must converge");
  assert_eq!(res.message, "converged");
  assert!(
    (res.mu - mu_t).abs() < 0.7,
    "μ = {} vs true {mu_t} (>0.7 abs off)",
    res.mu
  );
  assert!(
    (res.phi - phi_t).abs() < 0.15,
    "φ = {} vs true {phi_t} (>0.15 abs off)",
    res.phi
  );
  assert!(
    res.sigma_eta > 0.1 && res.sigma_eta < 0.7,
    "σ_η = {} out of plausible [0.1, 0.7] band (true {sig_t})",
    res.sigma_eta
  );
}

#[test]
fn a_nan_log_density_makes_the_particles_maximum_nan() {
  let ln_2pi = (2.0 * std::f64::consts::PI).ln();
  let mut log_obs = [0.0; 3];
  let max = observation_log_densities(&[0.0, -1.0, 2.0], 0.1, ln_2pi, &mut log_obs);
  assert_eq!(max.to_bits(), log_obs[1].to_bits());
  let max = observation_log_densities(&[0.0, f64::NAN, -1.0], 0.1, ln_2pi, &mut log_obs);
  assert!(max.is_nan(), "a NaN particle was dropped: {max}");
}

/// `μ` is a log-variance: returns scaled by `c` shift it by `2 ln c` and leave `φ` and `σ_η`.
#[test]
fn rescaled_returns_shift_mu_by_twice_the_log_scale() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 120, 3);
  let unit = fit_sv_particle_mle(returns.view(), 64, &Deterministic::new(11)).unwrap();
  let c = 1e-7_f64;
  let scaled =
    fit_sv_particle_mle(returns.mapv(|r| r * c).view(), 64, &Deterministic::new(11)).unwrap();
  assert!(
    (scaled.mu - 2.0 * c.ln() - unit.mu).abs() < 1e-6,
    "{scaled:?} against {unit:?}"
  );
  assert!(
    (scaled.phi - unit.phi).abs() < 1e-6,
    "{scaled:?} against {unit:?}"
  );
  assert!(
    (scaled.sigma_eta - unit.sigma_eta).abs() < 1e-6,
    "{scaled:?} against {unit:?}"
  );
}

#[test]
fn a_mean_square_that_underflows_or_overflows_is_a_numerical_error() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 50, 3);
  for c in [1e-170, 1e160] {
    assert_eq!(
      fit_sv_particle_mle(returns.mapv(|r| r * c).view(), 32, &Deterministic::new(11)).unwrap_err(),
      StatsError::Numerical {
        stage: "starting point"
      },
      "c = {c:e}"
    );
  }
}

/// A subnormal mean square has a finite log, but `e^{−h}` then overflows at every particle.
#[test]
fn a_start_without_a_finite_likelihood_is_a_numerical_error() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 50, 3);
  for c in [1e-154, 1e-158] {
    assert_eq!(
      fit_sv_particle_mle(returns.mapv(|r| r * c).view(), 32, &Deterministic::new(11)).unwrap_err(),
      StatsError::Numerical {
        stage: "starting point"
      },
      "c = {c:e}"
    );
  }
}

/// The stationary start `N(μ, σ_η²/(1 − φ²))` does not exist at `|φ| >= 1`.
#[test]
fn the_likelihood_is_nan_without_a_stationary_law() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 20, 3);
  for phi in [1.0, 1.5] {
    assert!(sv_pf_loglik(returns.as_slice().unwrap(), -9.0, phi, 0.3, 16, 11).is_nan());
  }
}

#[test]
fn particle_mle_rejects_a_short_series() {
  let s = Array1::from(vec![0.01, -0.02, 0.005]);
  assert_eq!(
    fit_sv_particle_mle(s.view(), 100, &Deterministic::new(1)).unwrap_err(),
    StatsError::InsufficientData { needed: 10, got: 3 }
  );
}

/// A discrete resampling jumps at such steps, once for each particle that changes its ancestor.
#[test]
fn the_log_likelihood_is_continuous_at_a_fixed_seed() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 300, 5);
  let y = returns.as_slice().unwrap();
  let at = |mu: f64, phi: f64, sigma: f64| sv_pf_loglik(y, mu, phi, sigma, 128, 21);
  let here = at(-9.0, 0.9, 0.3);
  for k in 1..=8 {
    let by = 1e-6 * f64::from(k);
    let moved = [
      at(-9.0 + by, 0.9, 0.3),
      at(-9.0, 0.9 + by, 0.3),
      at(-9.0, 0.9, 0.3 + by),
    ];
    for value in moved {
      assert!(
        (value - here).abs() < 1e-2,
        "{value} against {here} at {by}"
      );
    }
  }
}

#[test]
fn equal_weights_at_the_midpoints_draw_the_particles_themselves() {
  let sorted = [1.0, 2.0, 4.0, 8.0];
  let mut drawn = [0.0; 4];
  resample(&sorted, &[1.0; 4], 4.0, 0.5, &mut drawn);
  assert_eq!(drawn, sorted);
}

/// Half an end particle's weight is a point mass on it; the rest rises linearly to its neighbour.
#[test]
fn an_end_particle_holds_half_its_weight_as_a_point_mass() {
  let mut drawn = [0.0; 4];
  resample(&[0.0, 1.0, 2.0], &[1.0, 0.0, 0.0], 1.0, 0.5, &mut drawn);
  assert_eq!(drawn, [0.0, 0.0, 0.25, 0.75]);
  resample(&[0.0, 1.0, 2.0], &[0.0, 0.0, 1.0], 1.0, 0.5, &mut drawn);
  assert_eq!(drawn, [1.25, 1.75, 2.0, 2.0]);
}

#[test]
fn a_small_change_of_a_weight_moves_each_draw_a_little() {
  let sorted = [0.0, 1.0, 3.0, 4.0, 8.0];
  let (mut drawn, mut moved) = ([0.0; 16], [0.0; 16]);
  resample(&sorted, &[1.0, 2.0, 1.0, 4.0, 2.0], 10.0, 0.25, &mut drawn);
  let by = 1.0 / 1024.0;
  let weights = [1.0, 2.0 + by, 1.0, 4.0, 2.0];
  resample(&sorted, &weights, 10.0 + by, 0.25, &mut moved);
  for (a, b) in drawn.iter().zip(&moved) {
    assert!((a - b).abs() <= 8.0 * by, "{a} against {b}");
  }
  assert!(drawn.windows(2).all(|pair| pair[0] <= pair[1]), "{drawn:?}");
}

#[test]
fn one_particle_is_every_draw() {
  let mut drawn = [0.0; 3];
  resample(&[7.0], &[0.5], 0.5, 0.9, &mut drawn);
  assert_eq!(drawn, [7.0; 3]);
}

/// A made-up cost: a bowl about `(1, −2)` and a level that moves with the stream and the point.
fn bowl(stream: u64, p: &[f64]) -> f64 {
  let jitter = (stream.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64;
  let level = 3.0 * jitter + 0.01 * (jitter - 0.5) * (p[0] + p[1]);
  if p[0] > 5.0 {
    return 1e300;
  }
  level + (p[0] - 1.0).powi(2) + (p[1] + 2.0).powi(2)
}

#[test]
fn the_reading_passes_a_minimum_and_flags_a_point_beside_it() {
  let clear = bar(3.0, 1_000);
  assert!(stationary(&bowl, &[1.0, -2.0], 0.1, 9, 1e300, clear));
  assert!(stationary(&bowl, &[1.04, -2.0], 0.1, 9, 1e300, clear));
  assert!(!stationary(&bowl, &[1.3, -2.0], 0.1, 9, 1e300, clear));
  assert!(!stationary(&bowl, &[1.0, -2.3], 0.1, 9, 1e300, clear));
  let steps = gains(&bowl, &[1.3, -2.0], 0.1, 9, 1e300).unwrap();
  let ascents = steps.iter().filter(|step| step.ascends(clear)).count();
  assert_eq!((steps.len(), ascents), (4, 1));
}

/// With no deviation every positive mean is significant, a rounding error among them: the bar
/// alone keeps it from reading as an ascent.
#[test]
fn a_step_that_gains_a_rounding_on_every_stream_is_not_flagged() {
  let tilted = |stream: u64, p: &[f64]| {
    let level = 1.0 + (stream % 1024) as f64 / 1024.0;
    if p[0] > 0.05 {
      level - f64::powi(2.0, -40)
    } else {
      level
    }
  };
  let clear = bar(1.0, 1_000);
  assert!(stationary(&tilted, &[0.0, 0.0], 0.1, 9, 1e300, clear));
  assert!(!stationary(&tilted, &[0.0, 0.0], 0.1, 9, 1e300, 0.0));
}

#[test]
fn a_step_without_a_value_is_left_out_and_a_point_without_one_is_not_stationary() {
  let steps = gains(&bowl, &[4.95, -2.0], 0.1, 9, 1e300).unwrap();
  assert_eq!(steps.len(), 3);
  assert!(gains(&bowl, &[5.5, -2.0], 0.1, 9, 1e300).is_none());
  let clear = bar(3.0, 1_000);
  assert!(!stationary(&bowl, &[5.5, -2.0], 0.1, 9, 1e300, clear));
}

#[test]
fn successive_fits_skip_all_thirty_two_validation_streams() {
  let returns = simulate_sv(-9.0, 0.9, 0.3, 60, 3);
  let source = Deterministic::new(u64::MAX);
  let reference = source.clone();
  for _ in 0..2 {
    let fit = |seed: &Deterministic| {
      let r = fit_sv_particle_mle(returns.view(), 24, seed).unwrap();
      (
        [r.mu, r.phi, r.sigma_eta, r.log_likelihood].map(f64::to_bits),
        r.iterations,
        r.converged,
        r.message,
      )
    };
    assert_eq!(fit(&source), fit(&reference.clone()));
    for _ in 0..33 {
      reference.next_seed();
    }
    assert_eq!(source.current(), reference.current());
  }
}
