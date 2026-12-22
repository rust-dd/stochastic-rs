//! Bootstrap (sequential importance resampling) particle filter.
//!
//! $$
//! p(x_t \mid y_{1:t}) \approx \\{x_t^{(i)}, w_t^{(i)}\\}_{i=1}^N,\qquad
//! w_t^{(i)} \propto p(y_t \mid x_t^{(i)})
//! $$
//!
//! The proposal is the prior `p(x_t | x_{t-1})`, which leaves the weight the observation density.
//!
//! Reference: Gordon et al. (1993), IEE Proc. F 140(2), 107-113, DOI: 10.1049/ip-f-2.1993.0015

use std::fmt::Display;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use rand::distr::Distribution;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::traits::RealExt;
use crate::traits::SimdFloatExt;

/// Particle resampling scheme.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResamplingScheme {
  /// Multinomial resampling — independent draws per particle.
  Multinomial,
  /// Systematic resampling — single random offset; lower variance.
  #[default]
  Systematic,
  /// Stratified resampling — one draw per equal-probability stratum.
  Stratified,
}

impl Display for ResamplingScheme {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Multinomial => write!(f, "Multinomial"),
      Self::Systematic => write!(f, "Systematic"),
      Self::Stratified => write!(f, "Stratified"),
    }
  }
}

/// Bootstrap particle filter: `transition` is $x_t = f(x_{t-1}, v_t)$, drawing its noise from the
/// supplied RNG, and `log_observation_lik` is $\log p(y_t | x_t)$.
/// Cloning copies the particles, weights and RNG state. Both callbacks must implement `Clone`.
#[derive(Clone)]
pub struct ParticleFilter<F, G>
where
  F: Fn(ArrayView1<f64>, &mut SimdRng) -> Array1<f64>,
  G: Fn(ArrayView1<f64>, ArrayView1<f64>) -> f64,
{
  /// Current support points of the empirical state distribution.
  pub particles: Array2<f64>,
  /// Particle importance weights stored in log space.
  pub log_weights: Array1<f64>,
  /// State evolution rule between observations.
  pub transition: F,
  /// Log likelihood of an observation conditional on a particle.
  pub log_observation_lik: G,
  /// Method for drawing the next particle population from the current weights.
  pub resampling: ResamplingScheme,
  /// Effective sample size threshold for triggering resampling.
  pub effective_threshold: f64,
  rng: SimdRng,
}

impl<F, G> std::fmt::Debug for ParticleFilter<F, G>
where
  F: Fn(ArrayView1<f64>, &mut SimdRng) -> Array1<f64>,
  G: Fn(ArrayView1<f64>, ArrayView1<f64>) -> f64,
{
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("ParticleFilter")
      .field("particles", &self.particles)
      .field("log_weights", &self.log_weights)
      .field("resampling", &self.resampling)
      .field("effective_threshold", &self.effective_threshold)
      .finish_non_exhaustive()
  }
}

impl<F, G> ParticleFilter<F, G>
where
  F: Fn(ArrayView1<f64>, &mut SimdRng) -> Array1<f64>,
  G: Fn(ArrayView1<f64>, ArrayView1<f64>) -> f64,
{
  /// `n_particles` draws of the initial distribution `init`; panics unless `n_particles >= 1`.
  /// Draws one engine from `seed` for initialization, transitions and resampling.
  pub fn new<I>(
    n_particles: usize,
    init: I,
    transition: F,
    log_observation_lik: G,
    seed: &impl SeedExt,
  ) -> Self
  where
    I: Fn(&mut SimdRng) -> Array1<f64>,
  {
    assert!(
      n_particles >= 1,
      "n_particles must satisfy `n_particles >= 1`, got n_particles = {n_particles:?}"
    );
    let mut rng = seed.rng();
    let first = init(&mut rng);
    let dim = first.len();
    let mut particles = Array2::<f64>::zeros((n_particles, dim));
    for j in 0..dim {
      particles[[0, j]] = first[j];
    }
    for i in 1..n_particles {
      let p = init(&mut rng);
      for j in 0..dim {
        particles[[i, j]] = p[j];
      }
    }
    let log_weights = Array1::<f64>::from_elem(n_particles, -(n_particles as f64).ln());
    Self {
      particles,
      log_weights,
      transition,
      log_observation_lik,
      resampling: ResamplingScheme::default(),
      effective_threshold: 0.5 * n_particles as f64,
      rng,
    }
  }

  fn max_log_weight(&self) -> f64 {
    f64::max_or_nan_fold(self.log_weights.iter().copied())
  }

  /// Mean state across particles, weighted by the current normalised weights.
  pub fn mean_state(&self) -> Array1<f64> {
    let d = self.particles.ncols();
    let max_lw = self.max_log_weight();
    let weights: Vec<f64> = self
      .log_weights
      .iter()
      .map(|&lw| (lw - max_lw).exp())
      .collect();
    let total: f64 = weights.iter().sum();
    let mut m = Array1::<f64>::zeros(d);
    for (i, &weight) in weights.iter().enumerate() {
      let w = weight / total;
      for j in 0..d {
        m[j] += w * self.particles[[i, j]];
      }
    }
    m
  }

  /// Effective sample size $1 / \sum w_i^2$ in the natural scale.
  pub fn effective_sample_size(&self) -> f64 {
    let max_lw = self.max_log_weight();
    let weights: Vec<f64> = self
      .log_weights
      .iter()
      .map(|&lw| (lw - max_lw).exp())
      .collect();
    let total: f64 = weights.iter().sum();
    let normalised: Vec<f64> = weights.iter().map(|&w| w / total).collect();
    1.0 / normalised.iter().map(|w| w * w).sum::<f64>()
  }

  /// One step on `y_t`: its incremental log-likelihood, whose sum is the particle marginal one
  /// (Kitagawa 1996), [`crate::particle_mle`]'s objective; panics if `transition` resizes a state.
  /// $$
  /// \log p(y_t \mid y_{1:t-1}) \approx \log \sum_i w_{t-1,i}\\,p(y_t \mid x_{t,i})
  /// $$
  pub fn step(&mut self, y_t: ArrayView1<f64>) -> f64 {
    let (n, d) = self.particles.dim();
    let mut new_particles = Array2::<f64>::zeros((n, d));
    for i in 0..n {
      let prev = self.particles.row(i);
      let propagated = (self.transition)(prev, &mut self.rng);
      assert!(
        propagated.len() == d,
        "transition's output must satisfy `output.len() == d`, got output.len() = {}, d = {d}",
        propagated.len()
      );
      for j in 0..d {
        new_particles[[i, j]] = propagated[j];
      }
    }
    for i in 0..n {
      self.log_weights[i] += (self.log_observation_lik)(new_particles.row(i), y_t);
    }
    self.particles = new_particles;
    // Before the update the weights summed to 1, so the log of their new total is the incremental
    // log-likelihood, `log Σ_i w_{t-1,i} p(y_t | x_{t,i})`.
    let incremental_loglik = self.normalise_log_weights();
    if self.effective_sample_size() < self.effective_threshold {
      self.resample();
    }
    incremental_loglik
  }

  /// Normalise the log-weights in place; returns the log-sum-exp
  /// normalising constant (the step's incremental log-likelihood).
  fn normalise_log_weights(&mut self) -> f64 {
    let max_lw = self.max_log_weight();
    let log_total: f64 = self
      .log_weights
      .iter()
      .map(|&lw| (lw - max_lw).exp())
      .sum::<f64>()
      .ln()
      + max_lw;
    for lw in self.log_weights.iter_mut() {
      *lw -= log_total;
    }
    log_total
  }

  fn resample(&mut self) {
    let (n, d) = self.particles.dim();
    let max_lw = self.max_log_weight();
    let weights: Vec<f64> = self
      .log_weights
      .iter()
      .map(|&lw| (lw - max_lw).exp())
      .collect();
    let total: f64 = weights.iter().sum();
    let mut cumulative = vec![0.0_f64; n];
    let mut acc = 0.0_f64;
    for i in 0..n {
      acc += weights[i] / total;
      cumulative[i] = acc;
    }
    let n_f = n as f64;
    let mut points = Vec::with_capacity(n);
    match self.resampling {
      ResamplingScheme::Multinomial => {
        for _ in 0..n {
          let u: f64 = f64::sample_uniform_simd(&mut self.rng);
          points.push(u);
        }
      }
      ResamplingScheme::Systematic => {
        let u0: f64 = f64::sample_uniform_simd(&mut self.rng) / n_f;
        for i in 0..n {
          points.push(u0 + i as f64 / n_f);
        }
      }
      ResamplingScheme::Stratified => {
        for i in 0..n {
          let u: f64 = f64::sample_uniform_simd(&mut self.rng) / n_f;
          points.push(i as f64 / n_f + u);
        }
      }
    }
    let mut new_particles = Array2::<f64>::zeros((n, d));
    for (i, &p) in points.iter().enumerate() {
      let mut idx = 0;
      while idx + 1 < n && cumulative[idx] < p {
        idx += 1;
      }
      for j in 0..d {
        new_particles[[i, j]] = self.particles[[idx, j]];
      }
    }
    self.particles = new_particles;
    self.log_weights.fill(-(n as f64).ln());
  }
}

/// A driftless Gaussian random-walk `transition`: component `j` steps by an `N(0, scales[j]²)`
/// draw from the filter's rng; panics unless every scale is positive.
pub fn gaussian_random_walk_transition(
  scales: Array1<f64>,
) -> impl Fn(ArrayView1<f64>, &mut SimdRng) -> Array1<f64> + Clone {
  let laws = scales
    .iter()
    .enumerate()
    .map(|(j, &scale)| {
      assert!(
        scale > 0.0,
        "scales[{j}] must satisfy `scales[{j}] > 0`, got scales[{j}] = {scale}"
      );
      SimdNormal::<f64>::new(0.0, scale)
    })
    .collect::<Vec<_>>();
  move |prev, rng| {
    let d = prev.len();
    let mut out = Array1::<f64>::zeros(d);
    for j in 0..d {
      out[j] = prev[j] + laws[j].sample(rng);
    }
    out
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  use super::*;

  #[test]
  fn particle_filter_tracks_random_walk() {
    let mut truth_dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(1));
    let mut obs_noise = SimdNormal::<f64>::new(0.0, 0.2).seeded(&Deterministic::new(2));
    let n = 200;
    let mut x_true = vec![0.0_f64; n];
    let mut steps = vec![0.0_f64; n];
    let mut obs_buf = vec![0.0_f64; n];
    truth_dist.fill_slice(&mut steps);
    obs_noise.fill_slice(&mut obs_buf);
    for i in 1..n {
      x_true[i] = x_true[i - 1] + steps[i];
    }
    let observations: Vec<f64> = (0..n).map(|i| x_true[i] + obs_buf[i]).collect();
    let scale = 1.0;
    let init_fn =
      move |rng: &mut SimdRng| Array1::from(vec![SimdNormal::<f64>::new(0.0, 1.0).sample(rng)]);
    let transition = move |prev: ArrayView1<f64>, rng: &mut SimdRng| {
      Array1::from(vec![
        prev[0] + SimdNormal::<f64>::new(0.0, scale).sample(rng),
      ])
    };
    let log_obs = move |x: ArrayView1<f64>, y: ArrayView1<f64>| {
      let z = (y[0] - x[0]) / 0.2;
      -0.5 * z * z - 0.2_f64.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
    };
    let mut pf = ParticleFilter::new(500, init_fn, transition, log_obs, &Deterministic::new(7));
    let mut errs = Vec::new();
    for t in 0..n {
      let y = Array1::from(vec![observations[t]]);
      pf.step(y.view());
      let m = pf.mean_state();
      errs.push((m[0] - x_true[t]).abs());
    }
    let mean_err: f64 = errs.iter().sum::<f64>() / errs.len() as f64;
    assert!(mean_err < 1.0, "mean error {mean_err}");
  }

  #[test]
  fn a_cloned_filter_resumes_the_same_random_stream_independently() {
    let mut filter = ParticleFilter::new(
      16,
      |_| Array1::zeros(1),
      gaussian_random_walk_transition(Array1::from_vec(vec![0.5])),
      |x, y| -0.5 * (x[0] - y[0]).powi(2),
      &Deterministic::new(42),
    );
    let y = Array1::from_vec(vec![1.0]);
    filter.step(y.view());
    let mut snapshot = filter.clone();
    let before = filter.particles.clone();
    let log_likelihood = filter.step(y.view());
    assert_eq!(snapshot.particles, before);
    assert_eq!(snapshot.step(y.view()), log_likelihood);
    assert_eq!(snapshot.particles, filter.particles);
    assert_eq!(snapshot.log_weights, filter.log_weights);
  }

  #[test]
  fn ess_falls_after_step_with_skewed_likelihood() {
    let init = move |_rng: &mut SimdRng| Array1::from(vec![0.0_f64]);
    let transition = move |prev: ArrayView1<f64>, rng: &mut SimdRng| {
      Array1::from(vec![prev[0] + SimdNormal::<f64>::new(0.0, 1.0).sample(rng)])
    };
    let log_obs = |x: ArrayView1<f64>, y: ArrayView1<f64>| {
      let z = (y[0] - x[0]) / 0.05;
      -0.5 * z * z
    };
    let mut pf = ParticleFilter::new(100, init, transition, log_obs, &Deterministic::new(13));
    pf.effective_threshold = 0.0;
    let y = Array1::from(vec![3.0_f64]);
    let n = pf.particles.nrows() as f64;
    pf.step(y.view());
    assert!(pf.effective_sample_size() < n);
  }

  #[test]
  fn a_nan_log_weight_makes_the_log_weight_shift_nan() {
    let init = |_rng: &mut SimdRng| Array1::from(vec![0.0_f64]);
    let transition = |prev: ArrayView1<f64>, _rng: &mut SimdRng| prev.to_owned();
    let log_obs = |_x: ArrayView1<f64>, _y: ArrayView1<f64>| 0.0;
    let mut pf = ParticleFilter::new(4, init, transition, log_obs, &Deterministic::new(3));
    pf.log_weights = Array1::from(vec![-1.0, -0.5, -2.0, -3.0]);
    assert_eq!(pf.max_log_weight(), -0.5);
    pf.log_weights[2] = f64::NAN;
    assert!(pf.max_log_weight().is_nan());
  }

  /// The two closures and the generator have no `Debug`, so the filter shows its state only.
  #[test]
  fn the_filter_debugs_its_state_without_its_closures() {
    let init = |_rng: &mut SimdRng| Array1::from(vec![0.0_f64]);
    let transition = |prev: ArrayView1<f64>, _rng: &mut SimdRng| prev.to_owned();
    let log_obs = |_x: ArrayView1<f64>, _y: ArrayView1<f64>| 0.0;
    let pf = ParticleFilter::new(2, init, transition, log_obs, &Deterministic::new(7));
    let text = format!("{pf:?}");
    assert!(text.starts_with("ParticleFilter { particles: "), "{text}");
    assert!(
      text.contains("resampling: Systematic") && text.ends_with(", .. }"),
      "{text}"
    );
  }
}
