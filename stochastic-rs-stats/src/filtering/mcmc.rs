//! Random-walk Metropolis–Hastings sampler of a user-supplied log-target.
//!
//! The proposal is a Gaussian random walk with a diagonal step scale.
//!
//! Reference: Metropolis et al. (1953), J. Chem. Phys. 21(6), 1087-1092, DOI: 10.1063/1.1699114
//! Reference: Hastings (1970), Biometrika 57(1), 97-109, DOI: 10.1093/biomet/57.1.97

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use crate::StatsError;
use crate::traits::SimdFloatExt;

/// Result of a Metropolis-Hastings run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MhResult {
  /// Sampled chain after burn-in (rows = iterations, cols = parameter dims).
  pub samples: Array2<f64>,
  /// Burn-in samples (rows = burn-in iterations).
  pub burn_in_samples: Array2<f64>,
  /// Empirical acceptance rate over the post-burn-in chain.
  pub acceptance_rate: f64,
  /// Posterior log-probabilities along the post-burn-in chain.
  pub log_targets: Array1<f64>,
}

/// Metropolis chain from one root after `burn_in`, with `−∞` off support. Errors on a non-finite
/// start. Panics if scales and `initial` differ in length or `n_samples == 0`.
pub fn random_walk_metropolis<F>(
  initial: ArrayView1<f64>,
  log_target: F,
  proposal_scale: ArrayView1<f64>,
  n_samples: usize,
  burn_in: usize,
  seed: &impl SeedExt,
) -> Result<MhResult, StatsError>
where
  F: Fn(ArrayView1<f64>) -> f64,
{
  let dim = initial.len();
  // The message formats `initial.len()`, not `dim`: a borrowed `dim` slows the sampling loop.
  assert!(
    proposal_scale.len() == dim,
    "proposal_scale must satisfy `proposal_scale.len() == initial.len()`, got proposal_scale.len() = {}, initial.len() = {}",
    proposal_scale.len(),
    initial.len()
  );
  assert!(
    n_samples >= 1,
    "n_samples must satisfy `n_samples >= 1`, got n_samples = {n_samples:?}"
  );
  let mut current = initial.to_owned();
  let mut current_logp = log_target(current.view());
  if !current_logp.is_finite() {
    return Err(StatsError::DegenerateData(
      "log target is not finite at the initial point",
    ));
  }

  // Keep the acceptance and proposal streams at offsets 0 and 1 from one root.
  let seed = seed.reserve_seeds(1);
  let mut rng = Deterministic::new(seed).rng();
  let mut dist_unit =
    SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed.wrapping_add(1)));
  let mut burn_buf = Array2::<f64>::zeros((burn_in, dim));
  let mut samples = Array2::<f64>::zeros((n_samples, dim));
  let mut log_targets = Array1::<f64>::zeros(n_samples);
  let mut accepted = 0usize;
  let mut proposal = current.clone();
  let reversed = current.strides()[0] < 0;
  for it in 0..(burn_in + n_samples) {
    // A reversed input keeps its stride when cloned. Draws belong to logical coordinates.
    let draws = proposal.as_slice_memory_order_mut().unwrap();
    dist_unit.fill_slice(draws);
    if reversed {
      draws.reverse();
    }
    for j in 0..dim {
      proposal[j] = current[j] + proposal_scale[j] * proposal[j];
    }
    let prop_logp = log_target(proposal.view());
    let log_alpha = prop_logp - current_logp;
    let u: f64 = f64::sample_uniform_simd(&mut rng);
    let accept = log_alpha >= 0.0 || u.ln() < log_alpha;
    if accept && prop_logp.is_finite() {
      std::mem::swap(&mut current, &mut proposal);
      current_logp = prop_logp;
      if it >= burn_in {
        accepted += 1;
      }
    }
    if it < burn_in {
      for j in 0..dim {
        burn_buf[[it, j]] = current[j];
      }
    } else {
      let row = it - burn_in;
      for j in 0..dim {
        samples[[row, j]] = current[j];
      }
      log_targets[row] = current_logp;
    }
  }

  Ok(MhResult {
    samples,
    burn_in_samples: burn_buf,
    acceptance_rate: accepted as f64 / n_samples as f64,
    log_targets,
  })
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;

  use super::*;

  #[test]
  fn accepted_and_rejected_proposals_follow_the_seeded_walk() {
    let seed = 43;
    let initial = ndarray::array![0.2, 0.1, -0.5];
    let scales = ndarray::array![1.0, 0.5, 0.25];
    let target = |x: ArrayView1<f64>| -0.5 * x.dot(&x);
    let start = initial.slice(ndarray::s![..;-1]);
    let run = random_walk_metropolis(
      start,
      target,
      scales.view(),
      100,
      19,
      &Deterministic::new(seed),
    )
    .unwrap();
    let mut rng = Deterministic::new(seed).rng();
    let mut law = SimdNormal::new(0.0, 1.0).seeded(&Deterministic::new(seed + 1));
    let mut state = start.to_owned();
    let mut accepted = 0;
    for (i, row) in run
      .burn_in_samples
      .rows()
      .into_iter()
      .chain(run.samples.rows())
      .enumerate()
    {
      let mut draw = [0.0; 3];
      law.fill_slice(&mut draw);
      let mut proposed = state.clone();
      for j in 0..3 {
        proposed[j] += scales[j] * draw[j];
      }
      let delta = target(proposed.view()) - target(state.view());
      let u = f64::sample_uniform_simd(&mut rng);
      if delta >= 0.0 || u.ln() < delta {
        state = proposed;
        accepted += usize::from(i >= 19);
      }
      assert_eq!(row, state);
      if i >= 19 {
        assert_eq!(
          run.log_targets[i - 19].to_bits(),
          target(state.view()).to_bits()
        );
      }
    }
    assert!(accepted > 0 && accepted < 100);
    assert_eq!(run.acceptance_rate, accepted as f64 / 100.0);
  }

  #[test]
  fn a_valid_chain_draws_one_root_and_reseeding_replays_it() {
    let seed = Deterministic::new(u64::MAX);
    let initial = Array1::from(vec![0.0]);
    let scale = Array1::from(vec![0.5]);
    let run = |start: f64| {
      random_walk_metropolis(
        initial.view(),
        |x| start - 0.5 * x[0] * x[0],
        scale.view(),
        16,
        2,
        &seed,
      )
    };
    assert!(run(f64::NAN).is_err());
    assert_eq!(seed.current(), u64::MAX);
    let first = run(0.0).unwrap().samples;
    let reference = Deterministic::new(u64::MAX);
    reference.next_seed();
    assert_eq!(seed.current(), reference.current());
    assert_ne!(first, run(0.0).unwrap().samples);
    seed.reseed(u64::MAX);
    assert_eq!(first, run(0.0).unwrap().samples);
  }

  #[test]
  fn mh_recovers_standard_normal_moments() {
    let init = Array1::from(vec![0.0_f64]);
    let log_target = |x: ArrayView1<f64>| -0.5 * x[0] * x[0];
    let scale = Array1::from(vec![2.0_f64]);
    let res = random_walk_metropolis(
      init.view(),
      log_target,
      scale.view(),
      20_000,
      2_000,
      &Deterministic::new(17),
    )
    .unwrap();
    let mean = res.samples.column(0).iter().sum::<f64>() / 20_000.0;
    let var = res
      .samples
      .column(0)
      .iter()
      .map(|v| (v - mean).powi(2))
      .sum::<f64>()
      / 20_000.0;
    assert!(mean.abs() < 0.1);
    assert!((var - 1.0).abs() < 0.15);
    assert!(res.acceptance_rate > 0.2 && res.acceptance_rate < 0.8);
  }

  #[test]
  fn mh_accepts_only_finite_targets() {
    let init = Array1::from(vec![0.5_f64]);
    let log_target = |x: ArrayView1<f64>| {
      if x[0] >= 0.0 {
        -x[0]
      } else {
        f64::NEG_INFINITY
      }
    };
    let scale = Array1::from(vec![0.3_f64]);
    let res = random_walk_metropolis(
      init.view(),
      log_target,
      scale.view(),
      5_000,
      500,
      &Deterministic::new(31),
    )
    .unwrap();
    assert!(res.samples.column(0).iter().all(|&v| v >= 0.0));
  }

  #[test]
  fn a_non_finite_initial_log_target_is_degenerate_data() {
    let init = Array1::from(vec![-1.0_f64]);
    let log_target = |x: ArrayView1<f64>| {
      if x[0] >= 0.0 {
        -x[0]
      } else {
        f64::NEG_INFINITY
      }
    };
    let scale = Array1::from(vec![0.3_f64]);
    assert_eq!(
      random_walk_metropolis(
        init.view(),
        log_target,
        scale.view(),
        100,
        10,
        &Deterministic::new(31)
      )
      .unwrap_err(),
      StatsError::DegenerateData("log target is not finite at the initial point")
    );
  }

  #[test]
  #[should_panic(
    expected = "proposal_scale must satisfy `proposal_scale.len() == initial.len()`, got proposal_scale.len() = 2, initial.len() = 1"
  )]
  fn a_proposal_scale_of_another_length_panics() {
    let init = Array1::from(vec![0.0_f64]);
    let scale = Array1::from(vec![1.0_f64, 1.0]);
    let _ = random_walk_metropolis(
      init.view(),
      |x| -x[0] * x[0],
      scale.view(),
      10,
      0,
      &Deterministic::new(1),
    );
  }
}
