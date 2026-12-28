// docs: concepts/process-ext#choosing-a-method
//! Choose the amount of path data a payoff needs.

use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::diffusion::gbm::Gbm;
use stochastic_rs::traits::ProcessExt;

#[test]
fn sample_sample_map_and_sample_par() {
  let gbm = Gbm::new(0.05_f64, 0.2, 64, 1.0, Some(1.0), Deterministic::new(42));
  let m = 1_024;

  // Cloning a seeded Rust process snapshots the same stream for each comparison.
  let terminals = gbm.clone().sample_terminal(m);
  let paths = gbm.clone().sample_par(m);
  for (path, &last) in paths.iter().zip(&terminals) {
    assert_eq!(path[63], last);
  }

  let payoff = |s: f64| (s - 1.0).max(0.0);
  let estimate = gbm.clone().estimate_terminal(m, payoff);
  let mean_payoff = terminals.mapv(payoff).mean().unwrap();
  assert!((estimate.mean - mean_payoff).abs() < 1e-12);
  assert!(estimate.std_err > 0.0);

  let averages = gbm.sample_map(m, |path| path.mean().unwrap());
  assert_eq!(averages[0], paths[0].mean().unwrap());
}
