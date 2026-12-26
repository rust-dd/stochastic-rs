// docs: tutorials/rough-heston
//! Simulate a spot path and its variance with the same innovations.

use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::rough::rl_heston::RlHeston;
use stochastic_rs::traits::ProcessExt;

#[test]
fn rough_heston_path() {
  let process = RlHeston::<f64, _>::new(
    0.1,
    100.0,
    0.04,
    1.0,
    0.04,
    0.3,
    -0.65,
    0.03 - 0.01,
    65,
    Some(1.0),
    None,
    Deterministic::new(42),
  );
  let [spot, variance] = process.sample();
  assert_eq!((spot.len(), variance.len()), (65, 65));
  assert_eq!((spot[0], variance[0]), (100.0, 0.04));
  assert!(variance.iter().all(|&v| v >= 0.0 && v.is_finite()));
  println!("terminal spot = {:.4}", spot[64]);
}
