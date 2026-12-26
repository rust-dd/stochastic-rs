// docs: processes#lifted-heston
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stochastic::rough::LiftedHeston;
use stochastic_rs::traits::ProcessExt;

#[test]
fn lifted_heston_batch() {
  let model = LiftedHeston::<f64, _>::new(
    0.1,
    100.0,
    0.04,
    1.5,
    0.04,
    0.3,
    -0.7,
    0.02,
    253,
    Some(1.0),
    20,
    2.5,
    Deterministic::new(7),
  );
  let paths = model.sample_par(32);
  assert_eq!(paths.len(), 32);
  let [spot, variance] = &paths[0];
  assert_eq!((spot.len(), variance.len()), (253, 253));
}
