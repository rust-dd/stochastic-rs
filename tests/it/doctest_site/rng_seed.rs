// docs: concepts/seeding#seedext
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SeedExt;

#[test]
fn a_new_source_replays_the_same_stream_of_seeds() {
  let first = Deterministic::new(7);
  let replay = Deterministic::new(7);
  for _ in 0..10 {
    assert_eq!(first.next_seed(), replay.next_seed());
  }
}
