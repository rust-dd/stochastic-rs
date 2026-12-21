use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::sheet::fbs::Fbs;
use stochastic_rs_stochastic::traits::ProcessExt;

#[test]
fn the_embedding_tracks_each_input_without_restarting_the_stream() {
  let base = Fbs::<f64, _>::new(0.35, 9, 5, 1.5, Deterministic::new(47));
  let _ = base.sample();
  let position = base.seed().current();
  assert_ne!(position, 47);
  for changed in [
    base.clone().with_hurst(0.9),
    base.clone().with_r(2.5),
    base.clone().with_rows(17),
    base.clone().with_cols(11),
  ] {
    let fresh = Fbs::new(
      changed.hurst(),
      changed.rows(),
      changed.cols(),
      changed.r(),
      Deterministic::new(position),
    );
    assert_eq!(changed.seed().current(), position);
    let sample = changed.sample();
    assert_eq!(sample, fresh.sample());
    assert_ne!(sample, base.clone().sample());
  }
  let reset = base.with_seed(Deterministic::new(19));
  let fresh = Fbs::new(0.35, 9, 5, 1.5, Deterministic::new(19));
  assert_eq!(reset.sample(), fresh.sample());
}

#[test]
#[should_panic(expected = "hurst must satisfy")]
fn a_nonfinite_hurst_exponent_is_rejected_before_embedding() {
  let _ = Fbs::new(0.35, 5, 5, 1.5, Deterministic::new(47)).with_hurst(f64::NAN);
}
