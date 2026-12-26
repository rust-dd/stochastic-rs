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

#[test]
#[should_panic(expected = "r must satisfy")]
fn a_high_hurst_exponent_refuses_the_singular_cutoff() {
  let _ = Fbs::new(0.9, 8, 8, 1.0, Deterministic::new(42));
}

#[test]
#[should_panic(expected = "r must satisfy")]
fn raising_hurst_checks_the_current_cutoff() {
  let _ = Fbs::new(0.75, 8, 8, 1.0, Deterministic::new(42)).with_hurst(0.75_f64.next_up());
}

#[test]
#[should_panic(expected = "r must satisfy")]
fn reducing_the_cutoff_checks_the_current_hurst() {
  let _ = Fbs::new(0.9_f32, 8, 8, 2.0, Deterministic::new(42)).with_r(1.0);
}

#[test]
fn the_two_embedding_regimes_can_be_crossed_in_both_directions() {
  let field = |h, r| Fbs::<f64, _>::new(h, 8, 8, r, Deterministic::new(42));
  let boundary = field(0.75, 1.0);
  let high = boundary.clone().with_r(2.0).with_hurst(0.9);
  let low = high.clone().with_hurst(0.7).with_r(0.5);
  for (changed, fresh) in [
    (boundary, field(0.7, 0.5).with_r(1.0).with_hurst(0.75)),
    (high, field(0.9, 2.0)),
    (low, field(0.7, 0.5)),
  ] {
    let sample = changed.sample();
    assert!(sample.iter().all(|x| x.is_finite()));
    assert_eq!(sample, fresh.sample());
  }
}
