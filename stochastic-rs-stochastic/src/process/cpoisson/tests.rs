use rand::distr::Distribution;

use super::*;

#[derive(Clone, Copy)]
struct ConstJump<T: FloatExt>(T);

impl<T: FloatExt> Distribution<T> for ConstJump<T> {
  fn sample<R: rand::Rng + ?Sized>(&self, _rng: &mut R) -> T {
    self.0
  }
}

#[test]
fn the_output_names_its_slots() {
  let CompoundPaths {
    arrivals,
    cumulative,
    jumps,
    ..
  } = CompoundPoisson::new(
    ConstJump(1.0f64),
    Poisson::new(2.0, Horizon::Events(16), Unseeded),
    Unseeded,
  )
  .sample();
  assert_eq!(
    (arrivals.len(), cumulative.len(), jumps.len()),
    (17, 17, 17)
  );
}

#[test]
fn grid_increments_zero_for_zero_intensity() {
  let cp = CompoundPoisson::new(
    ConstJump(1.0f64),
    Poisson::new(0.0, Horizon::Until(1.0), Unseeded),
    Unseeded,
  );
  let inc = cp.sample_grid_increments(16, 1.0 / 15.0);
  assert_eq!(inc.len(), 16);
  assert!(inc.iter().all(|&x| x == 0.0));
}

#[test]
fn a_zero_rate_compounds_nothing_before_its_horizon() {
  let cp = CompoundPoisson::new(
    ConstJump(1.0f64),
    Poisson::new(0.0, Horizon::Until(1.0), Unseeded),
    Unseeded,
  );
  let origin = Array1::from(vec![0.0]);
  assert_eq!(
    cp.sample(),
    CompoundPaths::from([origin.clone(), origin.clone(), origin])
  );
}

#[test]
fn grid_increments_start_at_zero() {
  let cp = CompoundPoisson::new(
    ConstJump(1.0f64),
    Poisson::new(2.0, Horizon::Events(16), Unseeded),
    Unseeded,
  );
  let inc = cp.sample_grid_increments(16, 1.0 / 15.0);
  assert_eq!(inc[0], 0.0);
}

#[test]
fn relative_increment_compounds_multiple_jumps() {
  let mut rng = stochastic_rs_core::simd_rng::rng();
  let rel = relative_jump_from_count(&ConstJump(0.1f64), 3, &mut rng);
  let expected = 1.1f64.powi(3) - 1.0;
  assert!((rel - expected).abs() < 1e-12);
}

#[test]
fn variable_paths_replace_stale_events_and_exclude_the_horizon() {
  use stochastic_rs_core::simd_rng::Deterministic;

  let make = |horizon| {
    CompoundPoisson::new(
      ConstJump(1.0_f64),
      Poisson::new(2.0, horizon, Unseeded),
      Deterministic::new(31),
    )
  };
  let first = make(Horizon::Until(10.0)).sample().arrivals[1];
  let mut out = make(Horizon::Events(20)).sample();
  for (horizon, count) in [
    (Horizon::Events(0), 0),
    (Horizon::Events(8), 8),
    (Horizon::Until(first), 0),
    (Horizon::Until(first.next_up()), 1),
  ] {
    make(horizon).sampler().sample_into(&mut out);
    assert_eq!(out.arrivals.len(), count + 1);
    assert_eq!(out.jumps.len(), count + 1);
    assert_eq!(out.cumulative.len(), count + 1);
    assert_eq!(out.cumulative[count], count as f64);
    assert_eq!(out.arrivals[0], 0.0);
    assert_eq!(out.jumps[0], 0.0);
  }
  assert_eq!(out.arrivals[1], first);

  let model = make(Horizon::Until(0.5));
  let other = model.clone();
  let mut sampler = model.sampler();
  let mut reference = other.sampler();
  for _ in 0..32 {
    sampler.sample_into(&mut out);
    assert_eq!(out, reference.sample());
  }
}

#[test]
fn merton_restarts_the_count_stream_including_empty_and_multiple_jump_steps() {
  use stochastic_rs_core::simd_rng::Deterministic;

  use crate::jump::merton::Merton;

  let seed = Deterministic::new(29);
  let jump_seed = seed.clone().derive().derive();
  let model = Merton::new(
    0.0,
    0.0,
    32.0,
    0.0,
    ConstJump(1.0_f64),
    17,
    None,
    None,
    seed,
  );
  let mut sampler = model.sampler();
  let mut out = Array1::zeros(17);
  let (mut empty, mut multiple) = (false, false);
  for _ in 0..8 {
    let mut counts = SimdPoisson::<u32>::new(2.0).seeded(&jump_seed);
    let _sizes = jump_seed.rng();
    sampler.sample_into(&mut out);
    for i in 1..out.len() {
      let count = counts.sample();
      assert_eq!(out[i] - out[i - 1], count as f64);
      empty |= count == 0;
      multiple |= count > 1;
    }
  }
  assert!(empty && multiple);
}

#[test]
#[should_panic(expected = "lambda_dt must satisfy `lambda_dt.is_finite()`, got lambda_dt = inf")]
fn rejects_an_overflowing_jump_intensity() {
  let seed = stochastic_rs_core::simd_rng::Deterministic::new(1);
  let _ = grid_increments(&ConstJump(1.0), f64::MAX, &seed, 2, 2.0);
}
