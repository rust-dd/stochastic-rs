use std::f64::consts::PI;
use std::f64::consts::SQRT_2;

use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::euler::EulerSystem;

fn process() -> LiftedHeston<f64, Deterministic> {
  LiftedHeston::new(
    0.25,
    1.0,
    0.04,
    1.5,
    0.09,
    1.0,
    -0.5,
    0.0,
    4,
    Some(0.75),
    2,
    16.0,
    Deterministic::new(17),
  )
}

/// At H = 1/4 the two cells are [1/16, 1] and [1, 16]. The reflection formula removes Γ.
#[test]
fn the_geometric_cells_have_their_mass_and_barycentre() {
  let (weights, rates) = geometric_factors(0.25, 2, 16.0);
  for (i, (weight, rate)) in [(SQRT_2 / PI, 31.0 / 80.0), (2.0 * SQRT_2 / PI, 31.0 / 5.0)]
    .into_iter()
    .enumerate()
  {
    assert!((weights[i] - weight).abs() < 2e-14);
    assert!((rates[i] - rate).abs() < 2e-14);
  }
}

/// Direct sums of the past shocks in (C.4). The first step crosses zero and the drift restores it.
#[test]
fn the_drift_reads_the_signed_variance_and_the_noise_reads_its_positive_part() {
  let model = process();
  let mut sampler = model.sampler();
  let mut s = [0.0, -1.0, 0.5, -0.25];
  let mut v = [0.0, 0.0, 1.5, 0.25];
  sampler.evolve(&mut s, &mut v);
  let spot = [
    1.0,
    1.0996588551261028,
    1.0996588551261028,
    1.120360867269992,
  ];
  let variance = [
    0.04,
    -0.09422219374360251,
    0.003108186768792265,
    0.020538212137165043,
  ];
  for i in 0..4 {
    assert!((s[i] - spot[i]).abs() < 1e-13, "s[{i}] = {}", s[i]);
    assert!((v[i] - variance[i]).abs() < 1e-13, "v[{i}] = {}", v[i]);
  }
}

/// Replay the signed-variance example through the step and lift shared by both GPU kernels.
#[test]
fn the_generated_step_matches_the_signed_path_in_single_precision() {
  use crate::euler::families::{Family, host_lift, host_step};

  let model = LiftedHeston::new(
    0.25_f32,
    1.0,
    0.04,
    1.5,
    0.09,
    1.0,
    -0.5,
    0.0,
    4,
    Some(0.75),
    2,
    16.0,
    Deterministic::new(17),
  );
  let (code, params) = model.euler_spec().encode();
  let family = Family::from_code(code).unwrap();
  let mut state = model.initial_state();
  let dt = model.time_step();
  let curve = model.curve().unwrap();
  let lift = model.lift_spec().unwrap();
  let mut factors = [0.0_f32; 2];
  let increments = [(-1.0, 0.0), (0.5, 1.5), (-0.25, 0.25)];
  let mut spot = [0.0, -1.0, 0.5, -0.25];
  let mut variance = [0.0, 0.0, 1.5, 0.25];
  model.sampler().evolve(&mut spot, &mut variance);
  for (i, (dw, dq)) in increments.into_iter().enumerate() {
    let noise = [dw, dq, 0.0, 0.0];
    let [drift, diffusion, shock] = host_lift(family, &state, &params, dt, 0.0, 0.0, &noise);
    let mut lv =
      lift.x0 + lift.drift_boundary * drift + lift.diffusion_boundary * diffusion * shock;
    for (j, factor) in factors.iter_mut().enumerate() {
      lv += lift.weight[j] * *factor;
      *factor = lift.decay[j] * (*factor + diffusion * shock) + lift.drift_scale[j] * drift;
    }
    let mut next = [0.0; 4];
    host_step(
      family,
      &state,
      &params,
      dt,
      curve[i + 1],
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      lv,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      &noise,
      &mut next,
    );
    state = next;
    assert!((state[0] - spot[i + 1]).abs() < 4.0 * f32::EPSILON);
    assert!((state[1] - variance[i + 1]).abs() < 4.0 * f32::EPSILON);
  }
  assert!(variance[1] < 0.0 && variance[2] > 0.0);
}

#[test]
fn the_classical_kernel_is_a_single_non_decaying_factor() {
  let model = process().with_hurst(0.5).with_nu(0.0);
  let [_, v] = model.sample();
  let mut want = 0.04;
  for actual in v {
    assert!((actual - want).abs() < 1e-14);
    want += 1.5 * (0.09 - want) * 0.25;
  }
  assert_eq!(model.lift_spec().unwrap().decay, &[1.0]);
}

#[test]
fn grid_changes_and_reused_buffers_match_a_fresh_sampler() {
  let changed = process()
    .with_points(17)
    .with_ratio(1.8)
    .with_factors(4)
    .with_horizon(None);
  let fresh = LiftedHeston::new(
    0.25,
    1.0,
    0.04,
    1.5,
    0.09,
    1.0,
    -0.5,
    0.0,
    17,
    None,
    4,
    1.8,
    Deterministic::new(17),
  );
  let mut a = changed.sampler();
  let mut b = fresh.sampler();
  let mut out = [Array1::zeros(17), Array1::zeros(17)];
  for _ in 0..3 {
    a.sample_into(&mut out);
    assert_eq!(out, b.sample());
  }
  assert!(changed.device_fallback().is_none());
  assert!(fresh.device_fallback().is_none());
}

#[test]
fn a_kernel_beyond_the_device_table_still_samples_on_the_host() {
  let build = || {
    process()
      .with_ratio(1.01)
      .with_factors(crate::euler::LIFT_SLOTS + 1)
  };
  let model = build();
  assert!(model.device_fallback().is_some());
  let sample = model.sample();
  assert!(sample.iter().flatten().all(|v| v.is_finite()));
  assert_eq!(sample, build().sampler().sample());
}

#[test]
fn the_last_few_hurst_values_retain_their_mass() {
  let h = 0.5_f64 - 3.0 * 2.0_f64.powi(-54);
  let (weights, _) = geometric_factors(h, 2, 2.0);
  let leading = (0.5 - h) * 2.0_f64.ln();
  assert!((weights[0] / leading - 1.0).abs() < 2e-14);
}

#[test]
fn a_wide_cell_can_have_a_finite_barycentre_despite_a_power_overflow() {
  let (weights, rates) = geometric_factors(0.25, 2, 1e300_f64);
  assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));
  assert!((rates[0] - 0.2_f64).abs() < 2e-14);
  assert!((rates[1] / 1e300_f64 - 0.2).abs() < 2e-14);
}

#[test]
fn a_thin_cell_near_half_has_finite_positive_mass() {
  for (h, ratio) in [(0.5_f64.next_down(), 2.5), (0.1, 1.0_f64.next_up())] {
    let (weights, rates) = geometric_factors(h, 20, ratio);
    assert!(
      weights
        .iter()
        .chain(&rates)
        .all(|x| x.is_finite() && *x > 0.0)
    );
  }
}

#[test]
#[should_panic(expected = "ratio must satisfy")]
fn rejects_a_unit_ratio() {
  let _ = process().with_ratio(1.0);
}

#[test]
#[should_panic(expected = "factors must satisfy")]
fn rejects_an_empty_lift() {
  let _ = process().with_factors(0);
}
