use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::special::gamma;
use stochastic_rs_distributions::special::norm_cdf;

use super::RlHeston;
use crate::euler::EulerSystem;
use crate::euler::families;
use crate::noise::cgns::Cgns;
use crate::traits::ProcessExt;

fn check_moment(samples: impl ExactSizeIterator<Item = f64> + Clone, expected: f64) {
  let n = samples.len() as f64;
  let mean = samples.clone().sum::<f64>() / n;
  let square = samples.map(|x| (x - mean).powi(2)).sum::<f64>();
  let se = (square / (n * (n - 1.0))).sqrt();
  assert!(
    (mean - expected).abs() < 5.0 * se,
    "moment {mean} ± {se}, expected {expected}"
  );
}

#[test]
fn first_cell_preserves_both_means_variances_and_spot_covariance() {
  let (h, dt, theta) = (0.1_f64, 0.5_f64, 0.04_f64);
  // At κ = 0 the Itô isometry gives Var(V₁) exactly. The last case takes the exponential QE branch.
  for (rho, nu) in [(-1.0, 0.02), (0.3, 0.15), (1.0, 0.3)] {
    let sd = nu * theta.sqrt() * dt.powf(h) / ((2.0 * h).sqrt() * gamma(h + 0.5));
    let p = RlHeston::new(
      h,
      1.0,
      theta,
      0.0,
      theta,
      nu,
      rho,
      0.0,
      2,
      Some(dt),
      None,
      Deterministic::new(73),
    );
    let samples = p.sample_map(32768, |[s, v]| {
      let x = (s[1] - 1.0) / (theta * dt).sqrt();
      let y = (v[1] - theta) / sd;
      [x, y, x * x, y * y, x * y]
    });
    let correlation = rho * (2.0 * h).sqrt() / (h + 0.5);
    for (j, want) in [0.0, 0.0, 1.0, 1.0, correlation].into_iter().enumerate() {
      check_moment(samples.iter().map(|row| row[j]), want);
    }
  }
}

// Var(∫V) = θν²∫G² with G(t) = t^α E_{α,α+1}(−κt^α). Integrate the squared series termwise.
fn integrated_variance_sd(nu: f64) -> f64 {
  let coefficients = Array1::from_shape_fn(32, |j| {
    (-1.0_f64).powi(j as i32) / gamma(0.6 * (j + 1) as f64 + 1.0)
  });
  let mut integral = 0.0;
  for (j, a) in coefficients.iter().enumerate() {
    for (k, b) in coefficients.iter().enumerate() {
      let power = 0.6 * (j + k + 2) as f64 + 1.0;
      integral += a * b * 0.5_f64.powf(power) / power;
    }
  }
  nu * (0.04 * integral).sqrt()
}

#[test]
fn integrated_variance_dispersion_matches_the_resolvent() {
  for (n, nu) in [(257, 0.05), (257, 0.15), (1025, 0.05), (1025, 0.15)] {
    let want = integrated_variance_sd(nu);
    let p = RlHeston::new(
      0.1_f64,
      1.0,
      0.04,
      1.0,
      0.04,
      nu,
      -0.7,
      0.0,
      n,
      Some(0.5),
      None,
      Deterministic::new(20_261_123),
    );
    let samples = p.sample_map(16384, |[s, v]| {
      let integral = (v.sum() - 0.5 * (v[0] + v[n - 1])) * 0.5 / (n - 1) as f64;
      (s[n - 1], (integral - 0.02) / want)
    });
    check_moment(samples.iter().map(|(s, _)| *s), 1.0);
    check_moment(samples.iter().map(|(_, x)| *x), 0.0);
    check_moment(samples.iter().map(|(_, x)| x * x), 1.0);
  }
}

#[test]
fn history_follows_the_cell_integrals_on_short_and_long_grids() {
  for (h, steps, t, degree) in [
    (0.1_f64, 3, 1.0, Some(1)),
    (0.1, 3, 0.25, Some(2)),
    (0.5_f64.next_down(), 3, 0.25, Some(2)),
    (0.5_f64.next_down(), 1024, 0.25, None),
    (0.01, 1024, 0.025, None),
    (0.3, 256, 5.0, None),
  ] {
    let lift = super::HybridLift::new(h, steps + 1, Some(t), degree);
    let dt = t / steps as f64;
    let alpha = h + 0.5;
    let mut state = lift.state();
    for lag in 1..steps {
      let got = lift.history(state.as_slice_mut().unwrap(), f64::from(lag == 1));
      let want = dt.powf(alpha - 1.0) * (((lag + 1) as f64).powf(alpha) - (lag as f64).powf(alpha))
        / gamma(alpha + 1.0);
      // The 1024-step grid measures under 5.5e−5 relative error at every lag.
      assert!(
        (got / want - 1.0).abs() < 1.1e-4,
        "{h} {lag}: {got} vs {want}"
      );
    }
  }
}

#[test]
fn zero_vol_of_vol_keeps_the_gaussian_spot_stream_across_chunks() {
  let gaussian = Cgns::new(-0.7_f64, 16, Some(0.5), Deterministic::new(11));
  let expected = gaussian.sample_map(129, |[ds, _]| ds.iter().fold(1.0, |s, x| s + s * 0.2 * x));
  for nu in [0.0, 1e-12] {
    let p = RlHeston::new(
      0.1_f64,
      1.0,
      0.04,
      1.0,
      0.04,
      nu,
      -0.7,
      0.0,
      17,
      Some(0.5),
      None,
      Deterministic::new(11),
    );
    let spot = p.sample_map(129, |[s, _]| s[16]);
    for (s, reference) in spot.iter().zip(&expected) {
      assert!((s - reference).abs() <= 20.0 * nu, "{s} vs {reference}");
    }
  }
}

#[test]
fn grid_changes_use_the_same_lift_as_a_fresh_process() {
  let build = |h, n, t, degree| {
    RlHeston::new(
      h,
      1.0_f64,
      0.04,
      1.0,
      0.04,
      0.15,
      0.3,
      0.0,
      n,
      t,
      degree,
      Deterministic::new(27),
    )
  };
  let changed = build(0.1, 25, None, None)
    .with_hurst(0.3)
    .with_points(129)
    .with_horizon(Some(0.5))
    .with_degree(Some(22));
  let fresh = build(0.3, 129, Some(0.5), Some(22));
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn the_device_lift_tracks_stochastic_variance_after_a_grid_change() {
  let process = RlHeston::new(
    0.1_f32,
    1.0,
    0.04,
    1.0,
    0.08,
    0.15,
    -1.0,
    0.0,
    257,
    None,
    None,
    Deterministic::new(19),
  );
  assert!(process.device_ready());
  assert_eq!(
    process.lift_spec().unwrap().weight.len(),
    process.hybrid.weight.len()
  );
  let process = process.with_hurst(0.2).with_degree(Some(9));
  assert!(process.device_ready());
  assert_eq!(process.lift_spec().unwrap().weight.len(), 9);
}

#[test]
fn the_generated_device_step_matches_the_joint_update_on_coupled_draws() {
  for nu in [0.0, 1e-12, 0.05, 0.45] {
    let p = RlHeston::new(
      0.1_f64,
      1.0,
      0.04,
      1.0,
      0.04,
      nu,
      -0.7,
      0.01,
      17,
      Some(0.5),
      None,
      Deterministic::new(1),
    );
    let (code, params) = p.euler_spec().encode();
    let family = families::Family::from_code(code).unwrap();
    assert_eq!((family.noises(), family.components()), (3, 2));
    let lift = p.lift_spec().unwrap();
    let mut device_history = vec![0.0; lift.weight.len()];
    let mut host_history = p.hybrid.state();
    let mut state = p.initial_state();
    let (mut spot, mut variance, mut prior) = (p.s0, p.v0, 0.0);
    let h = &p.hybrid;
    let dt = h.dt;
    for i in 1..p.n {
      let x = i as f64;
      let noise = [x.sin(), x.cos(), (x * 3.0).sin(), 0.0].map(|z| z * dt.sqrt());
      let [ds, dq, db, _] = noise;
      let dv = p.rho * ds + (1.0 - p.rho.powi(2)).sqrt() * dq;
      let z = (h.correlation * dv + h.bridge * db) / dt.sqrt();
      let drift = p.kappa * (p.theta - variance) * dt;
      let old = h.history(host_history.as_slice_mut().unwrap(), prior);
      let mean = p.v0 + old + h.mean * drift;
      let root = variance.sqrt();
      let sd = nu * h.mean * dt.sqrt() / h.correlation * root;
      let (next, change) = super::hybrid::qe(mean, sd, z);
      let adjustment = dt.sqrt() * h.correlation * change;
      prior = drift + nu * root * (dv + adjustment);
      spot += p.mu * spot * dt + spot * root * (ds + p.rho * adjustment);
      variance = next;

      let [push, _, _] = families::host_lift(family, &state, &params, dt, 0.0, 0.0, &noise);
      let mut lv = lift.x0 + lift.drift_boundary * push;
      for (j, value) in device_history.iter_mut().enumerate() {
        lv += lift.weight[j] * *value;
        *value = lift.decay[j] * *value + lift.drift_scale[j] * push;
      }
      // Couple the two exponential draws. On the device its uniform is an independent Philox site.
      let mut out = [0.0; 4];
      families::host_step(
        family,
        &state,
        &params,
        dt,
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
        norm_cdf(-z),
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
        &mut out,
      );
      for (got, want) in out.iter().zip([spot, variance, prior]) {
        assert!((got - want).abs() < 2e-13, "ν={nu}, i={i}, {got} vs {want}");
      }
      state = out;
    }
  }
}

#[test]
fn qe_exponential_tail_stays_finite_past_the_normal_cdf_range() {
  for z in [12.0, 20.0, 40.0] {
    let (value, delta) = super::hybrid::qe(0.04_f32, 0.08, z);
    assert!(
      value > 0.0 && value.is_finite() && delta.is_finite(),
      "z = {z}"
    );
  }
}

#[test]
fn nearly_flat_kernel_is_finite_at_both_precision_and_degree_limits() {
  for degree in [1, 2, 175] {
    let p = RlHeston::new(
      0.5_f32.next_down(),
      1.0,
      0.04,
      1.0,
      0.04,
      0.15,
      -1.0,
      0.0,
      257,
      None,
      Some(degree),
      Deterministic::new(19),
    );
    let [s, v] = p.sample();
    assert!(s.iter().all(|x| x.is_finite()));
    assert!(v.iter().all(|x| x.is_finite() && *x >= 0.0));
  }
}
