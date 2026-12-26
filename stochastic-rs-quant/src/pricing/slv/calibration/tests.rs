use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::traits::Grid2D;

use super::*;
use crate::pricing::heston::HestonParams;

fn params(eta: f64) -> HestonSlvParams {
  HestonSlvParams {
    heston: HestonParams {
      v0: 0.04,
      kappa: 2.0,
      theta: 0.04,
      sigma: 0.3,
      rho: -0.7,
    },
    eta,
  }
}

/// A smile that bends in strike and drifts in time, so a leverage that
/// merely copied a constant would be caught.
fn local_vol(t: f64, k: f64) -> f64 {
  0.15 + 0.1 * (k / 100.0 - 1.0).powi(2) + 0.05 * t
}

fn local_vol_grid() -> Grid2D<f64> {
  let ts = Array1::from_vec(vec![0.1, 0.5, 1.0]);
  let ks = Array1::linspace(60.0, 140.0, 17);
  let values = Array2::from_shape_fn((ts.len(), ks.len()), |(j, i)| local_vol(ts[j], ks[i]));
  Grid2D::new(ts, ks, values)
}

fn method(n: usize) -> ParticleMethod<Deterministic> {
  ParticleMethod::default()
    .with_particles(n)
    .with_steps_per_year(20)
    .with_seed(Deterministic::new(11))
}

/// At `eta = 0` from the long-run level `E[V | S] = v0`, so the whole estimator must return the
/// closed form `L = sigma_LV / sqrt(v0)` at every node and step.
#[test]
fn eta_zero_at_the_long_run_variance_gives_the_local_vol_over_sqrt_v0() {
  let grid = local_vol_grid();
  let run = calibrate_leverage(
    &params(0.0),
    100.0,
    0.02,
    0.0,
    &grid,
    &[0.25, 1.0],
    &method(2_000),
  )
  .unwrap();
  let lev = &run.leverage;
  assert_eq!(lev.times()[0], 0.0);
  assert_eq!(lev.horizon(), 1.0);
  for (j, &t) in lev.times().iter().enumerate() {
    for (i, &k) in lev.spots().iter().enumerate() {
      let expected = grid.eval(t, k) / 0.2;
      let got = lev.values()[[j, i]];
      assert!(
        (got - expected).abs() < 1e-9,
        "L({k}, {t}) = {got}, closed form {expected}"
      );
    }
  }
}

/// The `t = 0` row is the degenerate cloud's exact conditional expectation,
/// whatever the mixing.
#[test]
fn the_first_row_is_the_local_vol_over_sqrt_v0() {
  let grid = local_vol_grid();
  let run =
    calibrate_leverage(&params(1.0), 100.0, 0.02, 0.0, &grid, &[0.5], &method(500)).unwrap();
  for (i, &k) in run.leverage.spots().iter().enumerate() {
    assert_eq!(run.leverage.values()[[0, i]], grid.eval(0.0, k) / 0.2);
  }
}

/// Each step's log-spot increment has mean `−½L²V dt` and variance `L²V dt`, so every snapshot's
/// mean is the forward within its standard error, whatever the leverage.
#[test]
fn snapshots_land_on_the_maturities_and_average_to_the_forward() {
  let grid = local_vol_grid();
  let (s0, r, q) = (100.0, 0.03, 0.01);
  let maturities = [0.1, 0.35, 1.0];
  let run =
    calibrate_leverage(&params(1.0), s0, r, q, &grid, &maturities, &method(20_000)).unwrap();
  assert_eq!(run.snapshots.len(), maturities.len());
  for (cloud, &tau) in run.snapshots.iter().zip(maturities.iter()) {
    assert_eq!(cloud.len(), 20_000);
    assert!(cloud.iter().all(|s| s.is_finite() && *s > 0.0));
    let mean = cloud.mean().unwrap();
    let std_err = cloud.std(0.0) / (cloud.len() as f64).sqrt();
    let forward = s0 * ((r - q) * tau).exp();
    assert!(
      (mean - forward).abs() < 4.0 * std_err,
      "at tau = {tau}: cloud mean {mean}, forward {forward}, standard error {std_err}"
    );
  }
  assert!(
    run
      .leverage
      .values()
      .iter()
      .all(|l| l.is_finite() && *l > 0.0)
  );
}

#[test]
fn the_seed_pins_the_surface() {
  let grid = local_vol_grid();
  let run = |seed: u64| {
    calibrate_leverage(
      &params(1.0),
      100.0,
      0.02,
      0.0,
      &grid,
      &[0.5],
      &method(1_000).with_seed(Deterministic::new(seed)),
    )
    .unwrap()
    .leverage
  };
  assert_eq!(run(3), run(3));
  assert_ne!(run(3), run(4));
}

#[test]
fn every_maturity_is_a_grid_point_and_intervals_are_split_evenly() {
  let times = time_grid(&[0.1, 0.25], 20);
  assert_eq!(times[0], 0.0);
  assert!(times.contains(&0.1) && times.contains(&0.25));
  assert_eq!(times.len(), 1 + 2 + 3);
  assert!(times.windows(2).all(|w| w[1] > w[0]));
  assert_eq!(time_grid(&[2.0], 1).len(), 3);
}

#[test]
fn bad_inputs_are_errors_not_panics() {
  let grid = local_vol_grid();
  let ok = |p: &HestonSlvParams, s0: f64, mats: &[f64], m: &ParticleMethod<Deterministic>| {
    calibrate_leverage(p, s0, 0.02, 0.0, &grid, mats, m).map(|_| ())
  };
  assert!(ok(&params(1.0), 100.0, &[0.5], &method(2)).is_ok());
  assert!(ok(&params(1.0), 100.0, &[0.5], &method(1)).is_err());
  assert!(ok(&params(1.0), 100.0, &[], &method(2)).is_err());
  assert!(ok(&params(1.0), 100.0, &[0.5, 0.25], &method(2)).is_err());
  assert!(ok(&params(1.0), 100.0, &[0.0], &method(2)).is_err());
  assert!(ok(&params(1.0), -100.0, &[0.5], &method(2)).is_err());
  assert!(ok(&params(-0.5), 100.0, &[0.5], &method(2)).is_err());
  let mut nan = params(1.0);
  nan.heston.rho = 1.5;
  assert!(ok(&nan, 100.0, &[0.5], &method(2)).is_err());
  let holed = Grid2D::new(
    Array1::from_vec(vec![0.5]),
    Array1::from_vec(vec![90.0, 110.0]),
    Array2::from_shape_vec((1, 2), vec![0.2, f64::NAN]).unwrap(),
  );
  assert!(calibrate_leverage(&params(1.0), 100.0, 0.0, 0.0, &holed, &[0.5], &method(2)).is_err());
}

#[test]
fn the_last_step_checks_spots_variances_and_the_cloud_mean() {
  let grid = local_vol_grid();
  let run = |rate, kappa| {
    let mut p = params(1.0);
    p.heston = HestonParams::new(0.04, kappa, 2.0, 0.4, -0.6);
    calibrate_leverage(
      &p,
      100.0,
      rate,
      0.0,
      &grid,
      &[1.0],
      &method(64).with_steps_per_year(1),
    )
  };
  // Only exp(log spot), the variance drift, or the sum of finite variances overflows.
  for (rate, kappa) in [(1e3, 2.0), (0.0, 1e308), (0.0, 1e307)] {
    assert!(
      matches!(run(rate, kappa), Err(QuantError::Numerical { .. })),
      "rate = {rate}, kappa = {kappa}"
    );
  }
}

#[test]
fn the_window_holds_the_kernel_mass_above_epsilon() {
  let h = 1.5;
  let half = window_half_width(h);
  let scaled = WINDOW_MASS * (2.0 * std::f64::consts::PI).sqrt() * h;
  let at_edge = (-0.5 * (half / h).powi(2)).exp();
  assert!((at_edge - scaled).abs() < 1e-12);
  assert!(window_half_width(1e6).is_infinite());
}

#[test]
fn an_exact_match_retains_unit_weight_at_a_subnormal_bandwidth() {
  let cloud = [(1.0, 0.04), (1.0, 0.08), (1.5, 0.5)];
  for h in [1e-310, f64::from_bits(1)] {
    let half_width = window_half_width(h);
    assert!(half_width.is_finite() && half_width > 0.0);
    let estimate = conditional_variance(&cloud, 1.0, h, half_width).unwrap();
    assert_eq!(estimate, 0.06);
  }
}

#[test]
fn a_zero_bandwidth_uses_the_cloud_mean_and_an_infinite_bandwidth_fails() {
  let grid = Grid2D::new(
    Array1::from_vec(vec![1.0]),
    Array1::from_vec(vec![90.0, 100.0, 110.0]),
    Array2::from_shape_vec((1, 3), vec![0.2, 0.0, 0.3]).unwrap(),
  );
  let p = params(1.0);
  let method = method(16).with_steps_per_year(1);
  let run = calibrate_leverage(&p, 100.0, 0.0, 0.0, &grid, &[1.0], &method).unwrap();
  // One year from the long-run variance gives V = 0.04 + 0.06 Z before truncation.
  let mut shocks = [0.0; 16];
  SimdNormal::<f64>::new(0.0, 1.0)
    .seeded(&method.seed)
    .fill_slice(&mut shocks);
  let mean = shocks
    .iter()
    .map(|z| (0.04 + 0.06 * z).max(0.0))
    .sum::<f64>()
    / 16.0;
  let row = run.leverage.values().row(1);
  assert!((row[0] - 0.2 / mean.sqrt()).abs() < 1e-14);
  assert_eq!(row[1], LEVERAGE_BAND.0);
  assert!((row[2] - 0.3 / mean.sqrt()).abs() < 1e-14);
  let wide = method.with_bandwidth_factor(f64::MAX);
  assert!(matches!(
    calibrate_leverage(&p, 100.0, 0.0, 0.0, &local_vol_grid(), &[1.0], &wide),
    Err(QuantError::Numerical { .. })
  ));
}

#[test]
fn an_overflowing_weighted_sum_is_not_an_empty_window() {
  let cloud = [(100.0, f64::MAX), (100.0, f64::MAX)];
  assert!(matches!(
    conditional_variance(&cloud, 100.0, 1.0, 2.0),
    Err(QuantError::Numerical { .. })
  ));
  assert!(
    conditional_variance(&cloud, 110.0, 1.0, 2.0)
      .unwrap()
      .is_nan()
  );
}

#[test]
fn gaps_take_the_nearest_estimate_and_an_empty_row_the_fallback() {
  let mut row = vec![f64::NAN, 0.03, f64::NAN, f64::NAN, 0.05, f64::NAN];
  fill_gaps(&mut row, 0.1);
  assert_eq!(row, vec![0.03, 0.03, 0.03, 0.05, 0.05, 0.05]);
  let mut empty = vec![f64::NAN; 3];
  fill_gaps(&mut empty, 0.1);
  assert_eq!(empty, vec![0.1; 3]);
}
