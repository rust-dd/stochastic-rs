use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;

use super::RlHeston;
use crate::traits::ProcessExt;

#[test]
#[should_panic(expected = "n must satisfy `n >= 2`, got n = 1")]
fn rejects_too_short_grid() {
  let _ = RlHeston::<f64>::new(
    0.3,
    100.0,
    0.04,
    1.0,
    0.04,
    0.5,
    -0.5,
    0.0,
    1,
    Some(1.0),
    None,
    Unseeded,
  );
}

#[test]
fn variance_stays_non_negative() {
  let p = RlHeston::new(
    0.12_f64,
    100.0,
    0.04,
    0.1,
    0.3156,
    0.0331,
    -0.681,
    0.0,
    256,
    Some(1.0),
    None,
    Deterministic::new(11),
  );
  let [s, v] = p.sample();
  assert!(v.iter().all(|x| *x >= 0.0));
  assert!(s.iter().all(|x| x.is_finite()));
}

#[test]
fn paths_have_the_grid_length_and_a_non_negative_variance() {
  let p = RlHeston::new(
    0.12_f64,
    100.0,
    0.04,
    0.1,
    0.3156,
    0.0331,
    -0.681,
    0.0,
    64,
    Some(1.0),
    Some(25),
    Deterministic::new(17),
  );
  let paths = p.sample_par(13);
  assert_eq!(paths.len(), 13);
  for [spot, variance] in &paths {
    assert_eq!((spot.len(), variance.len()), (64, 64));
    assert!(variance.iter().all(|x| *x >= 0.0));
    assert!(spot.iter().all(|x| x.is_finite()));
  }
}

#[test]
fn heston_limit_h_half_asymptotic_variance_is_finite() {
  let p = RlHeston::new(
    0.49_f64,
    100.0,
    0.04,
    1.0,
    0.04,
    0.3,
    -0.5,
    0.0,
    512,
    Some(1.0),
    None,
    Deterministic::new(3),
  );
  let [_s, v] = p.sample();
  let mean: f64 = v.iter().sum::<f64>() / v.len() as f64;
  assert!(
    mean > 0.0 && mean < 1.0,
    "mean variance out of sanity range: {mean}"
  );
}

/// The module doc calls this quantity ν, so the field is `nu`; a larger ν must widen the
/// simulated variance dispersion.
#[test]
fn rl_heston_nu_drives_variance_dispersion() {
  let small = RlHeston::new(
    0.12_f64,
    100.0,
    0.04,
    0.5,
    0.04,
    0.05,
    -0.3,
    0.0,
    256,
    Some(1.0),
    None,
    Deterministic::new(11),
  );
  let large = RlHeston::new(
    0.12_f64,
    100.0,
    0.04,
    0.5,
    0.04,
    0.5,
    -0.3,
    0.0,
    256,
    Some(1.0),
    None,
    Deterministic::new(11),
  );
  assert_eq!(small.nu, 0.05);
  assert_eq!(large.nu, 0.5);

  let variance = |x: &Array1<f64>| {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64
  };

  let [_s_small, v_small] = small.sample();
  let [_s_large, v_large] = large.sample();
  assert!(
    variance(&v_large) > variance(&v_small),
    "larger nu must widen variance dispersion"
  );
}
