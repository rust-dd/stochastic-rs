//! `with_*` setters on `BlackKarasinski`, which caches nothing. `theta: Fn1D<T>` has no
//! `PartialEq`, so it is left out of the field snapshot and checked by calling it.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::interest::black_karasinski::BlackKarasinski;
use stochastic_rs_stochastic::traits::ProcessExt;

fn theta0(_t: f64) -> f64 {
  0.05
}

fn theta1(_t: f64) -> f64 {
  0.08
}

#[derive(Debug, PartialEq)]
struct BkFields {
  a: f64,
  sigma: f64,
  n: usize,
  r0: Option<f64>,
  t: Option<f64>,
}

fn fields(x: &BlackKarasinski<f64>) -> BkFields {
  BkFields {
    a: x.a,
    sigma: x.sigma,
    n: x.n,
    r0: x.r0,
    t: x.t,
  }
}

fn finite(out: &Array1<f64>) -> bool {
  out.iter().all(|v| v.is_finite())
}

macro_rules! plain_test {
  ($name:ident, $setter:ident, $field:ident, $val:expr) => {
    #[test]
    fn $name() {
      let mut expected = fields(&BlackKarasinski::<f64>::default());
      expected.$field = $val;
      let got = BlackKarasinski::<f64>::default().$setter($val);
      assert_eq!(got.$field, $val);
      assert_eq!(fields(&got), expected);
      assert!(finite(&got.sample()));
    }
  };
}

plain_test!(bk_with_a_round_trip, with_a, a, 0.6);
plain_test!(bk_with_sigma_round_trip, with_sigma, sigma, 0.15);
plain_test!(bk_with_r0_round_trip, with_r0, r0, Some(0.04));
plain_test!(bk_with_points_round_trip, with_points, n, 64usize);
plain_test!(bk_with_horizon_round_trip, with_horizon, t, Some(2.0));

#[test]
fn bk_with_theta_round_trip() {
  let got = BlackKarasinski::<f64>::default().with_theta(theta1 as fn(f64) -> f64);
  assert_eq!(got.theta.call(0.0), 0.08);
  assert_eq!(got.a, BlackKarasinski::<f64>::default().a);
  assert_eq!(got.sigma, BlackKarasinski::<f64>::default().sigma);
  assert!(finite(&got.sample()));
}

#[test]
fn bk_with_seed_matches_fresh_construction() {
  let want = BlackKarasinski::new(
    theta0 as fn(f64) -> f64,
    0.8,
    0.1,
    64,
    Some(0.03),
    Some(1.0),
    Deterministic::new(13),
  )
  .sample();
  let got = BlackKarasinski::new(
    theta0 as fn(f64) -> f64,
    0.8,
    0.1,
    64,
    Some(0.03),
    Some(1.0),
    Deterministic::new(1),
  )
  .with_seed(Deterministic::new(13))
  .sample();
  assert_eq!(want, got);
}

#[test]
fn explicit_unit_initial_rate_and_omission_follow_the_same_log_rate_path() {
  assert_eq!(BlackKarasinski::<f64>::default().r0, Some(0.03));
  let process = BlackKarasinski::new(
    theta0 as fn(f64) -> f64,
    0.8,
    0.1,
    32,
    None,
    Some(1.0),
    Deterministic::new(13),
  );
  let explicit = process.clone().with_r0(Some(1.0));
  let path = process.sample();
  assert_eq!(path[0], 1.0);
  assert_eq!(path, explicit.sample());
}
