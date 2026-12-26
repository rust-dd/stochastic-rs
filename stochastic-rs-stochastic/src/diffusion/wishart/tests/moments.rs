//! Closed-form checks at the moment boundary and under large negative loadings.

use ndarray::Array2;
use ndarray::array;

use super::Deterministic;
use super::Wishart;
use super::central_isotropic;
use super::isotropic;

#[test]
fn laplace_detects_a_rotated_pole_without_rejecting_nearby_moments() {
  let process = central_isotropic(2);
  // This rank-one query has eigenvalues 2s and 0, so its moment is 1 / (1 − 4s).
  let moment = |s| process.laplace_transform(&Array2::from_elem((2, 2), s), 1.0);
  assert_eq!(moment(0.25), f64::INFINITY);
  assert_eq!(moment(0.25_f64.next_up()), f64::INFINITY);
  for s in [0.25 - 2.0_f64.powi(-30), 0.25_f64.next_down()] {
    assert!((moment(s) * (1.0 - 4.0 * s) - 1.0).abs() < 1e-6);
  }
}

#[test]
fn laplace_keeps_a_large_negative_loading_with_singular_covariance() {
  let process = isotropic(array![[1.0, 0.0], [0.0, 0.0]]);
  let v = -2.0_f64.powi(55);
  // Only the first coordinate contributes to uᵀqu, while both contribute to uᵀx₀u.
  for b in [0.0, 2.0] {
    let query = array![[v, b * v], [b * v, b * b * v]];
    let got = process.laplace_transform(&query, 1.0);
    let expected = ((1.0 + b * b) * v / (1.0 - 2.0 * v)).exp() / (1.0 - 2.0 * v);
    assert!((got / expected - 1.0).abs() < 1e-13, "{got} vs {expected}");
  }
}

#[test]
fn laplace_preserves_the_null_direction_of_a_large_rank_one_query() {
  let process = isotropic(Array2::eye(2));
  let v = -2.0_f64.powi(55);
  for (a, b) in [(1.0, 1.0), (3.0, -2.0), (0.25, 1.0)] {
    let query = array![[a * a, a * b], [a * b, b * b]] * v;
    let got = process.laplace_transform(&query, 1.0);
    let eigenvalue = (a * a + b * b) * v;
    let det = 1.0 - 2.0 * eigenvalue;
    let expected = (eigenvalue / det).exp() / det;
    assert!((got / expected - 1.0).abs() < 1e-13, "{got} vs {expected}");
  }
}

#[test]
fn laplace_preserves_scale_when_the_covariance_factor_is_inexact() {
  let process = isotropic(array![[1.1, 0.2], [0.0, 1.0]]);
  let v = -2.0_f64.powi(55);
  let det = 1.0 - 2.0 * (1.1_f64 * 1.1) * v;
  let got = process.laplace_transform(&array![[v, 0.0], [0.0, 0.0]], 1.0);
  let expected = (v / det).exp() / det;
  assert!((got / expected - 1.0).abs() < 1e-13, "{got} vs {expected}");
}

#[test]
fn laplace_keeps_a_finite_scalar_moment_one_step_below_the_pole() {
  let process = central_isotropic(1);
  let v = 0.25_f64.next_down();
  let got = process.laplace_transform(&array![[v]], 2.0);
  assert!((got * (1.0 - 4.0 * v) - 1.0).abs() < 1e-13, "{got}");
}

#[test]
fn laplace_keeps_both_directions_of_a_correlated_covariance() {
  let process = isotropic(array![[1.0, 0.6], [0.0, 0.8]]);
  let v = -2.0_f64.powi(55);
  // q has eigenvalues 1.6 and 0.4. The all-ones query loads only the first.
  let moment = |s: f64, q: f64| (s / (1.0 - 2.0 * q * s)).exp() / (1.0 - 2.0 * q * s);
  let got = process.laplace_transform(&Array2::from_elem((2, 2), v), 1.0);
  assert!((got / moment(2.0 * v, 1.6) - 1.0).abs() < 1e-13, "{got}");
  let got = process.laplace_transform(&(Array2::eye(2) * v), 1.0);
  let expected = moment(v, 1.6) * moment(v, 0.4);
  assert!((got / expected - 1.0).abs() < 1e-13, "{got} vs {expected}");
}

#[test]
fn laplace_checks_a_rank_one_query_against_the_original_covariance() {
  let process = |a| {
    Wishart::new(
      2.0_f64,
      Array2::zeros((2, 2)),
      a,
      Array2::zeros((2, 2)),
      2,
      None,
      Deterministic::new(1),
    )
  };
  let coupled = process(array![[1.0, 1.0], [1.0, 0.0]]);
  let v = array![[0.0, 0.0], [0.0, 0.5]];
  assert_eq!(coupled.laplace_transform(&v, 1.0), f64::INFINITY);
  let s = 0.25_f64.next_down();
  let got = coupled.laplace_transform(&array![[s, 0.0], [0.0, 0.0]], 1.0);
  assert!((got * (1.0 - 4.0 * s) - 1.0).abs() < 1e-13, "{got}");

  let coupled = process(array![[1.0, 1.0], [2.0, 0.0]]);
  let v = array![[1.0, -3.0], [-3.0, 9.0]] / 16.0;
  assert_eq!(coupled.laplace_transform(&v, 1.0), f64::INFINITY);
}

#[test]
fn laplace_checks_a_full_rank_pole_for_correlated_coordinates() {
  let process = Wishart::new(
    2.0_f64,
    Array2::zeros((2, 2)),
    array![[1.0, 1.0], [1.0, 0.0]],
    Array2::zeros((2, 2)),
    2,
    None,
    Deterministic::new(1),
  );
  // The determinant of I − 2qv is −3 − 6s.
  let moment = |s| process.laplace_transform(&array![[-1.0, 1.0], [1.0, s]], 1.0);
  assert_eq!(moment(-0.5), f64::INFINITY);
  assert_eq!(moment((-0.5_f64).next_up()), f64::INFINITY);
  let s = (-0.5_f64).next_down();
  assert!((moment(s) * (-6.0 * (s + 0.5)) - 1.0).abs() < 1e-13);
}

#[test]
fn laplace_checks_a_zero_pivot_after_division_by_five() {
  let process = Wishart::new(
    2.0_f64,
    Array2::zeros((2, 2)),
    array![[1.0, 1.0], [2.0, 0.0]],
    Array2::zeros((2, 2)),
    2,
    None,
    Deterministic::new(1),
  );
  let v = array![[-0.875, 0.875], [0.875, -0.375]];
  assert_eq!(process.laplace_transform(&v, 1.0), f64::INFINITY);
}
