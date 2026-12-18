//! The exact Wishart sampler against the closed forms of Ahdida & Alfonsi (2013).
//!
//! The affine mean, the Laplace transform (10) and the characteristic function of their Table 1.

use ndarray::Array2;
use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

/// Symmetric with a non-negative spectrum, judged by the extended Cholesky's
/// own tolerance (it panics unless every Schur complement's diagonal is non-negative within it).
fn assert_in_the_cone(x: &Array2<f64>) {
  assert_symmetric(x, "path matrix");
  let _ = extended_cholesky(x);
}

fn terminal_matrices(process: &Wishart<f64, Deterministic>, paths: usize) -> Vec<Array2<f64>> {
  process
    .sample_par(paths)
    .into_iter()
    .map(|p| p.slice(s![p.dim().0 - 1, .., ..]).to_owned())
    .collect()
}

fn general_two_dimensional(seed: u64) -> Wishart<f64, Deterministic> {
  Wishart::new(
    2.5,
    array![[-0.5_f64, 0.1], [0.05, -0.3]],
    array![[0.3_f64, 0.1], [0.0, 0.2]],
    array![[1.0_f64, 0.2], [0.2, 0.5]],
    5,
    Some(1.0),
    Deterministic::new(seed),
  )
}

/// `E[X_T] = m_T x₀ m_Tᵀ + α q_T` for a full drift and a non-diagonal `a`,
/// over four exact steps; best of three seeds against a 3σ band.
#[test]
fn terminal_mean_matches_the_affine_moment_formula() {
  let best = [11_u64, 22, 33]
    .into_iter()
    .map(|seed| {
      let process = general_two_dimensional(seed);
      let want = process.mean(1.0);
      let terminal = terminal_matrices(&process, 20_000);
      let n = terminal.len() as f64;
      let mut worst = 0.0_f64;
      for i in 0..2 {
        for j in 0..2 {
          let got = terminal.iter().map(|x| x[(i, j)]).sum::<f64>() / n;
          worst = worst.max((got - want[(i, j)]).abs());
        }
      }
      worst
    })
    .fold(f64::INFINITY, f64::min);
  assert!(best < 0.02, "worst entry deviation {best}");
}

/// Monte Carlo `E[exp(Tr(v X_T))]` against eq. (10) for a negative definite
/// `v`, which pins the whole law of `X_T` rather than its first moment.
#[test]
fn laplace_transform_matches_the_monte_carlo_average() {
  let v = array![[-0.4_f64, -0.12], [-0.12, -0.4]];
  let best = [5_u64, 6, 7]
    .into_iter()
    .map(|seed| {
      let process = general_two_dimensional(seed);
      let want = process.laplace_transform(&v, 1.0);
      let terminal = terminal_matrices(&process, 20_000);
      let got = terminal
        .iter()
        .map(|x| {
          let vx = v.dot(x);
          (vx[(0, 0)] + vx[(1, 1)]).exp()
        })
        .sum::<f64>()
        / terminal.len() as f64;
      (got - want).abs()
    })
    .fold(f64::INFINITY, f64::min);
  assert!(best < 0.01, "Laplace transform deviation {best}");
}

/// Table 1 of Ahdida & Alfonsi (2013) at `a = I₃`, `b = 0`, `x₀ = 10 I₃`, `v = 0.09 I₃`, in one
/// exact step. By their eq. (11) the listed sign is that of `E[exp(+i Tr(v X_1))]`, formed below.
#[test]
fn characteristic_function_matches_ahdida_alfonsi_table_1() {
  for (alpha, want_re, want_im) in [
    (3.5_f64, -0.527090_f64, -0.228251_f64),
    (2.2, -0.591411, -0.036346),
  ] {
    let best = [1_u64, 2, 3]
      .into_iter()
      .map(|seed| {
        let process = Wishart::new(
          alpha,
          Array2::<f64>::zeros((3, 3)),
          Array2::<f64>::eye(3),
          Array2::<f64>::eye(3) * 10.0,
          2,
          Some(1.0),
          Deterministic::new(seed),
        );
        let terminal = terminal_matrices(&process, 40_000);
        let n = terminal.len() as f64;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for x in &terminal {
          let phase = 0.09 * (x[(0, 0)] + x[(1, 1)] + x[(2, 2)]);
          re += phase.cos();
          im += phase.sin();
        }
        (re / n - want_re).abs().max((im / n - want_im).abs())
      })
      .fold(f64::INFINITY, f64::min);
    assert!(best < 0.015, "alpha {alpha}: deviation {best}");
  }
}

/// With `a = diag(1, 0)` the noise acts on one coordinate, so the second row and column stay
/// exactly zero and the corner is a CIR with mean `α t`.
#[test]
fn rank_deficient_volatility_keeps_the_process_in_the_lower_rank_cone() {
  let process = Wishart::new(
    1.5,
    Array2::<f64>::zeros((2, 2)),
    array![[1.0_f64, 0.0], [0.0, 0.0]],
    Array2::<f64>::zeros((2, 2)),
    4,
    Some(1.0),
    Deterministic::new(4),
  );
  assert_eq!(process.noise_rank(), 1);
  let paths = process.sample_par(4_000);
  let mut corner = 0.0_f64;
  for p in &paths {
    for j in 0..4 {
      assert_eq!(p[(j, 1, 1)], 0.0);
      assert_eq!(p[(j, 0, 1)], 0.0);
      assert_eq!(p[(j, 1, 0)], 0.0);
      assert!(p[(j, 0, 0)] >= 0.0);
    }
    corner += p[(3, 0, 0)];
  }
  corner /= paths.len() as f64;
  assert!((corner - 1.5).abs() < 0.08, "corner mean {corner}");
}

/// `α = d − 1` from a positive definite start drives the squared Bessel degree to zero; the
/// Poisson-mixture boundary sampler keeps the mean `x₀ + α t I` and the paths in the cone.
#[test]
fn boundary_degree_uses_the_dimension_zero_squared_bessel() {
  let process = Wishart::new(
    1.0,
    Array2::<f64>::zeros((2, 2)),
    Array2::<f64>::eye(2),
    Array2::<f64>::eye(2),
    3,
    Some(1.0),
    Deterministic::new(8),
  );
  let paths = process.sample_par(10_000);
  let mut mean = Array2::<f64>::zeros((2, 2));
  for p in &paths {
    for j in 0..3 {
      assert_in_the_cone(&p.slice(s![j, .., ..]).to_owned());
    }
    mean += &p.slice(s![2, .., ..]);
  }
  mean /= paths.len() as f64;
  let want = process.mean(1.0);
  for i in 0..2 {
    for j in 0..2 {
      assert!((want[(i, j)] - if i == j { 2.0 } else { 0.0 }).abs() < 1e-12);
      assert!(
        (mean[(i, j)] - want[(i, j)]).abs() < 0.06,
        "entry {i},{j}: {}",
        mean[(i, j)]
      );
    }
  }
}

/// `d = 1` is CIR: `E[X_t] = e^{2bt} x₀ + α a² (e^{2bt} − 1) / (2b)`, so the
/// block-exponential drift maps must reproduce that closed form.
#[test]
fn one_dimensional_mean_is_the_cir_mean() {
  let process = Wishart::new(
    2.0,
    array![[-0.8_f64]],
    array![[0.4_f64]],
    array![[0.5_f64]],
    8,
    Some(0.7),
    Deterministic::new(1),
  );
  let t = 0.7_f64;
  let e = (2.0 * -0.8 * t).exp();
  let want = e * 0.5 + 2.0 * 0.16 * (e - 1.0) / (2.0 * -0.8);
  assert!((process.mean(t)[(0, 0)] - want).abs() < 1e-12);
  let path = process.sample();
  assert_eq!(path.dim(), (8, 1, 1));
  assert_eq!(path[(0, 0, 0)], 0.5);
  assert!(path.iter().all(|x| *x >= 0.0));
}

#[test]
fn deterministic_seed_reproduces_and_consecutive_paths_differ() {
  let a = general_two_dimensional(7).sample();
  let b = general_two_dimensional(7).sample();
  assert_eq!(a, b);
  let mut sampler = general_two_dimensional(7).sampler();
  let first = sampler.sample();
  let second = sampler.sample();
  assert_ne!(first, second);
  let chunks = general_two_dimensional(7).sample_par(2);
  assert_ne!(chunks[0], chunks[1]);
}

#[test]
#[should_panic(
  expected = "alpha must satisfy `alpha >= T::from_usize_(d - 1)`, got alpha = 0.9, d = 2"
)]
fn rejects_a_degree_below_d_minus_one() {
  let _ = Wishart::new(
    0.9,
    Array2::<f64>::zeros((2, 2)),
    Array2::<f64>::eye(2),
    Array2::<f64>::eye(2),
    4,
    None,
    Unseeded,
  );
}

#[test]
#[should_panic(expected = "not positive semidefinite")]
fn rejects_an_indefinite_start() {
  let _ = Wishart::new(
    3.0,
    Array2::<f64>::zeros((2, 2)),
    Array2::<f64>::eye(2),
    array![[1.0_f64, 2.0], [2.0, 1.0]],
    4,
    None,
    Unseeded,
  );
}

fn isotropic(a: Array2<f64>) -> Wishart<f64, Deterministic> {
  Wishart::new(
    2.0,
    Array2::zeros((2, 2)),
    a,
    Array2::eye(2),
    2,
    None,
    Deterministic::new(1),
  )
}

#[test]
fn laplace_checks_every_direction_even_when_the_determinant_is_positive() {
  let process = isotropic(Array2::eye(2));
  for scale in [1.0, 0.5] {
    let v = Array2::eye(2) * scale;
    assert_eq!(process.laplace_transform(&v, 1.0), f64::INFINITY);
  }
  let v = array![[0.25, 0.3], [0.3, 0.25]];
  assert_eq!(process.laplace_transform(&v, 1.0), f64::INFINITY);
}

#[test]
fn laplace_rejects_invalid_queries_without_panicking() {
  let process = isotropic(Array2::eye(2));
  for t in [-1.0, f64::NAN, f64::INFINITY] {
    assert!(process.laplace_transform(&Array2::eye(2), t).is_nan());
  }
  for v in [
    Array2::zeros((2, 1)),
    Array2::eye(1),
    array![[0.0, 1.0], [0.0, 0.0]],
    array![[f64::NAN, 0.0], [0.0, 0.0]],
    array![[0.0, 0.0], [0.0, f64::INFINITY]],
  ] {
    assert!(process.laplace_transform(&v, 1.0).is_nan());
  }
}

#[test]
fn laplace_keeps_the_deterministic_directions_of_a_singular_covariance() {
  let process = isotropic(array![[0.0, 1.0], [0.0, 0.0]]);
  let v = array![[1.0, 0.0], [0.0, 0.25]];
  let got = process.laplace_transform(&v, 1.0);
  assert!((got - 2.0 * 1.5_f64.exp()).abs() < 1e-12);
  assert!((process.laplace_transform(&v, 0.0) - 1.25_f64.exp()).abs() < 1e-12);
  assert_eq!(
    process.laplace_transform(&Array2::eye(2), 1.0),
    f64::INFINITY
  );
}

#[test]
fn laplace_checks_the_symmetric_form_for_noncommuting_inputs() {
  let process = isotropic(array![[1.0, 0.0], [0.0, 0.5]]);
  let v = array![[0.0, 0.5], [0.5, 0.0]];
  let got = process.laplace_transform(&v, 1.0);
  assert!((got - (5.0_f64 / 6.0).exp() / 0.75).abs() < 1e-12);
  assert_eq!(process.laplace_transform(&(v * 2.5), 1.0), f64::INFINITY);
}

#[test]
fn laplace_of_the_absorbing_scalar_zero_is_one() {
  let process = Wishart::new(
    0.0_f32,
    Array2::zeros((1, 1)),
    Array2::eye(1),
    Array2::zeros((1, 1)),
    2,
    None,
    Deterministic::new(1),
  );
  assert_eq!(process.laplace_transform(&array![[1.0]], 1.0), 1.0);
}

fn central_isotropic(d: usize) -> Wishart<f64, Deterministic> {
  Wishart::new(
    2.0,
    Array2::zeros((d, d)),
    Array2::eye(d),
    Array2::zeros((d, d)),
    2,
    None,
    Deterministic::new(1),
  )
}

#[test]
fn laplace_detects_the_boundary_with_zero_initial_state() {
  let process = central_isotropic(2);
  for scale in [0.5, 1.0] {
    assert_eq!(
      process.laplace_transform(&(Array2::eye(2) * scale), 1.0),
      f64::INFINITY
    );
  }
  let near = 0.5 - 1e-6;
  let got = process.laplace_transform(&(Array2::eye(2) * near), 1.0);
  assert!((got * (1.0 - 2.0 * near).powi(2) - 1.0).abs() < 1e-8);
}

#[test]
fn laplace_cancels_opposite_loadings_on_a_common_factor() {
  let process = Wishart::new(
    2.0_f32,
    Array2::zeros((2, 2)),
    array![[1.0, 1.0], [0.0, 0.0]],
    Array2::zeros((2, 2)),
    2,
    None,
    Deterministic::new(1),
  );
  let v = array![[4096.0_f32, 0.0], [0.0, -4096.0]];
  assert_eq!(process.laplace_transform(&v, 1.0), 1.0);
}

#[test]
fn laplace_respects_a_driftless_coordinate_at_the_pole() {
  let process = Wishart::new(
    2.0_f64,
    array![[0.0, 0.0], [0.0, -1.0]],
    Array2::eye(2),
    Array2::zeros((2, 2)),
    2,
    None,
    Deterministic::new(1),
  );
  for s in [0.25, 0.5 - 1e-8, 0.5] {
    let v = array![[s, 0.0], [0.0, 0.0]];
    let got = process.laplace_transform(&v, 1.0);
    if s == 0.5 {
      assert_eq!(got, f64::INFINITY);
    } else {
      assert!((got * (1.0 - 2.0 * s) - 1.0).abs() < 1e-7);
    }
  }
}

#[test]
fn laplace_preserves_a_large_negative_loading() {
  let process = Wishart::new(
    0.0_f64,
    Array2::zeros((1, 1)),
    Array2::eye(1),
    Array2::eye(1),
    2,
    None,
    Deterministic::new(1),
  );
  let v = -2.0_f64.powi(55);
  let got = process.laplace_transform(&array![[v]], 1.0);
  assert!((got - (v / (1.0 - 2.0 * v)).exp()).abs() < 1e-14);
}

#[test]
fn laplace_preserves_a_driftless_row_of_a_coupled_process() {
  let process = Wishart::new(
    2.0_f64,
    array![[0.0, 0.0], [1.0, 0.0]],
    Array2::eye(2),
    Array2::zeros((2, 2)),
    2,
    None,
    Deterministic::new(1),
  );
  assert_eq!(
    process.laplace_transform(&array![[0.5, 0.0], [0.0, 0.0]], 1.0),
    f64::INFINITY
  );
}

mod moments;
