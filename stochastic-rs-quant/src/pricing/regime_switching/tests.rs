use ndarray::array;

use super::*;

const TOL_FOURIER: f64 = 0.15;

#[test]
fn rs_single_regime_matches_bsm() {
  use super::super::fourier::BsmFourier;
  use super::super::fourier::LewisPricer;

  let sigma = 0.2;
  let r = 0.05;
  let q = 0.01;

  let rs_model = RegimeSwitchingModel {
    q_matrix: array![[0.0]],
    vols: array![sigma],
    initial_state: 0,
  };

  let bsm_model = BsmFourier { sigma };

  let rs_price = LewisPricer::price_call(&rs_model, 100.0, 100.0, r, q, 1.0);
  let bsm_price = LewisPricer::price_call(&bsm_model, 100.0, 100.0, r, q, 1.0);

  assert!(
    (rs_price - bsm_price).abs() < TOL_FOURIER,
    "Single-regime RS should match BSM: rs={rs_price}, bsm={bsm_price}"
  );
}

#[test]
fn rs_two_regime_prices_positive() {
  use super::super::fourier::LewisPricer;

  let model = RegimeSwitchingModel {
    q_matrix: array![[-0.5, 0.5], [1.0, -1.0]],
    vols: array![0.15, 0.35],
    initial_state: 0,
  };

  let price = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
  assert!(
    price > 0.0,
    "Two-regime RS call price should be positive, got={price}"
  );
}

#[test]
fn rs_call_decreases_with_strike() {
  use super::super::fourier::LewisPricer;

  let model = RegimeSwitchingModel {
    q_matrix: array![[-0.5, 0.5], [1.0, -1.0]],
    vols: array![0.15, 0.35],
    initial_state: 0,
  };

  let p1 = LewisPricer::price_call(&model, 100.0, 90.0, 0.05, 0.01, 1.0);
  let p2 = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
  let p3 = LewisPricer::price_call(&model, 100.0, 110.0, 0.05, 0.01, 1.0);

  assert!(
    p1 > p2 && p2 > p3,
    "RS call should decrease with strike: p(90)={p1}, p(100)={p2}, p(110)={p3}"
  );
}

#[test]
fn rs_put_call_parity() {
  use super::super::fourier::CarrMadanPricer;
  use super::super::fourier::LewisPricer;

  let model = RegimeSwitchingModel {
    q_matrix: array![[-0.5, 0.5], [1.0, -1.0]],
    vols: array![0.15, 0.35],
    initial_state: 0,
  };

  let s = 100.0;
  let k = 100.0;
  let r = 0.05;
  let q_div = 0.01;
  let t = 1.0;

  let call = LewisPricer::price_call(&model, s, k, r, q_div, t);
  let pricer = CarrMadanPricer::default();
  let put = pricer.price_put(&model, s, k, r, q_div, t);

  let lhs = call - put;
  let rhs = s * (-q_div * t).exp() - k * (-r * t).exp();
  assert!(
    (lhs - rhs).abs() < 0.5,
    "Put-call parity: C-P={lhs}, S*e^{{-qT}} - K*e^{{-rT}}={rhs}"
  );
}

#[test]
fn rs_three_regime_prices_positive() {
  use super::super::fourier::LewisPricer;

  let model = RegimeSwitchingModel {
    q_matrix: array![[-1.0, 0.5, 0.5], [0.3, -0.6, 0.3], [0.4, 0.4, -0.8],],
    vols: array![0.10, 0.25, 0.50],
    initial_state: 0,
  };

  let price = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
  assert!(
    price > 0.0,
    "Three-regime RS call price should be positive, got={price}"
  );
}

#[test]
fn rs_lewis_vs_carr_madan() {
  use super::super::fourier::CarrMadanPricer;
  use super::super::fourier::LewisPricer;

  let model = RegimeSwitchingModel {
    q_matrix: array![[-0.5, 0.5], [1.0, -1.0]],
    vols: array![0.15, 0.35],
    initial_state: 0,
  };

  let lewis_price = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
  let cm_price = CarrMadanPricer::default().price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);

  assert!(
    (lewis_price - cm_price).abs() < TOL_FOURIER,
    "RS Lewis vs Carr-Madan: lewis={lewis_price}, cm={cm_price}"
  );
}

#[test]
fn matrix_exp_identity() {
  let zero = Array2::<Complex64>::zeros((2, 2));
  let result = matrix_exp_complex(&zero);
  for i in 0..2 {
    for j in 0..2 {
      let expected = if i == j { 1.0 } else { 0.0 };
      assert!(
        (result[[i, j]].re - expected).abs() < 1e-12 && result[[i, j]].im.abs() < 1e-12,
        "exp(0)[{i}][{j}] = {:?}, expected {expected}",
        result[[i, j]]
      );
    }
  }
}

#[test]
fn matrix_exp_diagonal() {
  let a = Complex64::new(1.5, 0.0);
  let b = Complex64::new(-0.5, 0.0);
  let mut mat = Array2::<Complex64>::zeros((2, 2));
  mat[[0, 0]] = a;
  mat[[1, 1]] = b;
  let result = matrix_exp_complex(&mat);
  assert!(
    (result[[0, 0]] - a.exp()).norm() < 1e-10,
    "exp(diag)[0][0] = {:?}, expected {:?}",
    result[[0, 0]],
    a.exp()
  );
  assert!(
    (result[[1, 1]] - b.exp()).norm() < 1e-10,
    "exp(diag)[1][1] = {:?}, expected {:?}",
    result[[1, 1]],
    b.exp()
  );
}

#[test]
fn matrix_exp_generator() {
  let t = 1.0;
  let mut q_mat = Array2::<Complex64>::zeros((2, 2));
  q_mat[[0, 0]] = Complex64::new(-0.5 * t, 0.0);
  q_mat[[0, 1]] = Complex64::new(0.5 * t, 0.0);
  q_mat[[1, 0]] = Complex64::new(1.0 * t, 0.0);
  q_mat[[1, 1]] = Complex64::new(-t, 0.0);
  let result = matrix_exp_complex(&q_mat);

  for i in 0..2 {
    let row_sum: f64 = (0..2).map(|j| result[[i, j]].re).sum();
    assert!(
      (row_sum - 1.0).abs() < 1e-10,
      "Row {i} sum = {row_sum}, expected 1.0"
    );
  }

  for i in 0..2 {
    for j in 0..2 {
      assert!(
        result[[i, j]].re >= -1e-12,
        "exp(tQ)[{i}][{j}] = {}, should be non-negative",
        result[[i, j]].re
      );
    }
  }
}

#[test]
fn cos_single_regime_call_positive() {
  let pricer = CosPricer::default();
  let q_mat = array![[0.0]];
  let vols = array![0.2];
  let price = pricer.price_call(100.0, 100.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);
  assert!(
    price > 0.0,
    "COS single-regime call price should be positive, got={price}"
  );
}

#[test]
fn cos_two_regime_call_positive() {
  let pricer = CosPricer::default();
  let q_mat = array![[-0.5, 0.5], [1.0, -1.0]];
  let vols = array![0.15, 0.35];
  let price = pricer.price_call(100.0, 100.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);
  assert!(
    price > 0.0,
    "COS two-regime call price should be positive, got={price}"
  );
}

#[test]
fn cos_call_decreases_with_strike() {
  let pricer = CosPricer::default();
  let q_mat = array![[-0.5, 0.5], [1.0, -1.0]];
  let vols = array![0.15, 0.35];

  let p1 = pricer.price_call(100.0, 90.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);
  let p2 = pricer.price_call(100.0, 100.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);
  let p3 = pricer.price_call(100.0, 110.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);

  assert!(
    p1 > p2 && p2 > p3,
    "COS call should decrease with strike: p(90)={p1}, p(100)={p2}, p(110)={p3}"
  );
}

#[test]
fn cos_agrees_with_lewis() {
  use super::super::fourier::LewisPricer;

  let pricer = CosPricer {
    n: Some(512),
    l: 14.0,
  };

  let q_mat = array![[0.0]];
  let vols = array![0.2];

  let cos_call = pricer.price_call(100.0, 100.0, 0.05, 0.01, 1.0, q_mat.view(), vols.view(), 0);

  let model = RegimeSwitchingModel {
    q_matrix: q_mat,
    vols,
    initial_state: 0,
  };
  let lewis_call = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);

  assert!(
    (cos_call - lewis_call).abs() < 0.5,
    "COS vs Lewis single-regime: cos={cos_call}, lewis={lewis_call}"
  );
}

/// At `t = 0` the option is its payoff, and past expiry NaN, the put not floored to `0.0`.
#[test]
fn cos_at_expiry_pays_out_and_is_nan_past_it() {
  let pricer = CosPricer::default();
  let q_mat = array![[-0.5, 0.5], [1.0, -1.0]];
  let vols = array![0.15, 0.35];
  let call = |s, t| pricer.price_call(s, 100.0, 0.05, 0.01, t, q_mat.view(), vols.view(), 0);
  let put = |s, t| pricer.price_put(s, 100.0, 0.05, 0.01, t, q_mat.view(), vols.view(), 0);
  assert_eq!((call(110.0, 0.0), put(110.0, 0.0)), (10.0, 0.0));
  assert_eq!((call(100.0, 0.0), put(90.0, 0.0)), (0.0, 10.0));
  assert!(call(100.0, -1.0).is_nan() && put(100.0, -1.0).is_nan());
}

#[test]
fn cos_put_call_parity() {
  let pricer = CosPricer::default();

  let s = 100.0;
  let k = 100.0;
  let r = 0.05;
  let q_div = 0.01;
  let t = 1.0;
  let q_mat = array![[-0.5, 0.5], [1.0, -1.0]];
  let vols = array![0.15, 0.35];

  let call = pricer.price_call(s, k, r, q_div, t, q_mat.view(), vols.view(), 0);
  let put = pricer.price_put(s, k, r, q_div, t, q_mat.view(), vols.view(), 0);

  let lhs = call - put;
  let rhs = s * (-q_div * t).exp() - k * (-r * t).exp();
  assert!(
    (lhs - rhs).abs() < 0.5,
    "COS put-call parity: C-P={lhs}, expected={rhs}"
  );
}
