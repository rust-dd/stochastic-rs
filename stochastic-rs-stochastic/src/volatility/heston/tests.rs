use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::malliavin::Malliavin;
use crate::traits::ProcessExt;

#[test]
#[should_panic(expected = "v0 must satisfy `v0 >= T::zero()`, got v0 = -0.1")]
fn negative_initial_variance_panics() {
  let _ = Heston::new(
    100.0_f64,
    -0.1,
    1.0,
    0.04,
    0.3,
    -0.5,
    0.0,
    8,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::Absorption,
    Unseeded,
  );
}

#[test]
fn square_root_euler_uses_the_same_volatility_for_both_shocks() {
  let model = Heston::new(
    100.0_f32,
    0.04,
    0.5,
    0.06,
    1.3,
    0.45,
    0.03,
    257,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::FullTruncation,
    Deterministic::new(44),
  );
  let [spot, variance] = model.sample();
  let [ds, dv] = model.cgns.sample_impl(&Deterministic::new(44).derive());
  let dt = model.cgns.dt();
  let (mut s, mut carried) = (model.s0, model.v0);
  for i in 1..model.n {
    let v = carried.max(0.0);
    let volatility = v.sqrt();
    s = s + model.mu * s * dt + s * volatility * ds[i - 1];
    carried += model.kappa * (model.theta - v) * dt + model.sigma * volatility * dv[i - 1];
    assert_eq!(
      variance[i].to_bits(),
      carried.max(0.0).to_bits(),
      "variance at step {i}"
    );
    assert_eq!(spot[i].to_bits(), s.to_bits(), "spot at step {i}");
  }
}

#[test]
fn variance_path_stays_non_negative() {
  let p = Heston::new(
    100.0_f64,
    0.04,
    1.5,
    0.04,
    0.5,
    -0.7,
    0.0,
    128,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::Absorption,
    Unseeded,
  );
  let [_s, v] = p.sample();
  assert!(v.iter().all(|x| *x >= 0.0));
}

/// Andersen QE with Feller violated (2κθ = 0.16 < ξ² = 0.25): variance non-negative, E[V_T] the
/// exact CIR mean, and E[S_T] ≈ S_0 up to the plain scheme's bias (§4.3's fix is not applied).
#[test]
fn qe_variance_mean_and_asset_martingale() {
  let (s0, v0, kappa, theta, sigma, rho, mu) = (100.0_f64, 0.04, 2.0, 0.04, 0.5, -0.7, 0.0);
  let (n, t, m) = (64usize, 1.0_f64, 30_000usize);
  let model = Heston::new(
    s0,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    mu,
    n,
    Some(t),
    HestonPow::Sqrt,
    VarianceBoundary::Absorption,
    Deterministic::new(20_240_601),
  )
  .qe();

  let mut sum_s = 0.0;
  let mut sum_v = 0.0;
  let mut nonneg = true;
  for _ in 0..m {
    let [s, v] = model.sample();
    sum_s += s[n - 1];
    sum_v += v[n - 1];
    if v.iter().any(|x| *x < 0.0) {
      nonneg = false;
    }
  }
  let mean_s = sum_s / m as f64;
  let mean_v = sum_v / m as f64;
  let v_exact = theta + (v0 - theta) * (-kappa * t).exp();

  assert!(
    nonneg,
    "QE variance must stay non-negative (Feller violated here)"
  );
  assert!(
    (mean_v - v_exact).abs() / v_exact < 0.05,
    "QE E[V_T] = {mean_v}, exact CIR mean = {v_exact}"
  );
  assert!(
    (mean_s - s0).abs() / s0 < 0.025,
    "QE asset not ~martingale: E[S_T] = {mean_s}, S_0 = {s0}"
  );
}

/// QE is a square-root (CIR) scheme; it must reject the 3/2 variance.
#[test]
#[should_panic(
  expected = "pow must satisfy `matches!(pow, HestonPow::Sqrt)`, got pow = ThreeHalves"
)]
fn qe_rejects_three_halves() {
  let _ = Heston::new(
    100.0_f64,
    0.04,
    2.0,
    0.04,
    0.5,
    -0.7,
    0.0,
    16,
    Some(1.0),
    HestonPow::ThreeHalves,
    VarianceBoundary::Absorption,
    Unseeded,
  )
  .qe()
  .sample();
}

fn qe_switch(kappa: f64, sigma: f64, s0: f64) -> Heston<f64, AndersenQe> {
  Heston::new(
    s0,
    0.04,
    kappa,
    0.04,
    sigma,
    -0.7,
    0.0,
    16,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::Absorption,
    Unseeded,
  )
  .qe()
}

#[test]
#[should_panic(expected = "kappa must satisfy `kappa > T::zero()`, got kappa = 0.0")]
fn qe_switch_rejects_a_zero_mean_reversion() {
  let _ = qe_switch(0.0, 0.5, 100.0);
}

#[test]
#[should_panic(expected = "sigma must satisfy `sigma > T::zero()`, got sigma = 0.0")]
fn qe_switch_rejects_a_zero_vol_of_vol() {
  let _ = qe_switch(2.0, 0.0, 100.0);
}

#[test]
#[should_panic(expected = "s0 must satisfy `s0 > T::zero()`, got s0 = 0.0")]
fn qe_switch_rejects_a_non_positive_spot() {
  let _ = qe_switch(2.0, 0.5, 0.0);
}

#[test]
#[should_panic(expected = "sigma must satisfy `sigma > T::zero()`, got sigma = 0.0")]
fn qe_rechecks_its_parameters_where_the_scheme_runs() {
  let _ = qe_switch(2.0, 0.5, 100.0).with_sigma(0.0).sample();
}

#[test]
fn the_boundary_selects_the_step() {
  let make = |b| {
    Heston::<f64, Euler, Deterministic>::new(
      100.0,
      0.0,
      2.0,
      0.04,
      2.0,
      -0.7,
      0.03,
      65,
      Some(1.0),
      HestonPow::Sqrt,
      b,
      Deterministic::new(3),
    )
    .sample()
  };
  let [_, absorption] = make(VarianceBoundary::Absorption);
  let [_, reflect] = make(VarianceBoundary::Reflect);
  assert!(absorption.iter().all(|v| *v >= 0.0) && reflect.iter().all(|v| *v >= 0.0));
  let split = absorption
    .iter()
    .zip(reflect.iter())
    .position(|(f, r)| f != r);
  let split = split.expect("v0 = 0 under a vol-of-vol of 2 crosses zero, where the two steps part");
  assert_eq!(absorption[split], 0.0);
  assert!(reflect[split] > 0.0);
}

#[test]
fn the_initial_values_are_the_first_points() {
  let h = Heston::<f64, Euler, Deterministic>::new(
    123.0,
    0.07,
    2.0,
    0.04,
    0.5,
    -0.7,
    0.03,
    65,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::Absorption,
    Deterministic::new(1),
  );
  let [s, v] = h.sample();
  assert_eq!((s[0], v[0]), (123.0, 0.07));
  let [s, v] = Heston::<f64>::default().sample();
  assert_eq!(
    (s[0], v[0]),
    (Heston::<f64>::default().s0, Heston::<f64>::default().v0)
  );
}

#[test]
fn the_variance_derivative_sums_its_rate_backward_along_the_sampled_variance() {
  let (kappa, theta, dt) = (2.0_f64, 0.04, 1.0 / 16.0);
  for (pow, sigma) in [(HestonPow::Sqrt, 0.3_f64), (HestonPow::ThreeHalves, 2.0)] {
    let make = || {
      Heston::<f64, Euler, Deterministic>::new(
        100.0,
        0.04,
        kappa,
        theta,
        sigma,
        -0.7,
        0.05,
        17,
        Some(1.0),
        pow,
        VarianceBoundary::Absorption,
        Deterministic::new(9),
      )
    };
    let Malliavin {
      paths, derivative, ..
    } = make().malliavin();
    assert_eq!(paths, make().sample());
    let v = &paths[1];
    let (p, rate): (f64, &dyn Fn(f64) -> f64) = match pow {
      HestonPow::Sqrt => (0.5, &|x| {
        -kappa / 2.0 - (kappa * theta / 2.0 - sigma * sigma / 8.0) / x
      }),
      HestonPow::ThreeHalves => (1.5, &|x| {
        kappa / 2.0 - 3.0 * kappa * theta / (2.0 * x) - 3.0 * sigma * sigma * x / 8.0
      }),
    };
    for i in 0..17 {
      let tail = (i..16).map(|k| rate(v[k]) * dt).sum::<f64>();
      let expected = sigma * v[16].powf(p) * tail.exp();
      assert!(
        (derivative[i] - expected).abs() <= 1e-12 * expected,
        "{pow:?}, t_{i}: {} against {expected}",
        derivative[i]
      );
    }
  }
}

/// A generic re-tag type-checks only if `qe` keeps the handle it was given.
#[test]
fn qe_keeps_the_backend_handle() {
  fn retag<B: crate::euler::EulerBackend<f64>>(
    h: Heston<f64, Euler, Unseeded, B>,
  ) -> Heston<f64, AndersenQe, Unseeded, B> {
    h.qe()
  }
  assert_eq!(retag(Heston::default().on::<Cpu>()).backend(), &Cpu);
}

fn reuse_paths<T: FloatExt, P: ProcessExt<T, Output = [Array1<T>; 2]>>(a: P, b: P) {
  let (mut filling, mut fresh) = (a.sampler(), b.sampler());
  let mut out = filling.sample();
  assert_eq!(out, fresh.sample());
  let ptrs = [out[0].as_ptr(), out[1].as_ptr()];
  for _ in 0..3 {
    for row in &mut out {
      row.fill(T::nan());
    }
    filling.sample_into(&mut out);
    assert_eq!(out, fresh.sample());
    assert_eq!(ptrs, [out[0].as_ptr(), out[1].as_ptr()]);
  }
}

fn check_reuse<T: FloatExt>() {
  let f = T::from_f64_fast;
  for n in [2, 64, 65, 258] {
    for boundary in [
      VarianceBoundary::FullTruncation,
      VarianceBoundary::Absorption,
      VarianceBoundary::Reflect,
    ] {
      let make = || {
        Heston::new(
          f(100.0),
          f(0.05),
          f(0.4),
          f(0.2),
          f(0.6),
          f(-0.7),
          f(0.03),
          n,
          Some(f(5.0)),
          HestonPow::Sqrt,
          boundary,
          Deterministic::new(31),
        )
      };
      reuse_paths(make(), make());
      reuse_paths(make().qe(), make().qe());
    }
  }
}

#[test]
fn repeated_draws_reuse_spot_and_variance_without_shifting_the_stream() {
  check_reuse::<f32>();
  check_reuse::<f64>();
}

#[test]
fn qe_counts_branch_draws_and_preserves_the_absorbing_state() {
  for (v0, theta, sigma, u, expected_draws, zero) in [
    (0.04, 0.04, 0.2, 0.5, (2, 0), false),
    (0.0, 0.04, 1.0, 0.1, (1, 1), true),
    (0.0, 0.04, 1.0, 0.99, (1, 1), false),
    (0.0, 0.0, 1.0, 0.99, (1, 1), true),
  ] {
    let qe = qe_switch(2.0, sigma, 100.0)
      .with_points(2)
      .with_v0(v0)
      .with_theta(theta);
    let (mut normals, mut uniforms) = (0, 0);
    let log_s = scheme::qe_log_path(
      &qe,
      || {
        normals += 1;
        0.3
      },
      || {
        uniforms += 1;
        u
      },
      |_, _, v| {
        assert!(v.is_finite() && v >= 0.0);
        assert_eq!(v == 0.0, zero);
      },
    );
    assert!(log_s.is_finite());
    assert_eq!((normals, uniforms), expected_draws);
  }
  let qe = qe_switch(2.0, 0.5, 100.0)
    .with_v0(0.0)
    .with_theta(0.0)
    .with_mu(0.05);
  let [s, v] = qe.sample();
  assert!(v.iter().all(|&x| x == 0.0));
  assert!((s[qe.n - 1] - 100.0 * 0.05_f64.exp()).abs() < 1e-11);
}
