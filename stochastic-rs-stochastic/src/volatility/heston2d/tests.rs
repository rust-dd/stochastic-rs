use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

/// MATLAB `Heston2D.m` example ordering over `(Z1, Z2, W1, W2)`.
fn rho_default<T: FloatExt>() -> [T; 6] {
  [
    T::from_f64_fast(0.5),
    T::from_f64_fast(-0.5),
    T::zero(),
    T::zero(),
    T::from_f64_fast(-0.5),
    T::from_f64_fast(0.5),
  ]
}

struct ValidInputs {
  x0: [f64; 2],
  v0: [f64; 2],
  mu: [f64; 2],
  theta: [f64; 2],
  kappa: [f64; 2],
  sigma: [f64; 2],
  rho: [f64; 6],
  t: Option<f64>,
}

impl Default for ValidInputs {
  fn default() -> Self {
    Self {
      x0: [0.0, 0.0],
      v0: [0.4, 0.4],
      mu: [0.0, 0.0],
      theta: [0.4, 0.4],
      kappa: [2.0, 2.0],
      sigma: [1.0, 1.0],
      rho: rho_default(),
      t: Some(1.0),
    }
  }
}

impl ValidInputs {
  fn build(self) -> Heston2D<f64, Deterministic> {
    Heston2D::new(
      self.x0,
      self.v0,
      self.mu,
      self.theta,
      self.kappa,
      self.sigma,
      self.rho,
      16,
      self.t,
      VarianceBoundary::Absorption,
      Deterministic::new(17),
    )
  }
}

#[test]
fn the_output_names_its_slots() {
  let h = Heston2D::<f64, _>::new(
    [0.0, 0.0],
    [0.4, 0.4],
    [0.0, 0.0],
    [0.4, 0.4],
    [2.0, 2.0],
    [1.0, 1.0],
    rho_default(),
    512,
    Some(1.0),
    VarianceBoundary::Absorption,
    Deterministic::new(1),
  );
  let Heston2DPaths { x1, v1, x2, v2, .. } = h.sample();
  assert_eq!(x1.len(), 512);
  assert_eq!(v1.len(), 512);
  assert_eq!(x2.len(), 512);
  assert_eq!(v2.len(), 512);
  assert!(v1.iter().all(|x| *x >= 0.0));
  assert!(v2.iter().all(|x| *x >= 0.0));
}

#[test]
fn seeded_is_deterministic() {
  let mk = || {
    Heston2D::<f64, Deterministic>::new(
      [0.0, 0.0],
      [0.4, 0.4],
      [0.0, 0.0],
      [0.4, 0.4],
      [2.0, 2.0],
      [1.0, 1.0],
      rho_default(),
      128,
      Some(1.0),
      VarianceBoundary::Absorption,
      Deterministic::new(42),
    )
  };
  let Heston2DPaths { x1: a, x2: b, .. } = mk().sample();
  let Heston2DPaths { x1: c, x2: d, .. } = mk().sample();
  for i in 0..a.len() {
    assert!((a[i] - c[i]).abs() < 1e-12);
    assert!((b[i] - d[i]).abs() < 1e-12);
  }
}

/// A long constant-mean path recovers the configured price-driver correlation.
#[test]
fn cross_correlation_matches_rho() {
  let rho_w1w2 = 0.8_f64;
  let rho = [0.0, 0.0, 0.0, 0.0, 0.0, rho_w1w2];
  let h = Heston2D::<f64, Deterministic>::new(
    [0.0, 0.0],
    [0.4, 0.4],
    [0.0, 0.0],
    [0.4, 0.4],
    [2.0, 2.0],
    [0.5, 0.5],
    rho,
    20_000,
    Some(1.0),
    VarianceBoundary::Absorption,
    Deterministic::new(7),
  );
  let Heston2DPaths { x1, x2, .. } = h.sample();
  let r1 = Array1::from_iter((1..x1.len()).map(|i| x1[i] - x1[i - 1]));
  let r2 = Array1::from_iter((1..x2.len()).map(|i| x2[i] - x2[i - 1]));
  let n = r1.len() as f64;
  let mean1 = r1.iter().sum::<f64>() / n;
  let mean2 = r2.iter().sum::<f64>() / n;
  let cov = r1
    .iter()
    .zip(r2.iter())
    .map(|(a, b)| (a - mean1) * (b - mean2))
    .sum::<f64>()
    / n;
  let var1 = r1.iter().map(|a| (a - mean1).powi(2)).sum::<f64>() / n;
  let var2 = r2.iter().map(|b| (b - mean2).powi(2)).sum::<f64>() / n;
  let corr = cov / (var1.sqrt() * var2.sqrt());
  assert!(
    (corr - rho_w1w2).abs() < 0.05,
    "sample corr {corr:.4} far from target {rho_w1w2}"
  );
}

#[test]
#[should_panic(expected = "rho must satisfy `pivot >= -tol`, got pivot 4")]
fn rejects_non_psd_correlation() {
  let bad = [0.99, 0.99, 0.99, 0.99, 0.99, -0.99];
  let _ = Heston2D::<f64, _>::new(
    [0.0, 0.0],
    [0.4, 0.4],
    [0.0, 0.0],
    [0.4, 0.4],
    [2.0, 2.0],
    [1.0, 1.0],
    bad,
    16,
    Some(1.0),
    VarianceBoundary::Absorption,
    Deterministic::new(3),
  );
}

#[test]
#[should_panic(
  expected = "rho must satisfy `residual.abs() <= tol`, got residual at pivot 2 = 0.5"
)]
fn rejects_inconsistent_zero_cholesky_pivot() {
  let inputs = ValidInputs {
    rho: [1.0, 0.0, 0.0, 0.5, 0.0, 0.0],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
fn accepts_consistent_zero_cholesky_pivot() {
  let inputs = ValidInputs {
    rho: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ..ValidInputs::default()
  };
  let model = inputs.build();
  let Heston2DPaths { x1, v1, x2, v2, .. } = model.sample();
  assert!(x1.iter().chain(v1.iter()).all(|value| value.is_finite()));
  assert!(x2.iter().chain(v2.iter()).all(|value| value.is_finite()));
}

#[test]
#[should_panic(
  expected = "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = Some(-1.0)"
)]
fn rejects_negative_time_horizon() {
  let inputs = ValidInputs {
    t: Some(-1.0),
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(
  expected = "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = Some(0.0)"
)]
fn rejects_zero_time_horizon() {
  let inputs = ValidInputs {
    t: Some(0.0),
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(
  expected = "t must satisfy `t.is_none_or(|t| t > T::zero() && t.is_finite())`, got t = Some(NaN)"
)]
fn rejects_non_finite_time_horizon() {
  let inputs = ValidInputs {
    t: Some(f64::NAN),
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "x0[0] must satisfy `x0[i].is_finite()`, got x0[0] = inf")]
fn rejects_non_finite_initial_log_price() {
  let inputs = ValidInputs {
    x0: [f64::INFINITY, 0.0],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "v0[1] must satisfy `v0[i].is_finite()`, got v0[1] = NaN")]
fn rejects_non_finite_initial_variance() {
  let inputs = ValidInputs {
    v0: [0.4, f64::NAN],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "mu[1] must satisfy `mu[i].is_finite()`, got mu[1] = -inf")]
fn rejects_non_finite_drift() {
  let inputs = ValidInputs {
    mu: [0.0, f64::NEG_INFINITY],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "theta[0] must satisfy `theta[i].is_finite()`, got theta[0] = NaN")]
fn rejects_non_finite_long_run_variance() {
  let inputs = ValidInputs {
    theta: [f64::NAN, 0.4],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "kappa[1] must satisfy `kappa[i].is_finite()`, got kappa[1] = inf")]
fn rejects_non_finite_mean_reversion() {
  let inputs = ValidInputs {
    kappa: [2.0, f64::INFINITY],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "sigma[0] must satisfy `sigma[i].is_finite()`, got sigma[0] = NaN")]
fn rejects_non_finite_volatility_of_volatility() {
  let inputs = ValidInputs {
    sigma: [f64::NAN, 1.0],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

#[test]
#[should_panic(expected = "rho[4] must satisfy `rho[k].is_finite()`, got rho[4] = NaN")]
fn rejects_non_finite_correlation() {
  let inputs = ValidInputs {
    rho: [0.5, -0.5, 0.0, 0.0, f64::NAN, 0.5],
    ..ValidInputs::default()
  };
  let _ = inputs.build();
}

/// FSDA `Heston2D.m`'s sub-Feller asset 0, `2·kappa·theta < sigma²`: accepted, as by `Cir`, and the
/// reflected variance stays finite and non-negative.
#[test]
fn accepts_matlab_feller_violation_under_reflection() {
  let model = Heston2D::<f64, _>::new(
    [0.0, 0.0],
    [0.4, 0.4],
    [0.0, 0.0],
    [0.04, 0.4],
    [1.0, 2.0],
    [1.0, 1.0],
    rho_default(),
    16,
    Some(1.0),
    VarianceBoundary::Reflect,
    Deterministic::new(5),
  );
  let Heston2DPaths { x1, v1, x2, v2, .. } = model.sample();
  assert!(x1.iter().chain(v1.iter()).all(|value| value.is_finite()));
  assert!(x2.iter().chain(v2.iter()).all(|value| value.is_finite()));
  assert!(v1.iter().all(|x| *x >= 0.0));
  assert!(v2.iter().all(|x| *x >= 0.0));
}

#[test]
fn accepts_matlab_feller_violation_under_absorption() {
  let model = Heston2D::<f64, _>::new(
    [0.0, 0.0],
    [0.4, 0.4],
    [0.0, 0.0],
    [0.04, 0.4],
    [1.0, 2.0],
    [1.0, 1.0],
    rho_default(),
    16,
    Some(1.0),
    VarianceBoundary::Absorption,
    Deterministic::new(5),
  );
  let Heston2DPaths { x1, v1, x2, v2, .. } = model.sample();
  assert!(x1.iter().chain(v1.iter()).all(|value| value.is_finite()));
  assert!(x2.iter().chain(v2.iter()).all(|value| value.is_finite()));
  assert!(v1.iter().all(|x| *x >= 0.0));
  assert!(v2.iter().all(|x| *x >= 0.0));
}

/// FSDA's `Heston2D.m` requires both initial variances to be positive.
#[test]
#[should_panic(expected = "v0[0] must satisfy `v0[i] > T::zero()`, got v0[0] = 0.0")]
fn rejects_zero_initial_variance_like_matlab() {
  let _ = Heston2D::<f64, _>::new(
    [0.0, 0.0],
    [0.0, 0.4],
    [0.0, 0.0],
    [0.4, 0.4],
    [2.0, 2.0],
    [1.0, 1.0],
    rho_default(),
    16,
    Some(1.0),
    VarianceBoundary::Absorption,
    Deterministic::new(11),
  );
}

#[test]
fn reused_paths_recover_the_four_driver_covariance() {
  let rho = [0.15, -0.3, 0.1, 0.25, -0.2, 0.4];
  let mut model = ValidInputs {
    v0: [1.0; 2],
    theta: [1.0; 2],
    sigma: [0.1; 2],
    rho,
    ..ValidInputs::default()
  }
  .build();
  model.n = 2;
  let mut sampler = model.sampler();
  let mut path = sampler.sample();
  let draws = 32_768;
  let mut sums = [0.0; 4];
  let mut products = [[0.0; 4]; 4];
  for _ in 0..draws {
    sampler.sample_into(&mut path);
    // Unit variance and a single unit step expose each standardised driver.
    let z = [
      (path.v1[1] - 1.0) / 0.1,
      (path.v2[1] - 1.0) / 0.1,
      path.x1[1] + 0.5,
      path.x2[1] + 0.5,
    ];
    for i in 0..4 {
      sums[i] += z[i];
      for j in i..4 {
        products[i][j] += z[i] * z[j];
      }
    }
  }
  let n = f64::from(draws);
  let mut off_diagonal = rho.into_iter();
  for i in 0..4 {
    for j in i..4 {
      let target = if i == j {
        1.0
      } else {
        off_diagonal.next().unwrap()
      };
      let cov = (products[i][j] - sums[i] * sums[j] / n) / (n - 1.0);
      let se = ((1.0 + target * target) / (n - 1.0)).sqrt();
      assert!(
        (cov - target).abs() < 6.0 * se,
        "cov[{i},{j}] = {cov}, expected {target}"
      );
    }
  }
}
