use ndarray::Array1;
use ndarray::Array2;
use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;

use super::NoiseModel;
use super::Sde;
use super::SdeMethod;

/// Geometric Brownian motion `dS = μS dt + σS dW` has analytical mean
/// `E[S_T] = S_0 · exp(μ·T)`. Each method should hit it within MC tolerance.
fn gbm_sde()
-> Sde<f64, impl Fn(&Array1<f64>, f64) -> Array1<f64>, impl Fn(&Array1<f64>, f64) -> Array2<f64>> {
  let mu = 0.05;
  let sigma = 0.20;
  Sde::new(
    move |x: &Array1<f64>, _t: f64| array![mu * x[0]],
    move |x: &Array1<f64>, _t: f64| Array2::from_elem((1, 1), sigma * x[0]),
    NoiseModel::Gaussian,
    None,
  )
}

fn final_mean(paths: &ndarray::Array3<f64>) -> f64 {
  let n_paths = paths.shape()[0];
  let last = paths.shape()[1] - 1;
  let sum: f64 = (0..n_paths).map(|p| paths[[p, last, 0]]).sum();
  sum / n_paths as f64
}

#[test]
fn euler_gbm_recovers_analytical_mean() {
  let sde = gbm_sde();
  let s0 = array![100.0_f64];
  let t = 1.0_f64;
  let steps = 1000;
  let paths = sde.solve(
    &s0,
    0.0,
    t,
    steps,
    4_000,
    SdeMethod::Euler,
    &Deterministic::new(0x5DE_F00D),
  );

  let analytic = 100.0_f64 * (0.05_f64 * t).exp();
  let m = final_mean(&paths);
  let rel_err = (m - analytic).abs() / analytic;
  assert!(rel_err < 0.02, "Euler relative error {rel_err}");
}

#[test]
fn milstein_gbm_recovers_analytical_mean() {
  let sde = gbm_sde();
  let s0 = array![100.0_f64];
  let t = 1.0_f64;
  let steps = 1000;
  let paths = sde.solve(
    &s0,
    0.0,
    t,
    steps,
    4_000,
    SdeMethod::Milstein,
    &Deterministic::new(0xC0FFEE),
  );

  let analytic = 100.0_f64 * (0.05_f64 * t).exp();
  let m = final_mean(&paths);
  let rel_err = (m - analytic).abs() / analytic;
  assert!(rel_err < 0.02, "Milstein relative error {rel_err}");
}

#[test]
fn srk2_and_srk4_produce_finite_paths() {
  let sde = gbm_sde();
  let s0 = array![100.0_f64];
  let seed = Deterministic::new(0xBADCAFE);
  for method in [SdeMethod::SRK2, SdeMethod::SRK4] {
    let paths = sde.solve(&s0, 0.0, 0.5, 500, 200, method, &seed);
    assert!(paths.iter().all(|v| v.is_finite()));
    for p in 0..paths.shape()[0] {
      assert!((paths[[p, 0, 0]] - 100.0).abs() < 1e-12);
    }
  }
}

/// Pure drift (σ ≡ 0) makes the SDE an ODE: Euler tracks `dx/dt = -k·x` to first order and
/// brackets the analytical `e^{-k·T}` decay.
#[test]
fn pure_drift_decay_tracks_exponential() {
  let k = 1.0;
  let sde = Sde::new(
    move |x: &Array1<f64>, _t: f64| array![-k * x[0]],
    |_x: &Array1<f64>, _t: f64| Array2::<f64>::zeros((1, 1)),
    NoiseModel::Gaussian,
    None,
  );
  let s0 = array![1.0_f64];
  let t = 1.0_f64;
  let steps = 1000;
  let paths = sde.solve(
    &s0,
    0.0,
    t,
    steps,
    1,
    SdeMethod::Euler,
    &Deterministic::new(0xDEC0DE),
  );

  let last = paths.shape()[1] - 1;
  let computed = paths[[0, last, 0]];
  let analytic = (-k * t).exp();
  assert!(
    (computed - analytic).abs() < 5e-3,
    "Euler decay {computed} vs analytic {analytic}"
  );
}

/// Initial condition copied to row 0 across all paths and methods.
#[test]
fn initial_condition_preserved() {
  let sde = gbm_sde();
  let s0 = array![100.0_f64];
  let paths = sde.solve(
    &s0,
    0.0,
    0.1,
    100,
    5,
    SdeMethod::Euler,
    &Deterministic::new(7),
  );
  for p in 0..5 {
    assert_eq!(paths[[p, 0, 0]], 100.0);
  }
}

#[test]
fn a_seeded_solve_is_a_function_of_the_seed() {
  let sde = gbm_sde();
  let s0 = array![100.0_f64];
  let solve = |seed: &Deterministic| sde.solve(&s0, 0.0, 0.5, 50, 8, SdeMethod::Euler, seed);
  assert_eq!(
    solve(&Deterministic::new(42)),
    solve(&Deterministic::new(42))
  );
  assert_ne!(
    solve(&Deterministic::new(42)),
    solve(&Deterministic::new(43))
  );
  let fresh = || sde.solve(&s0, 0.0, 0.5, 50, 8, SdeMethod::Euler, &Unseeded);
  assert_ne!(fresh(), fresh());
}

#[test]
fn a_seeded_fractional_solve_is_a_function_of_the_seed() {
  let sde = Sde::new(
    |x: &Array1<f64>, _t: f64| array![-x[0]],
    |_x: &Array1<f64>, _t: f64| Array2::from_elem((1, 1), 0.3),
    NoiseModel::Fractional,
    Some(array![0.7]),
  );
  let s0 = array![1.0_f64];
  let solve = |seed: &Deterministic| sde.solve(&s0, 0.0, 1.0, 64, 4, SdeMethod::Euler, seed);
  assert_eq!(
    solve(&Deterministic::new(42)),
    solve(&Deterministic::new(42))
  );
  assert_ne!(
    solve(&Deterministic::new(42)),
    solve(&Deterministic::new(43))
  );
}

/// A unit drift over `[0, 1]` in 64 dyadic steps lands exactly on the end of the interval, for
/// every scheme and both noises.
#[test]
fn steps_plus_one_points_end_exactly_at_t1() {
  for (noise, hursts) in [
    (NoiseModel::Gaussian, None),
    (NoiseModel::Fractional, Some(array![0.7])),
  ] {
    let sde = Sde::new(
      |_x: &Array1<f64>, _t: f64| array![1.0],
      |_x: &Array1<f64>, _t: f64| Array2::<f64>::zeros((1, 1)),
      noise,
      hursts,
    );
    for method in [
      SdeMethod::Euler,
      SdeMethod::Milstein,
      SdeMethod::SRK2,
      SdeMethod::SRK4,
    ] {
      let out = sde.solve(
        &array![0.0],
        0.0,
        1.0,
        64,
        3,
        method,
        &Deterministic::new(1),
      );
      assert_eq!(out.shape(), [3, 65, 1]);
      assert_eq!(out[[0, 64, 0]], 1.0);
    }
  }
}

#[test]
fn srk_strong_error_decreases_on_coupled_ou_paths() {
  use ndarray::Array3;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  let sde = Sde::new(
    |x: &Array1<f64>, _| array![-x[0]],
    |_, _| array![[1.0]],
    NoiseModel::Gaussian,
    None,
  );
  let x0 = array![1.0];
  let paths = 256;
  let error = |steps, rk4| {
    let dt = 1.0 / steps as f64;
    let seed = || Deterministic::new(73);
    let law = SimdNormal::new(0.0, 1.0);
    let mut normal = law.seeded(&seed());
    let mut bridge = law.seeded(&Deterministic::new(123));
    let mut incs = Array3::zeros((paths, steps, 1));
    let method = || {
      if rk4 {
        SdeMethod::SRK4
      } else {
        SdeMethod::SRK2
      }
    };
    let gaussian = sde.solve(&x0, 0.0, 1.0, steps, paths, method(), &seed());
    // Conditional on ΔW, the OU innovation has coefficient (1−exp(−dt))/dt and
    // independent residual variance (1−exp(−2dt))/2 − dt·coefficient².
    let decay = (-dt).exp();
    let weight = (1.0 - decay) / dt;
    let residual = ((1.0 - decay * decay) * 0.5 - dt * weight * weight).sqrt();
    let mut mse = 0.0;
    for p in 0..paths {
      let mut exact = x0[0];
      for i in 0..steps {
        let mut z = [0.0];
        normal.fill_slice(&mut z);
        let dw = z[0] * dt.sqrt();
        incs[[p, i, 0]] = dw;
        exact = decay * exact + weight * dw + residual * bridge.sample();
      }
      mse += (gaussian[[p, steps, 0]] - exact).powi(2);
    }
    let mut chunks = incs.outer_iter();
    let supplied = sde.integrate(&x0, 0.0, dt, steps, paths, &method(), |mut path| {
      path.assign(&chunks.next().unwrap())
    });
    assert_eq!(gaussian, supplied);
    (mse / paths as f64).sqrt()
  };
  for rk4 in [false, true] {
    let coarse = error(8, rk4);
    let fine = error(32, rk4);
    assert!(fine < coarse * 0.4, "coarse {coarse}, fine {fine}");
  }
}

#[test]
fn supplied_increments_follow_gaussian_path_step_and_component_order() {
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  let sde = Sde::new(
    |x: &Array1<f64>, t| array![x[1] - t, -0.5 * x[0]],
    |x, t| array![[0.3 + t, x[0]], [x[1], 0.1]],
    NoiseModel::Gaussian,
    None,
  );
  let x0 = array![0.4, -0.7];
  let seed = || Deterministic::new(73);
  let (paths, steps) = (3, 5);
  let dt = 1.0 / steps as f64;
  let mut normal = SimdNormal::new(0.0, 1.0).seeded(&seed());
  let mut incs = vec![0.0; paths * steps * x0.len()];
  for row in incs.chunks_exact_mut(x0.len()) {
    normal.fill_slice(row);
    for draw in row {
      *draw *= dt.sqrt();
    }
  }
  for method in [
    SdeMethod::Euler,
    SdeMethod::Milstein,
    SdeMethod::SRK2,
    SdeMethod::SRK4,
  ] {
    let mut chunks = incs.chunks_exact(steps * x0.len());
    let supplied = sde.integrate(&x0, 0.0, dt, steps, paths, &method, |mut path| {
      path
        .as_slice_mut()
        .unwrap()
        .copy_from_slice(chunks.next().unwrap())
    });
    let generated = sde.solve(&x0, 0.0, 1.0, steps, paths, method, &seed());
    assert_eq!(generated, supplied);
  }
}

#[test]
#[should_panic(expected = "hursts")]
fn fractional_noise_requires_parameters() {
  let sde = Sde::new(
    |_, _| array![0.],
    |_, _| array![[1.]],
    NoiseModel::Fractional,
    None,
  );
  sde.solve(
    &array![0.],
    0.,
    1.,
    8,
    4,
    SdeMethod::Euler,
    &Deterministic::new(17),
  );
}

#[test]
fn multiplicative_noise_has_no_extra_ito_drift() {
  let sde = Sde::new(
    |_, _| array![0.],
    |x: &Array1<f64>, _| array![[x[0]]],
    NoiseModel::Gaussian,
    None,
  );
  for method in [SdeMethod::SRK2, SdeMethod::SRK4] {
    let paths = sde.solve(
      &array![1.],
      0.,
      1.,
      16,
      4096,
      method,
      &Deterministic::new(42),
    );
    // The exact terminal variance is e - 1. Six standard errors leave room for discretisation.
    assert!((final_mean(&paths) - 1.).abs() < 6. * ((std::f64::consts::E - 1.) / 4096.).sqrt());
  }
}

#[test]
fn invalid_hursts_do_not_consume_a_seed() {
  use stochastic_rs_core::simd_rng::SeedExt;
  for h in [
    array![0.4],
    array![0.4, 0.5, 0.6],
    array![0.4, f64::NAN],
    array![0.5, 1.1],
  ] {
    let seed = Deterministic::new(73);
    let sde = Sde::new(
      |x, _| x.clone(),
      |_, _| Array2::eye(2),
      NoiseModel::Fractional,
      Some(h),
    );
    assert!(
      std::panic::catch_unwind(|| sde.solve(
        &array![0., 0.],
        0.,
        1.,
        8,
        4,
        SdeMethod::Euler,
        &seed
      ))
      .is_err()
    );
    assert_eq!(seed.next_seed(), Deterministic::new(73).next_seed());
  }
}

#[test]
fn fractional_paths_preserve_independent_column_streams() {
  use super::{Fgn, ProcessExt};
  use stochastic_rs_core::simd_rng::SeedExt;
  let seed = Deterministic::new(7);
  let h = array![0.3, 0.8];
  let fgns = h.mapv(|v| Fgn::new(v, 8, Some(1.), seed.derive()));
  let sde = Sde::new(
    |_, _| array![0., 0.],
    |_, _| Array2::eye(2),
    NoiseModel::Fractional,
    Some(h),
  );
  let paths = sde.solve(
    &array![0., 0.],
    0.,
    1.,
    8,
    3,
    SdeMethod::Euler,
    &Deterministic::new(7),
  );
  for path in paths.outer_iter() {
    for (column, fgn) in fgns.iter().enumerate() {
      let mut sum = 0.0;
      for (t, draw) in fgn.sample().iter().enumerate() {
        sum += draw;
        assert_eq!(path[[t + 1, column]], sum);
      }
    }
  }
}

#[cfg(metal_backend)]
#[test]
#[should_panic(expected = "probe the device handle")]
fn fractional_solver_preserves_a_non_default_device_handle() {
  let sde = Sde::new(
    |_, _| array![0.0f32],
    |_, _| array![[1.0]],
    NoiseModel::Fractional,
    Some(array![0.6]),
  )
  .with_backend(crate::device::Metal::new(usize::MAX));
  sde.solve(
    &array![0.0],
    0.,
    1.,
    8,
    1,
    SdeMethod::Euler,
    &Deterministic::new(42),
  );
}
