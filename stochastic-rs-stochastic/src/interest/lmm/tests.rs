use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::*;

fn flat_tenor(m: usize, dt: f64) -> Array1<f64> {
  Array1::from_iter((0..=m).map(|i| i as f64 * dt))
}

fn check_drift<T: FloatExt>(correlated: bool) {
  let f = T::from_f64_fast;
  let m = 5;
  let mut model = Lmm::new(
    Array1::from_iter([0.0, 0.125, 0.4, 0.5, 0.875, 1.0].map(f)),
    Array1::from_iter([0.05, 0.04, 0.06, 0.035, 0.025].map(f)),
    Array1::from_iter([0.21, 0.35, 0.0, 0.18, 0.24].map(f)),
    17,
    None,
    Deterministic::new(73),
  );
  if correlated {
    let mut rho = Array2::from_elem((m, m), f(0.45));
    rho.diag_mut().fill(T::one());
    model = model.with_correlation(rho);
  }
  let seed = model.seed.clone().derive();
  let mut sampler = model.sampler();
  let mut path = Array2::from_elem((m, model.n), T::nan());
  let dt = model.dt();
  for _ in 0..3 {
    sampler.sample_into(&mut path);
    let eps = SimdNormal::<T>::new(T::zero(), T::one())
      .seeded(&seed)
      .sample_matrix(m, model.n - 1);
    let z = model
      .chol
      .as_ref()
      .map_or_else(|| eps.clone(), |l| l.dot(&eps));
    assert_eq!(path.column(0), model.l0);
    for k in 0..model.n - 1 {
      let t = T::from_usize_(k) * dt;
      for i in 0..m {
        let rate = path[(i, k)];
        let sigma = model.sigma[i];
        if model.tenor[i] <= t || sigma == T::zero() {
          assert_eq!(path[(i, k + 1)], rate);
          continue;
        }
        let mut drift = T::zero();
        for j in 0..=i {
          if model.tenor[j] <= t {
            continue;
          }
          let rho = match &model.chol {
            Some(l) => (0..=j).map(|p| l[(i, p)] * l[(j, p)]).sum::<T>(),
            None if i == j => T::one(),
            None => T::zero(),
          };
          let d = model.tenor[j + 1] - model.tenor[j];
          let prev = path[(j, k)];
          drift += d * rho * model.sigma[j] * prev / (T::one() + d * prev);
        }
        let inc = (sigma * drift - f(0.5) * sigma * sigma) * dt + sigma * dt.sqrt() * z[(i, k)];
        let want = rate * inc.exp();
        assert!((path[(i, k + 1)] - want).abs() <= f(4.0) * T::machine_epsilon() * want);
      }
    }
  }
}

#[test]
fn repeated_paths_follow_the_spot_drift_until_reset() {
  for correlated in [false, true] {
    check_drift::<f32>(correlated);
    check_drift::<f64>(correlated);
  }
}

#[test]
fn shared_grid_preserves_chunk_order_and_the_next_seed() {
  let model = steep_correlated(0.3, 73);
  let reference = model.clone();
  let paths = model.sample_par(65);
  let mut expected = Vec::new();
  for len in crate::traits::process::chunk_lens(65, crate::traits::process::chunk_count(65)) {
    let mut sampler = reference.sampler();
    expected.extend((0..len).map(|_| sampler.sample()));
  }
  assert_eq!(paths, expected);
  assert_eq!(model.sample(), reference.sample());
}

#[test]
fn lmm_sample_runs_independent_factors() {
  let m = 4;
  let tenor = flat_tenor(m, 0.5); // T_0=0, T_1=0.5, ..., T_4=2.0
  let l0 = Array1::from(vec![0.03, 0.035, 0.04, 0.045]);
  let sigma = Array1::from(vec![0.20, 0.20, 0.20, 0.20]);
  let lmm: Lmm<f64, Deterministic> =
    Lmm::new(tenor, l0, sigma, 100, Some(2.0), Deterministic::new(42));
  let path = lmm.sample();
  assert_eq!(path.shape(), &[m, 100]);
  // Initial column matches l0.
  for n in 0..m {
    assert!(path[(n, 0)] > 0.0);
  }
  // All values must remain positive (log-Euler preserves positivity).
  for v in path.iter() {
    assert!(*v > 0.0, "LMM forward went non-positive");
  }
}

#[test]
fn lmm_correlated_factors_run() {
  let m = 3;
  let tenor = flat_tenor(m, 1.0);
  let l0 = Array1::from(vec![0.04, 0.045, 0.05]);
  let sigma = Array1::from(vec![0.25, 0.20, 0.18]);
  // Constant 0.6 off-diagonal correlation.
  let mut rho = Array2::<f64>::eye(m);
  for i in 0..m {
    for j in 0..m {
      if i != j {
        rho[(i, j)] = 0.6;
      }
    }
  }
  let lmm: Lmm<f64, Deterministic> =
    Lmm::new(tenor, l0, sigma, 50, Some(3.0), Deterministic::new(123)).with_correlation(rho);
  let path = lmm.sample();
  assert_eq!(path.shape(), &[m, 50]);
  for v in path.iter() {
    assert!(*v > 0.0);
  }
}

#[test]
fn lmm_seeded_is_deterministic() {
  let tenor = flat_tenor(2, 0.5);
  let l0 = Array1::from(vec![0.03, 0.035]);
  let sigma = Array1::from(vec![0.2, 0.2]);
  let a: Lmm<f64, Deterministic> = Lmm::new(
    tenor.clone(),
    l0.clone(),
    sigma.clone(),
    30,
    Some(1.0),
    Deterministic::new(7),
  );
  let b: Lmm<f64, Deterministic> = Lmm::new(tenor, l0, sigma, 30, Some(1.0), Deterministic::new(7));
  let pa = a.sample();
  let pb = b.sample();
  for (x, y) in pa.iter().zip(pb.iter()) {
    assert_eq!(x, y, "seeded LMM not reproducible");
  }
}

fn three_libors() -> Lmm<f64> {
  Lmm::new(
    ndarray::array![0.0, 0.5, 1.0, 1.5],
    ndarray::array![0.03, 0.03, 0.03],
    ndarray::array![0.2, 0.2, 0.2],
    16,
    Some(1.0),
    Unseeded,
  )
}

#[test]
#[should_panic(
  expected = "rho[(0, 0)] must satisfy `(rho[(i, i)] - T::one()).abs() <= tol`, got rho[(0, 0)] = 4.0"
)]
fn a_covariance_matrix_is_refused_as_a_correlation() {
  let _ = three_libors().with_correlation(Array2::<f64>::eye(3) * 4.0);
}

#[test]
#[should_panic(
  expected = "rho[(1, 0)] must satisfy `(rho[(i, j)] - rho[(j, i)]).abs() <= tol`, got rho[(1, 0)] = 0.2, rho[(0, 1)] = 0.6"
)]
fn an_asymmetric_matrix_is_refused_as_a_correlation() {
  let rho = ndarray::array![[1.0, 0.6, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]];
  let _ = three_libors().with_correlation(rho);
}

#[test]
#[should_panic(
  expected = "rho[(0, 1)] must satisfy `rho[(i, j)].is_finite()`, got rho[(0, 1)] = NaN"
)]
fn a_nan_correlation_is_refused_by_name() {
  let rho = ndarray::array![[1.0, f64::NAN, 0.0], [f64::NAN, 1.0, 0.0], [0.0, 0.0, 1.0]];
  let _ = three_libors().with_correlation(rho);
}

#[test]
#[should_panic(
  expected = "rho must satisfy `every Cholesky pivot of rho > T::zero()`, got pivot 2 = -1.3"
)]
fn an_indefinite_matrix_is_refused_as_a_correlation() {
  let rho = ndarray::array![[1.0, 0.5, -1.0], [0.5, 1.0, 0.5], [-1.0, 0.5, 1.0]];
  let _ = three_libors().with_correlation(rho);
}

#[test]
fn a_correlation_is_factored_into_its_lower_cholesky() {
  let rho = ndarray::array![[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]];
  let l = three_libors()
    .with_correlation(rho.clone())
    .chol
    .expect("set");
  let recon = l.dot(&l.t());
  assert!((&recon - &rho).iter().all(|d| d.abs() < 1e-12));
}

/// Four annual forwards at 30 %, 40 % volatility and a flat 0.9 correlation, `T_0 = 0`: the
/// levels at which a reset forward left in the drift shows.
fn steep_correlated(l_reset: f64, seed: u64) -> Lmm<f64, Deterministic> {
  let mut rho = Array2::<f64>::from_elem((4, 4), 0.9);
  rho.diag_mut().fill(1.0);
  Lmm::new(
    flat_tenor(4, 1.0),
    ndarray::array![l_reset, 0.3, 0.3, 0.3],
    ndarray::array![0.4, 0.4, 0.4, 0.4],
    257,
    None,
    Deterministic::new(seed),
  )
  .with_correlation(rho)
}

/// Glasserman & Zhao (2000) eq. (8) sums the spot drift from `η(t)`: `L_0`, reset at `T_0 = 0`,
/// is in no live forward's drift, so its level cannot reach their paths.
#[test]
fn a_reset_forward_is_in_no_live_forwards_drift() {
  let (low, high) = (
    steep_correlated(0.05, 7).sample(),
    steep_correlated(0.6, 7).sample(),
  );
  assert_eq!(low.slice(s![1.., ..]), high.slice(s![1.., ..]));
}

/// Glasserman & Zhao (2000) eq. (10) with `ζ = 1`: under the spot measure the product of the
/// realised one-period discount factors has mean `B_n(0)`.
#[test]
fn deflated_bonds_are_martingales_under_correlated_factors() {
  const PATHS: usize = 20_000;
  let paths = steep_correlated(0.3, 11).sample_par(PATHS);
  let last = paths[0].ncols() - 1;
  for n in 2..=4 {
    let mean = paths
      .iter()
      .map(|p| (0..n).map(|j| 1.0 / (1.0 + p[(j, last)])).product::<f64>())
      .sum::<f64>()
      / PATHS as f64;
    let bond = 1.3_f64.powi(-(n as i32));
    assert!(
      (mean / bond - 1.0).abs() < 0.005,
      "B_{n}(0) = {bond}, simulated {mean}"
    );
  }
}

#[test]
#[should_panic(expected = "sigma[1] must satisfy `sigma[i].is_finite()`, got sigma[1] = inf")]
fn lmm_sample_rechecks_non_finite_entries() {
  let mut lmm = three_libors();
  lmm.sigma[1] = f64::INFINITY;
  let _ = lmm.sample();
}
