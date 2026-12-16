//! Bermudan options by Longstaff–Schwartz Monte Carlo, exercisable on a finite set of dates in
//! `[0, T]`:
//!
//! $$
//! V_0 = \sup_{\tau \in \mathcal T} E^{\mathbb Q}\\!\big\[e^{-r\tau} h(S_\tau)\big\],
//! \qquad \mathcal T = \\{t_{e_1}, \ldots, t_{e_K}\\}
//! $$
//!
//! Reference: Longstaff & Schwartz (2001), Rev. Financ. Stud. 14, 113–147, DOI 10.1093/rfs/14.1.113
//! Reference: Glasserman (2004), Monte Carlo Methods in Financial Engineering, §8
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView2;
use ndarray::parallel::prelude::*;
use ndarray::s;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::linalg::LeastSquares;
use stochastic_rs_stochastic::diffusion::gbm_log::GbmLog;
use stochastic_rs_stochastic::mc::McEstimate;
use stochastic_rs_stochastic::params::Drift;

use crate::pricing::mc_stats::std_err_from_sums;
use crate::traits::ProcessExt;

/// Bermudan pricer on a `(n_paths, n_steps + 1)` path matrix (column 0 the initial price),
/// exercised at the strictly increasing columns `exercise_steps`, typically ending at `n_steps`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BermudanLsmPricer {
  r: f64,
  tau: f64,
  n_basis: usize,
}

impl BermudanLsmPricer {
  /// Panics unless `r` is finite, `tau` finite and `> 0`, and `n_basis >= 2` (the constant and at
  /// least one power of the spot).
  pub fn new(r: f64, tau: f64, n_basis: usize) -> Self {
    assert!(
      r.is_finite(),
      "r must satisfy `r.is_finite()`, got r = {r:?}"
    );
    assert!(
      tau.is_finite() && tau > 0.0,
      "tau must satisfy `tau.is_finite() && tau > 0.0`, got tau = {tau:?}"
    );
    assert!(
      n_basis >= 2,
      "n_basis must satisfy `n_basis >= 2`, got n_basis = {n_basis:?}"
    );
    Self { r, tau, n_basis }
  }

  checked_inputs! {
    /// Risk-free rate (constant).
    r: f64 => with_r,
    /// Total maturity in years.
    tau: f64 => with_tau,
    /// Number of polynomial basis functions for the regression.
    n_basis: usize => with_n_basis,
  }

  /// Price a Bermudan option. `exercise_steps` lists the *column indices*
  /// in `paths` at which the holder may exercise.
  pub fn price<F>(
    &self,
    paths: ArrayView2<f64>,
    exercise_steps: &[usize],
    payoff: F,
  ) -> McEstimate<f64>
  where
    F: Fn(f64) -> f64,
  {
    assert!(!exercise_steps.is_empty(), "no exercise dates");
    let n_paths = paths.nrows();
    let n_steps = paths.ncols() - 1;
    assert!(
      exercise_steps.iter().all(|&s| s <= n_steps),
      "exercise step out of range"
    );
    let dt = self.tau / n_steps as f64;
    let disc_step = (-self.r * dt).exp();

    let last_idx = *exercise_steps.last().unwrap();
    let mut cf = Array1::<f64>::zeros(n_paths);
    let mut cf_time: Vec<usize> = vec![last_idx; n_paths];

    // Initial cash flow is the payoff at the latest exercise date
    for i in 0..n_paths {
      cf[i] = payoff(paths[[i, last_idx]]);
    }

    let mut itm = Vec::new();
    let mut response = Array1::zeros(0);
    let mut basis = Array2::zeros((0, 0));
    for &step in exercise_steps.iter().rev().skip(1) {
      itm.clear();
      for i in 0..n_paths {
        if payoff(paths[[i, step]]) > 0.0 {
          itm.push(i);
        }
      }
      if itm.len() <= self.n_basis {
        continue;
      }

      let n_itm = itm.len();
      if n_itm > response.len() {
        let capacity = n_itm.max(2 * response.len()).min(n_paths);
        response = Array1::zeros(capacity);
        basis = Array2::zeros((capacity, self.n_basis));
      }
      for (row, &idx) in itm.iter().enumerate() {
        let steps_to_cf = cf_time[idx] - step;
        let disc_factor = disc_step.powi(steps_to_cf as i32);
        response[row] = cf[idx] * disc_factor;
        let spot = paths[[idx, step]];
        for j in 0..self.n_basis {
          basis[[row, j]] = spot.powi(j as i32);
        }
      }

      let mut qr = LeastSquares::new(basis.slice(s![..n_itm, ..]));
      let beta = qr.solve(response.slice(s![..n_itm]));
      for (row, &idx) in itm.iter().enumerate() {
        let continuation = (0..self.n_basis)
          .map(|j| beta[j] * basis[[row, j]])
          .sum::<f64>();
        let exercise_val = payoff(paths[[idx, step]]);
        if exercise_val > continuation {
          cf[idx] = exercise_val;
          cf_time[idx] = step;
        }
      }
    }

    let mut total = 0.0;
    let mut total_sq = 0.0;
    for i in 0..n_paths {
      let disc = disc_step.powi(cf_time[i] as i32);
      let pv = cf[i] * disc;
      total += pv;
      total_sq += pv * pv;
    }
    McEstimate::new(
      total / n_paths as f64,
      std_err_from_sums(total, total_sq, n_paths),
      n_paths,
    )
  }
}

/// `n_paths` [`GbmLog`] paths as an `(n_paths, n_steps + 1)` matrix, the spot in column `0`, drawn
/// from a child of `seed`, which advances; panics if `n_steps` is zero.
// The GBM's parameters, the grid and the seed.
#[allow(clippy::too_many_arguments)]
pub fn generate_gbm_paths(
  s0: f64,
  r: f64,
  q: f64,
  sigma: f64,
  t: f64,
  n_paths: usize,
  n_steps: usize,
  seed: &impl SeedExt,
) -> Array2<f64> {
  assert!(
    n_steps >= 1,
    "n_steps must satisfy `n_steps >= 1`, got n_steps = {n_steps:?}"
  );
  let b = r - q;
  let process = GbmLog::<f64, _>::new(
    Drift::CostOfCarry(b),
    sigma,
    n_steps + 1,
    s0,
    Some(t),
    seed.derive(),
  );
  let mut paths = Array2::zeros((n_paths, n_steps + 1));
  let mut remaining = paths.as_slice_mut().unwrap();
  let mut chunks = Vec::new();
  for (sampler, len) in process.chunked_samplers(n_paths) {
    let (chunk, rest) = remaining.split_at_mut(len * (n_steps + 1));
    chunks.push((sampler, chunk));
    remaining = rest;
  }
  chunks.into_par_iter().for_each(|(mut sampler, chunk)| {
    for row in chunk.chunks_exact_mut(n_steps + 1) {
      sampler.fill_path(row);
    }
  });
  paths
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::*;

  #[test]
  fn regression_uses_only_active_rows_on_sparse_and_rank_deficient_dates() {
    let paths = Array2::from_shape_fn((12, 5), |(i, step)| match step {
      1 if i < 2 => 10.0,
      2 if i < 5 => 80.0,
      3 => 90.0,
      4 => 95.0,
      _ => 100.0,
    });
    let pricer = BermudanLsmPricer::new(0.0, 1.0, 2);
    let price = pricer.price(paths.view(), &[1, 2, 3, 4], |s| (100.0 - s).max(0.0));
    // Two rows cannot fit the basis. The next two dates have constant spots.
    assert_eq!(price.mean, (5.0 * 20.0 + 7.0 * 10.0) / 12.0);
    assert!(price.std_err.is_finite());
  }

  #[test]
  fn direct_rows_preserve_the_seeded_path_order() {
    for n in [0, 1, 63, 64, 65, 513] {
      let seed = || Deterministic::new(4);
      let process = GbmLog::<f64, _>::new(
        Drift::CostOfCarry(0.05 - 0.01),
        0.2,
        17,
        100.0,
        Some(1.0),
        seed().derive(),
      );
      let want = process.sample_par(n);
      let got = generate_gbm_paths(100.0, 0.05, 0.01, 0.2, 1.0, n, 16, &seed());
      assert_eq!(got.dim(), (n, 17));
      for (row, path) in got.rows().into_iter().zip(&want) {
        assert_eq!(row, path.view());
      }
    }
  }

  /// Bermudan put on the *full* exercise grid (every step) should match an
  /// American LSM and exceed the European put.
  #[test]
  fn bermudan_full_grid_above_european() {
    let s0 = 100.0;
    let k = 100.0;
    let r = 0.05;
    let sigma = 0.20;
    let t = 1.0;
    let n_paths = 20_000;
    let n_steps = 50;

    let seed = Deterministic::new(42);
    let paths = generate_gbm_paths(s0, r, 0.0, sigma, t, n_paths, n_steps, &seed);
    let exercise: Vec<usize> = (1..=n_steps).collect();
    let bermudan = BermudanLsmPricer::new(r, t, 4);
    let payoff = |s: f64| (k - s).max(0.0);
    let berm_price = bermudan.price(paths.view(), &exercise, payoff).mean;

    let mut eu_sum = 0.0;
    for i in 0..n_paths {
      eu_sum += payoff(paths[[i, n_steps]]);
    }
    let eu = eu_sum / n_paths as f64 * (-r * t).exp();

    assert!(
      berm_price >= eu * 0.99,
      "Bermudan ({berm_price}) should be ~>= European ({eu})"
    );
    assert!(berm_price > 0.0 && berm_price < 50.0);
  }

  /// Bermudan price is monotone (modulo MC noise) in the number of
  /// exercise dates.
  #[test]
  fn bermudan_price_monotone_in_exercise_count() {
    let s0 = 100.0;
    let k = 100.0;
    let r = 0.05;
    let sigma = 0.30;
    let t = 1.0;
    let n_paths = 20_000;
    let n_steps = 60;

    let seed = Deterministic::new(11);
    let paths = generate_gbm_paths(s0, r, 0.0, sigma, t, n_paths, n_steps, &seed);
    let bermudan = BermudanLsmPricer::new(r, t, 4);
    let payoff = |s: f64| (k - s).max(0.0);

    let mut prev = f64::NEG_INFINITY;
    for n_exercise in [2usize, 4, 12, 30, 60] {
      let stride = n_steps / n_exercise;
      let exercise: Vec<usize> = (1..=n_exercise).map(|i| i * stride).collect();
      let p = bermudan.price(paths.view(), &exercise, payoff).mean;
      assert!(
        p >= prev - 0.05,
        "n_exercise={n_exercise} gives {p}, prev={prev}"
      );
      prev = p;
    }
  }

  /// Bermudan put with a single exercise = European put (terminal only).
  #[test]
  fn bermudan_single_exercise_equals_european() {
    let s0 = 100.0;
    let k = 105.0;
    let r = 0.05;
    let sigma = 0.20;
    let t = 1.0;
    let n_paths = 50_000;
    let n_steps = 30;

    let seed = Deterministic::new(42);
    let paths = generate_gbm_paths(s0, r, 0.0, sigma, t, n_paths, n_steps, &seed);
    let bermudan = BermudanLsmPricer::new(r, t, 4);
    let payoff = |s: f64| (k - s).max(0.0);
    let berm = bermudan.price(paths.view(), &[n_steps], payoff).mean;

    let mut eu_sum = 0.0;
    for i in 0..n_paths {
      eu_sum += payoff(paths[[i, n_steps]]);
    }
    let eu = eu_sum / n_paths as f64 * (-r * t).exp();
    let diff = (berm - eu).abs();
    assert!(diff < 1e-9, "berm={berm}, eu={eu}");
  }

  #[test]
  #[should_panic(expected = "n_basis must satisfy `n_basis >= 2`, got n_basis = 1")]
  fn a_regression_on_one_basis_function_is_refused() {
    let _ = BermudanLsmPricer::new(0.05, 1.0, 1);
  }

  #[test]
  #[should_panic(expected = "r must satisfy `r.is_finite()`, got r = NaN")]
  fn a_nan_rate_is_refused() {
    let _ = BermudanLsmPricer::new(f64::NAN, 1.0, 3);
  }

  #[test]
  #[should_panic(expected = "r must satisfy `r.is_finite()`, got r = inf")]
  fn an_infinite_rate_is_refused() {
    let _ = BermudanLsmPricer::new(f64::INFINITY, 1.0, 3);
  }

  #[test]
  #[should_panic(expected = "tau must satisfy `tau.is_finite() && tau > 0.0`, got tau = 0.0")]
  fn a_zero_maturity_is_refused() {
    let _ = BermudanLsmPricer::new(0.05, 0.0, 3);
  }

  #[test]
  #[should_panic(expected = "tau must satisfy `tau.is_finite() && tau > 0.0`, got tau = -1.0")]
  fn a_negative_maturity_is_refused() {
    let _ = BermudanLsmPricer::new(0.05, -1.0, 3);
  }

  #[test]
  #[should_panic(expected = "tau must satisfy `tau.is_finite() && tau > 0.0`, got tau = NaN")]
  fn a_nan_maturity_is_refused() {
    let _ = BermudanLsmPricer::new(0.05, f64::NAN, 3);
  }

  #[test]
  #[should_panic(expected = "tau must satisfy `tau.is_finite() && tau > 0.0`, got tau = inf")]
  fn an_infinite_maturity_is_refused() {
    let _ = BermudanLsmPricer::new(0.05, f64::INFINITY, 3);
  }

  #[test]
  #[should_panic(expected = "n_steps must satisfy `n_steps >= 1`, got n_steps = 0")]
  fn a_grid_of_no_steps_is_refused() {
    let _ = generate_gbm_paths(100.0, 0.05, 0.0, 0.2, 1.0, 8, 0, &Unseeded);
  }
}
