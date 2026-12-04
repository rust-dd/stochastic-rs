//! CGMY on a CIR clock: given the variance path the increments are the standard CGMY's over
//! `v Δt`, whatever the number of series terms, so both moments are known in closed form.
//!
//! Reference: Kim (2021), JRFM 14(2), 77, eq. (3), (7)–(9), Algorithm 1, DOI 10.3390/jrfm14020077

use ndarray::Array1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::traits::ProcessExt;
use stochastic_rs_stochastic::volatility::svcgmy::Svcgmy;

use super::common::holds_on_one_of;
use super::common::over_paths;
use super::common::spread_over_paths;

/// Paths per seed: the standard error of a unit variance is near 0.025.
const PATHS: usize = 4_096;

/// Paths per seed at four thousand terms: the series alone, mean −0.318 and spread 0.94, is then
/// eleven standard errors out, past the band's five on each seed.
const LONG_SERIES_PATHS: usize = 1_024;

const SEEDS: [u64; 3] = [2718, 999, 42];

/// A short and a long series: the first two moments may not depend on where the series stops.
const TERMS: [usize; 2] = [8, 256];

/// The clock and the loading every case shares: `κ`, `η`, `ζ`, `ρ`, `v0`, the horizon.
const CLOCK: [f64; 6] = [2.0, 1.0, 1.0, 0.3, 1.0, 1.0];

/// The same clock started at a quarter of its level, so a step ends on another variance than it
/// starts on, on average as well as path by path.
const RISING: [f64; 6] = [2.0, 1.0, 1.0, 0.3, 0.25, 1.0];

fn sample(
  clock: [f64; 6],
  paths: usize,
  alpha: f64,
  n: usize,
  j: usize,
  seed: u64,
) -> Vec<[Array1<f64>; 2]> {
  let [kappa, eta, zeta, rho, v0, t] = clock;
  Svcgmy::<f64, _>::new(
    2.0,
    6.0,
    alpha,
    kappa,
    eta,
    zeta,
    rho,
    n,
    j,
    None,
    v0,
    Some(t),
    Deterministic::new(seed),
  )
  .sample_par(paths)
}

/// `Y_{t_m} / √V̂_m` per path: the jump part `L̂ − ρ (v − v0)` over the root of the clock
/// `Δt Σ_{k<m} v_{t_k}` it has run on, mean 0 and variance 1 given the variance path.
fn standardised(clock: [f64; 6], paths: &[[Array1<f64>; 2]], m: usize) -> Vec<f64> {
  let [.., rho, v0, t] = clock;
  paths
    .iter()
    .map(|[x, v]| {
      let dt = t / (x.len() - 1) as f64;
      let clock = v.iter().take(m).sum::<f64>() * dt;
      (x[m] - rho * (v[m] - v0)) / clock.sqrt()
    })
    .collect()
}

/// Mean 0 and variance 1 of the standardised jump part at grid point `m`, on one of the seeds.
fn standard_given_the_clock(alpha: f64, n: usize, j: usize, m: usize) {
  standard_on(CLOCK, PATHS, alpha, n, j, m);
}

/// [`standard_given_the_clock`] on another clock, with `paths` per seed.
fn standard_on(clock: [f64; 6], paths: usize, alpha: f64, n: usize, j: usize, m: usize) {
  let w = SEEDS.map(|seed| standardised(clock, &sample(clock, paths, alpha, n, j, seed), m));
  let at = format!(
    "α = {alpha}, J = {j}, n = {n}, v0 = {}, point {m}",
    clock[4]
  );
  let means = w.each_ref().map(|w| over_paths(w));
  holds_on_one_of(&means, 0.0, &format!("{at}: mean given the clock"));
  let variances = w.each_ref().map(|w| spread_over_paths(w));
  holds_on_one_of(&variances, 1.0, &format!("{at}: variance given the clock"));
}

/// Above one the dropped terms carry real mean and variance, inside the horizon as at its end,
/// and a rising clock holds them to the variance each step starts on.
#[test]
fn the_time_changed_cgmy_is_standard_given_its_clock_above_one() {
  for j in TERMS {
    standard_given_the_clock(1.5, 9, j, 8);
    standard_given_the_clock(1.5, 9, j, 2);
  }
  standard_given_the_clock(1.8, 9, 256, 8);
  standard_on(RISING, PATHS, 1.5, 3, 8, 2);
}

/// A long series does not reach them either: at `α = 1.5` four thousand terms alone have mean
/// −0.31 and variance 0.89.
#[test]
fn four_thousand_terms_still_need_the_remainder_above_one() {
  standard_on(CLOCK, LONG_SERIES_PATHS, 1.5, 3, 4000, 2);
}

/// Below one a short series is as far off; `α = 1` is the limit of Kim's `b_m`, not `0/0`.
#[test]
fn the_time_changed_cgmy_is_standard_given_its_clock_at_and_below_one() {
  for alpha in [0.5, 0.9, 1.0] {
    for j in TERMS {
      standard_given_the_clock(alpha, 9, j, 8);
    }
  }
  standard_given_the_clock(0.5, 9, 8, 2);
}

/// Unconditionally `E L̂_T = ρ (E v_T − v0)` and `Var L̂_T = E V̂ + ρ² Var v_T`, by the CIR
/// moments: the jump part is centred given the clock, so it is uncorrelated with `v_T`.
#[test]
fn the_time_changed_cgmy_has_its_unconditional_moments() {
  let [kappa, eta, zeta, rho, v0, t] = CLOCK;
  let n = 9;
  let dt = t / (n - 1) as f64;
  let decay = (-kappa * t).exp();
  let mean_v = eta + (v0 - eta) * decay;
  let var_v = v0 * zeta * zeta * (decay - decay * decay) / kappa
    + eta * zeta * zeta * (1.0 - decay).powi(2) / (2.0 * kappa);
  let clock = eta * t + (v0 - eta) * dt * (1.0 - decay) / (1.0 - (-kappa * dt).exp());
  for alpha in [1.5, 0.5] {
    for j in TERMS {
      let x = SEEDS.map(|seed| {
        sample(CLOCK, PATHS, alpha, n, j, seed)
          .iter()
          .map(|[x, _]| x[n - 1])
          .collect::<Vec<_>>()
      });
      let at = format!("α = {alpha}, J = {j}");
      let means = x.each_ref().map(|x| over_paths(x));
      holds_on_one_of(&means, rho * (mean_v - v0), &format!("{at}: mean of L̂_T"));
      let variances = x.each_ref().map(|x| spread_over_paths(x));
      holds_on_one_of(
        &variances,
        clock + rho * rho * var_v,
        &format!("{at}: variance of L̂_T"),
      );
    }
  }
}
