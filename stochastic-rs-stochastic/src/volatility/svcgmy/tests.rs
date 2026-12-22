use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::exp::SimdExp;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::uniform::SimdUniform;

use super::device::arrival_cut;
use super::device::drawn_terms;
use super::remainder::SERIES_BOUNDS;
use super::remainder::SERIES_TERMS;
use super::remainder::centring;
use super::*;
use crate::euler::EulerSpec;
use crate::euler::EulerSystem;
use crate::euler::VolatilitySpec;
use crate::euler::families::Family;
use crate::euler::families::host_series;
use crate::euler::families::host_step;
use crate::jump::series_remainder::SeriesRemainder;

fn model<T: FloatExt>(kappa: f64, eta: f64, n: usize) -> Svcgmy<T, Deterministic> {
  let f = T::from_f64_fast;
  Svcgmy::new(
    f(3.0),
    f(2.0),
    f(0.7),
    f(kappa),
    f(eta),
    f(0.3),
    f(-0.3),
    n,
    32,
    None,
    f(0.04),
    Some(T::one()),
    Deterministic::new(5),
  )
}

#[test]
fn a_small_clock_rate_stays_finite_in_single_precision() {
  let [x, v] = model::<f32>(1e-3, 0.04, 200_001).sample();
  assert!(
    x.iter().chain(v.iter()).all(|a| a.is_finite()),
    "kappa·dt = 5e-9 rounds 1 − e^{{-kappa·dt}} to 0 in f32"
  );
}

#[test]
fn a_zero_long_run_variance_is_the_zero_degree_clock() {
  let [x, v] = model::<f64>(1.0, 0.0, 65).sample();
  assert!(x.iter().chain(v.iter()).all(|a| a.is_finite()));
  assert!(v.iter().all(|a| *a >= 0.0));
}

/// `b_m` per unit variance at `α = 1` is the limit `ln(λ₊/λ₋) / (λ₊^{-1} + λ₋^{-1})`, and next
/// to it the quotient Kim writes.
#[test]
fn the_compensator_passes_through_alpha_one() {
  let at = |alpha: f64| {
    Svcgmy::<f64, _>::new(
      2.0,
      6.0,
      alpha,
      2.0,
      1.0,
      1.0,
      0.0,
      3,
      4,
      None,
      1.0,
      None,
      Deterministic::new(1),
    )
    .compensator()
  };
  let limit = (2.0_f64 / 6.0).ln() / (0.5 + 1.0 / 6.0);
  assert!((at(1.0) - limit).abs() < 1e-15, "{} vs {limit}", at(1.0));
  for alpha in [0.4_f64, 1.0 + 1e-7, 1.6] {
    let quotient = -(2.0_f64.powf(alpha - 1.0) - 6.0_f64.powf(alpha - 1.0))
      / ((1.0 - alpha) * (2.0_f64.powf(alpha - 2.0) + 6.0_f64.powf(alpha - 2.0)));
    assert!(
      (at(alpha) - quotient).abs() < 1e-8 * quotient.abs(),
      "α = {alpha}: {} vs {quotient}",
      at(alpha)
    );
  }
}

/// `P(Γ_{J+1} ≤ g) = P(Poisson(g) > J)` at the device's level, from the Poisson masses.
fn missed_term(terms: usize) -> f64 {
  let g = arrival_cut(terms);
  let mut mass = (-g).exp();
  let mut tail = 0.0;
  for i in 1..terms + 400 {
    mass *= g / i as f64;
    if i > terms {
      tail += mass;
    }
  }
  tail
}

/// The device's series stops where a path's next arrival is still ahead but once in a million,
/// and a long series keeps most of its terms.
#[test]
fn the_arrival_cut_stays_below_the_next_arrival() {
  for terms in [0, 1, 2, 8, 64, 256, 512] {
    let miss = missed_term(terms);
    assert!(miss > 0.0 && miss <= 1e-6, "J = {terms}: {miss}");
  }
  assert!(arrival_cut(256) > 0.7 * 256.0 && arrival_cut(512) > 0.78 * 512.0);
}

/// A device draws the fewest terms whose level reaches `j`, so it keeps on average as many as the
/// host; past 402 the kernels' cells cannot hold them and the process stays on the host.
#[test]
fn a_device_draws_the_terms_its_level_needs_to_reach_j() {
  for j in [0, 1, 2, 8, 64, 256, 402] {
    let process = remainder_case::<f64>(2.0, 6.0, 1.5, j);
    let drawn = process.series_terms().expect("a series family") as usize;
    let EulerSpec::Volatility(VolatilitySpec::StochasticVolatilityCgmy { gcut, .. }) =
      process.euler_spec()
    else {
      unreachable!("family 115's spec")
    };
    assert!(
      gcut >= j as f64 && gcut == arrival_cut(drawn),
      "J = {j}: {drawn} draws reach {gcut}"
    );
    assert!(
      drawn == j || arrival_cut(drawn - 1) < j as f64,
      "J = {j}: fewer than {drawn} draws reach it"
    );
    assert!(process.device_ready(), "J = {j} runs on a device");
  }
  assert!(arrival_cut(crate::euler::SERIES_SLOTS) < 403.0);
  assert!(
    remainder_case::<f64>(2.0, 6.0, 1.5, 403)
      .device_fallback()
      .is_some()
  );
}

#[test]
fn the_centring_constant_is_continuous_at_alpha_one() {
  let euler = 0.577_215_664_901_532_9_f64;
  assert_eq!(centring(1.0), euler - 1.0);
  for delta in [2e-4_f64, -2e-4] {
    let (inside, outside) = (centring(1.0 - delta / 4.0), centring(1.0 - delta));
    let slope = 0.5 * euler * euler + std::f64::consts::PI.powi(2) / 12.0;
    assert!((outside - (euler - 1.0 - slope * delta)).abs() < 1e-7);
    assert!((inside - (euler - 1.0 - slope * delta / 4.0)).abs() < 1e-9);
  }
}

/// Family 115's step from `(y, v)`: the cell's terms, the gamma draw and the two normals.
fn device_step<T: FloatExt>(params: &[T], state: [T; 2], dt: T, sj: T, noise: [T; 2]) -> [T; 2] {
  let z = T::zero();
  let mut out = [z; 4];
  host_step(
    Family::StochasticVolatilityCgmy,
    &[state[0], state[1], z, z],
    params,
    dt,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    sj,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    z,
    &[noise[0], noise[1], z, z],
    &mut out,
  );
  [out[0], out[1]]
}

/// A process of the remainder cases: `κ = 2`, `η = v0 = 1`, `ζ = 1`, `T = 2`.
fn remainder_case<T: FloatExt>(
  plus: f64,
  minus: f64,
  alpha: f64,
  j: usize,
) -> Svcgmy<T, Deterministic> {
  let f = T::from_f64_fast;
  Svcgmy::new(
    f(plus),
    f(minus),
    f(alpha),
    f(2.0),
    f(1.0),
    f(1.0),
    f(0.0),
    9,
    j,
    None,
    f(1.0),
    Some(f(2.0)),
    Deterministic::new(1),
  )
}

/// The series remainder's rates of `Z` at unit variance, the independent rendering of the same
/// rates: at variance `v` past `g` they are `v` times its rates at `g / v`.
fn generic_remainder<T: FloatExt>(process: &Svcgmy<T, Deterministic>) -> SeriesRemainder {
  let f = |v: T| v.to_f64().unwrap();
  let unit = EulerSpec::TemperedStableSeries {
    b_t: T::zero(),
    rem_sd: T::zero(),
    rate: process.unit_rate(),
    inv_alpha: T::one() / process.alpha,
    e_scale: T::one(),
    e_pow: T::one(),
    w_plus: T::from_f64_fast(0.5),
    lambda_plus: process.lambda_plus,
    lambda_minus: process.lambda_minus,
  };
  SeriesRemainder::of(&unit, f(process.alpha), f(process.t_max()))
}

const VARIANCES: [f64; 8] = [1e-6, 3e-3, 0.05, 0.4, 1.0, 2.5, 9.0, 300.0];

const TEMPERINGS: [(f64, f64); 3] = [(2.0, 6.0), (25.46, 4.604), (3.0, 3.0)];

const ACTIVITIES: [f64; 8] = [0.3, 0.9, 0.999, 1.0, 1.001, 1.2, 1.5, 1.9];

/// What a drift error is measured against: `|b| + C (λ₊^{α−1} + λ₋^{α−1})` per unit variance.
fn drift_scale<T: FloatExt>(process: &Svcgmy<T, Deterministic>) -> f64 {
  let f = |v: T| v.to_f64().unwrap();
  let (alpha, plus, minus) = (
    f(process.alpha),
    f(process.lambda_plus),
    f(process.lambda_minus),
  );
  f(process.compensator()).abs()
    + f(process.tempering_constant()) * (plus.powf(alpha - 1.0) + minus.powf(alpha - 1.0))
}

/// The sampler's per-step rates are the series remainder's at the step's scale, to rounding: the
/// series, the fraction and the two-sided form against the generic incomplete-gamma route.
#[test]
fn the_step_remainder_is_the_generic_one_at_the_steps_scale() {
  for (plus, minus) in TEMPERINGS {
    for alpha in ACTIVITIES {
      let process = remainder_case::<f64>(plus, minus, alpha, 4);
      let (fast, generic) = (process.remainder(), generic_remainder(&process));
      let (compensator, scale) = (process.compensator(), drift_scale(&process));
      for arrival in [0.0, 1e-3, 0.7, 4.0, 64.0, 512.0, 4000.0] {
        for v in VARIANCES {
          let (drift, variance) = generic.rates(arrival / v);
          let (fast_drift, fast_variance) = fast.rates(v, arrival);
          let at = format!("λ = ({plus}, {minus}), α = {alpha}, g = {arrival}, v = {v}");
          assert!(
            (fast_drift - (compensator + drift) * v).abs() < 1e-11 * scale * v,
            "{at}: drift {fast_drift} vs {}",
            (compensator + drift) * v
          );
          assert!(
            (fast_variance - variance * v).abs() < 1e-11 * v,
            "{at}: variance {fast_variance} vs {}",
            variance * v
          );
        }
      }
    }
  }
}

/// Each series length keeps its first dropped term, `x^k / k!`, under `1e-17` up to its bound,
/// and the longest to the switch at `x = 3`.
#[test]
fn the_series_lengths_reach_their_bounds() {
  let first_dropped = |x: f64, k: usize| (1..=k).fold(1.0, |term, i| term * x / i as f64);
  for (i, &bound) in SERIES_BOUNDS.iter().enumerate() {
    assert!(first_dropped(bound, 4 * (i + 1)) < 1e-17, "bound {bound}");
  }
  assert!(first_dropped(3.0, SERIES_TERMS) < 1e-17);
}

/// The declared drift and variance of one step at variance `v`, against the generic closed
/// forms past the device's arrival level; the worst error over the variances, on the law's scale.
fn declared_remainder_error<T: FloatExt>(plus: f64, minus: f64, alpha: f64, j: usize) -> f64 {
  let f = T::from_f64_fast;
  let process = remainder_case::<T>(plus, minus, alpha, j);
  let (_, params) = process.euler_spec().encode();
  let remainder = generic_remainder(&process);
  let level = arrival_cut(drawn_terms(j));
  let g = |v: T| v.to_f64().unwrap();
  let (compensator, drift_scale) = (g(process.compensator()), drift_scale(&process));
  let mut worst = 0.0_f64;
  for v in VARIANCES {
    let v = g(f(v));
    let (drift, variance) = remainder.rates(level / v);
    let still = device_step(
      &params,
      [T::zero(), f(v)],
      T::one(),
      T::zero(),
      [T::zero(); 2],
    );
    let moved = device_step(
      &params,
      [T::zero(), f(v)],
      T::one(),
      T::zero(),
      [T::zero(), T::one()],
    );
    let declared_drift = g(still[0]);
    let declared_variance = (g(moved[0]) - declared_drift).powi(2);
    worst = worst
      .max((declared_drift - (compensator + drift) * v).abs() / (drift_scale * v))
      .max((declared_variance - variance * v).abs() / v);
  }
  worst
}

/// The kernels' step carries the host's own closed forms on both sides of the switch at `x = 1`,
/// to `2.8e-8` over `v` in `[1e-8, 1e4]`, and in `f32` to a few `1e-6`.
#[test]
fn the_declared_step_has_the_remainder_of_the_closed_forms() {
  for (plus, minus) in TEMPERINGS {
    for alpha in ACTIVITIES {
      for j in [2, 64, 512] {
        let double = declared_remainder_error::<f64>(plus, minus, alpha, j);
        assert!(
          double < 1e-7,
          "λ = ({plus}, {minus}), α = {alpha}, J = {j}: {double}"
        );
        let single = declared_remainder_error::<f32>(plus, minus, alpha, j);
        assert!(
          single < 5e-6,
          "f32, λ = ({plus}, {minus}), α = {alpha}, J = {j}: {single}"
        );
      }
    }
  }
}

/// A term arriving past the device's level is not kept, whatever its size.
#[test]
fn the_declared_series_stops_at_the_arrival_cut() {
  let process = model::<f64>(1.0, 0.25, 9);
  let (_, params) = process.euler_spec().encode();
  let level = arrival_cut(drawn_terms(32));
  let size = |arrival: f64| {
    host_series(
      Family::StochasticVolatilityCgmy,
      &[0.0, 0.04, 0.0, 0.0],
      &params,
      0.125,
      arrival,
      1.5,
      0.3,
      0.2,
    )
    .expect("a series family")
  };
  assert!(size(0.999 * level) > 0.0);
  assert_eq!(size(1.001 * level), 0.0);
}

/// The mean and variance of `values`, each over its standard error from the sample's own moments.
fn standard_scores(values: &[f64]) -> (f64, f64) {
  let n = values.len() as f64;
  let mean = values.iter().sum::<f64>() / n;
  let m2 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
  let m4 = values.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / n;
  (
    mean / (m2 / n).sqrt(),
    (m2 - 1.0) / ((m4 - m2 * m2) / n).sqrt(),
  )
}

/// The device's law without a device: the declared step and term size on host draws, one
/// degree of freedom so the clock needs no gamma. Returns `Y_T / √V̂` per path.
fn declared_paths(alpha: f64, j: usize, paths: usize, seed: u64) -> Vec<f64> {
  const N: usize = 5;
  let process = Svcgmy::<f64, _>::new(
    2.0,
    6.0,
    alpha,
    1.0,
    0.25,
    1.0,
    0.0,
    N,
    j,
    None,
    0.6,
    Some(1.0),
    Deterministic::new(seed),
  );
  assert!(process.gamma_draws().is_none());
  let (_, params) = process.euler_spec().encode();
  let drawn = process.series_terms().expect("a series family") as usize;
  let dt = 1.0 / (N - 1) as f64;
  let seed = Deterministic::new(seed);
  let mut normal = SimdNormal::<f64>::new(0.0, dt.sqrt()).seeded(&seed);
  let mut exp = SimdExp::<f64>::new(1.0).seeded(&seed);
  let mut uniform = SimdUniform::<f64>::new(0.0, 1.0).seeded(&seed);
  (0..paths)
    .map(|_| {
      let mut arrival = 0.0;
      let terms = (0..drawn)
        .map(|_| {
          arrival += exp.sample();
          let cell = ((uniform.sample() * (N - 1) as f64).ceil() as usize).clamp(1, N - 1);
          (
            cell,
            arrival,
            exp.sample(),
            uniform.sample(),
            uniform.sample(),
          )
        })
        .collect::<Vec<_>>();
      let [mut y, mut v, ..] = process.initial_state();
      let mut clock = 0.0;
      for step in 1..N {
        let state = [y, v, 0.0, 0.0];
        let sj = terms
          .iter()
          .filter(|term| term.0 == step)
          .map(|&(_, gj, ej, uj, uv)| {
            host_series(
              Family::StochasticVolatilityCgmy,
              &state,
              &params,
              dt,
              gj,
              ej,
              uj,
              uv,
            )
            .expect("a series family")
          })
          .sum::<f64>();
        clock += v * dt;
        [y, v] = device_step(&params, [y, v], dt, sj, [normal.sample(), normal.sample()]);
      }
      y / clock.sqrt()
    })
    .collect()
}

/// Given the clock the declared family's jump part has mean 0 and variance 1 at a short and a
/// long series, on both sides of `α = 1`: the kept terms and the remainder at each step's variance.
#[test]
fn the_declared_family_is_standard_given_its_clock() {
  for (alpha, j) in [(1.5, 8), (1.5, 256), (0.5, 8), (0.5, 64), (1.0, 32)] {
    let (mean, variance) = standard_scores(&declared_paths(alpha, j, 16_384, 97));
    assert!(
      mean.abs() < 5.0,
      "α = {alpha}, J = {j}: mean {mean:.1} standard errors off"
    );
    assert!(
      variance.abs() < 5.0,
      "α = {alpha}, J = {j}: variance {variance:.1} standard errors off"
    );
  }
}
