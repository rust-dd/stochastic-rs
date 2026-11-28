use stochastic_rs_core::simd_rng::Deterministic;

use super::remainder::centring;
use super::*;
use crate::euler::EulerSpec;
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

/// Item 17's remainder of `Z` at unit variance, the independent rendering of the same rates:
/// at variance `v` past `g` they are `v` times its rates at `g / v`.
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

/// The sampler's per-step rates are item 17's at the step's scale, to rounding: the series, the
/// fraction and the two-sided form against the generic incomplete-gamma route.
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
