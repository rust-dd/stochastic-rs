//! The tempered stable series on both sides of α = 1, where the terms past the `J`-th carry real
//! mean and variance: each law against its exponent's closed forms, at a short and a long series.
//!
//! Reference: Carr, Geman, Madan & Yor (2002), J. Business 75(2), 305–332, DOI 10.1086/338705
//! Reference: Rosiński (2004), Thm 5.4, preprint of SPA 117(6), mediatum.ub.tum.de/doc/1072618
//! Reference: Asmussen & Rosiński (2001), J. Appl. Prob. 38(2), 482–493, DOI 10.1239/jap/996986757

use ndarray::Array1;
use num_complex::Complex64;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::special::gamma;
use stochastic_rs_stochastic::jump::cgmy::Cgmy;
use stochastic_rs_stochastic::jump::cts::Cts;
use stochastic_rs_stochastic::jump::kobol::Kobol;
use stochastic_rs_stochastic::jump::rdts::Rdts;
use stochastic_rs_stochastic::traits::ProcessExt;

use super::common::characteristic_function_holds;
use super::common::holds_on_one_of;
use super::common::over_paths;
use super::common::spread_over_paths;
use super::common::terminals;

/// Paths per seed: the standard error of a unit variance is near 0.025.
const PATHS: usize = 4_096;

const SEEDS: [u64; 3] = [2718, 999, 42];

/// Two terms, where the remainder is nearly the whole variance, and a short and a long series:
/// the first two moments may not depend on where the series stops.
const TERMS: [usize; 3] = [2, 64, 512];

/// The mean and variance of `X_t` on one of the seeds, each within five standard errors.
fn mean_and_variance_hold(
  sample: impl Fn(u64) -> Vec<Array1<f64>>,
  mean: f64,
  variance: f64,
  at: &str,
) {
  let x = SEEDS.map(|seed| terminals(&sample(seed)));
  let means = x.each_ref().map(|x| over_paths(x));
  holds_on_one_of(&means, mean, &format!("{at}: mean"));
  let variances = x.each_ref().map(|x| spread_over_paths(x));
  holds_on_one_of(&variances, variance, &format!("{at}: variance"));
}

/// The standard CTS: mean 0 by `b_T`, variance `t` by the scale `C` (Kim et al. 2010).
#[test]
fn classical_tempered_stable_keeps_its_unit_variance_above_one() {
  for (alpha, t) in [(1.5, 1.0), (1.8, 2.0)] {
    for j in TERMS {
      mean_and_variance_hold(
        |seed| {
          Cts::<f64, _>::new(
            2.0,
            6.0,
            alpha,
            2,
            j,
            None,
            Some(t),
            Deterministic::new(seed),
          )
          .sample_par(PATHS)
        },
        0.0,
        t,
        &format!("CTS at α = {alpha}, T = {t}, J = {j}"),
      );
    }
  }
}

/// The standard RDTS, as [`classical_tempered_stable_keeps_its_unit_variance_above_one`] with
/// the Gaussian tempering.
#[test]
fn rapidly_decreasing_tempered_stable_keeps_its_unit_variance_above_one() {
  for alpha in [1.5, 1.8] {
    for j in TERMS {
      mean_and_variance_hold(
        |seed| {
          Rdts::<f64, _>::new(2.0, 6.0, alpha, 2, j, None, None, Deterministic::new(seed))
            .sample_par(PATHS)
        },
        0.0,
        1.0,
        &format!("RDTS at α = {alpha}, J = {j}"),
      );
    }
  }
}

/// The mean rate of the exponent `Σ C Γ(−α)((λ ∓ iu)^α − λ^α)`, `Γ(1 − α)(C₊λ₊^{α−1} −
/// C₋λ₋^{α−1})`; at `α = 1` it is `C ln(λ₋/λ₊)` for equal scales and a pole otherwise.
fn exponent_mean(scales: (f64, f64), plus: f64, minus: f64, alpha: f64) -> f64 {
  if alpha == 1.0 {
    assert_eq!(scales.0, scales.1, "unequal scales have no mean at α = 1");
    scales.0 * (minus.ln() - plus.ln())
  } else {
    gamma(1.0 - alpha) * (scales.0 * plus.powf(alpha - 1.0) - scales.1 * minus.powf(alpha - 1.0))
  }
}

/// The variance rate of the same exponent, `Γ(2 − α)(C₊λ₊^{α−2} + C₋λ₋^{α−2})`.
fn exponent_variance(scales: (f64, f64), plus: f64, minus: f64, alpha: f64) -> f64 {
  gamma(2.0 - alpha) * (scales.0 * plus.powf(alpha - 2.0) + scales.1 * minus.powf(alpha - 2.0))
}

/// CGMY carries no drift at any `Y`: its mean is the exponent's own on both sides of `Y = 1`
/// and `C ln(G/M) t` at it; a mean-zero law is about thirty standard errors off where nearest.
#[test]
fn cgmy_has_the_moments_of_its_exponent_across_one() {
  let (c, plus, minus, t) = (0.5_f64, 4.0_f64, 7.0_f64, 1.5_f64);
  for y in [0.5_f64, 0.98, 1.0, 1.02, 1.5] {
    let mean = exponent_mean((c, c), plus, minus, y) * t;
    let variance = exponent_variance((c, c), plus, minus, y) * t;
    for j in TERMS {
      mean_and_variance_hold(
        |seed| {
          Cgmy::<f64, _>::new(
            c,
            plus,
            minus,
            y,
            2,
            j,
            None,
            Some(t),
            Deterministic::new(seed),
          )
          .sample_par(PATHS)
        },
        mean,
        variance,
        &format!("CGMY at Y = {y}, J = {j}"),
      );
    }
  }
}

/// KoBoL with unequal sides carries no drift either: the mean is `Γ(1 − α) D (p λ₊^{α−1} −
/// q λ₋^{α−1}) t` on both sides of its pole at `α = 1`, here 19.5 at 0.98 and −20.5 at 1.02.
#[test]
fn kobol_with_unequal_sides_has_the_moments_of_its_exponent() {
  let (d, plus, minus) = (0.4_f64, 3.0_f64, 5.0_f64);
  for (alpha, p, q) in [
    (1.5_f64, 2.0_f64, 1.0_f64),
    (1.2, 0.5, 1.5),
    (1.02, 2.0, 1.0),
    (0.98, 2.0, 1.0),
    (0.5, 2.0, 1.0),
  ] {
    let mean = exponent_mean((d * p, d * q), plus, minus, alpha);
    let variance = exponent_variance((d * p, d * q), plus, minus, alpha);
    for j in TERMS {
      mean_and_variance_hold(
        |seed| {
          Kobol::<f64, _>::new(
            d,
            p,
            q,
            plus,
            minus,
            alpha,
            2,
            j,
            None,
            None,
            Deterministic::new(seed),
          )
          .sample_par(PATHS)
        },
        mean,
        variance,
        &format!("KoBoL at α = {alpha}, p = {p}, q = {q}, J = {j}"),
      );
    }
  }
}

/// With equal sides KoBoL is CGMY of `C = D p`, so `α = 1` is admitted and continuous.
#[test]
fn kobol_with_equal_sides_is_cgmy_through_alpha_one() {
  let (d, p, plus, minus) = (0.4_f64, 1.5_f64, 3.0_f64, 5.0_f64);
  for alpha in [0.98_f64, 1.0, 1.02] {
    let mean = exponent_mean((d * p, d * p), plus, minus, alpha);
    let variance = exponent_variance((d * p, d * p), plus, minus, alpha);
    for j in TERMS {
      mean_and_variance_hold(
        |seed| {
          Kobol::<f64, _>::new(
            d,
            p,
            p,
            plus,
            minus,
            alpha,
            2,
            j,
            None,
            None,
            Deterministic::new(seed),
          )
          .sample_par(PATHS)
        },
        mean,
        variance,
        &format!("KoBoL at α = {alpha}, p = q = {p}, J = {j}"),
      );
    }
  }
}

/// Inside the horizon: the remainder accumulates one normal per step, so the standard CTS has
/// mean 0 and variance `t` at a quarter of the grid as at its end, with the tempering mirrored.
#[test]
fn the_remainder_accumulates_along_the_grid() {
  const POINTS: usize = 33;
  let t = 2.0;
  for j in [2, 64] {
    let x = SEEDS.map(|seed| {
      Cts::<f64, _>::new(
        6.0,
        2.0,
        1.5,
        POINTS,
        j,
        None,
        Some(t),
        Deterministic::new(seed),
      )
      .sample_par(PATHS)
    });
    for at in [(POINTS - 1) / 4, POINTS - 1] {
      let time = t * at as f64 / (POINTS - 1) as f64;
      let values = x
        .each_ref()
        .map(|paths| paths.iter().map(|p| p[at]).collect::<Vec<_>>());
      let what = format!("CTS at α = 1.5, J = {j}, t = {time}");
      let means = values.each_ref().map(|v| over_paths(v));
      holds_on_one_of(&means, 0.0, &format!("{what}: mean"));
      let variances = values.each_ref().map(|v| spread_over_paths(v));
      holds_on_one_of(&variances, time, &format!("{what}: variance"));
    }
  }
}

/// The whole CTS law at `α = 1.5`: `ln φ(u) = Σ_± C Γ(−α)((λ_± ∓ iu)^α − λ_±^α ± iuα λ_±^{α−1})`.
/// The Gaussian remainder's own error, `u³ ε V / 6`, is under 0.002 at `J = 2048`.
#[test]
fn classical_tempered_stable_matches_its_characteristic_function_above_one() {
  let (plus, minus, alpha) = (2.0_f64, 6.0_f64, 1.5_f64);
  let c = 1.0 / (gamma(2.0 - alpha) * (plus.powf(alpha - 2.0) + minus.powf(alpha - 2.0)));
  let paths = Cts::<f64, _>::new(
    plus,
    minus,
    alpha,
    2,
    2_048,
    None,
    None,
    Deterministic::new(7),
  )
  .sample_par(8_192);
  let sample = terminals(&paths);
  for u in [0.3, 0.7, 1.5, 2.5] {
    let side = |lambda: f64, sign: f64| {
      let iu = Complex64::new(0.0, sign * u);
      (Complex64::from(lambda) - iu).powf(alpha) - lambda.powf(alpha)
        + iu * alpha * lambda.powf(alpha - 1.0)
    };
    let exponent = (side(plus, 1.0) + side(minus, -1.0)) * c * gamma(-alpha);
    characteristic_function_holds(&sample, u, exponent.exp(), "CTS at α = 1.5");
  }
}

/// The whole CGMY law on both sides of `Y = 1`, with no linear term in the exponent (Carr et al.
/// 2002, Theorem 1): `ln φ(u) = t C Γ(−Y)((M − iu)^Y − M^Y + (G + iu)^Y − G^Y)`.
#[test]
fn cgmy_matches_its_characteristic_function_on_both_sides_of_one() {
  let (c, m, g) = (0.5_f64, 4.0_f64, 7.0_f64);
  for y in [0.5_f64, 1.5] {
    let paths = Cgmy::<f64, _>::new(c, m, g, y, 2, 2_048, None, None, Deterministic::new(7))
      .sample_par(8_192);
    let sample = terminals(&paths);
    for u in [0.3, 0.7, 1.5, 2.5] {
      let iu = Complex64::new(0.0, u);
      let exponent = ((Complex64::from(m) - iu).powf(y) - m.powf(y)
        + (Complex64::from(g) + iu).powf(y)
        - g.powf(y))
        * c
        * gamma(-y);
      characteristic_function_holds(&sample, u, exponent.exp(), &format!("CGMY at Y = {y}"));
    }
  }
}
