//! Expected shortfall of the loss `L` (Acerbi & Tasche 2002, (3.3)); the historical and Monte
//! Carlo estimators take it on the sample's own law, its tail mean.
//!
//! $$
//! \mathrm{ES}\_{\alpha}(L)=\frac{1}{1-\alpha}\int\_{\alpha}^{1}\mathrm{VaR}\_{u}(L)\\,du
//! $$
//!
//! Reference: Acerbi & Tasche (2002), J. Bank. Financ. 26(7), DOI 10.1016/S0378-4266(02)00283-2
//! Reference: Rockafellar & Uryasev (2002), J. Bank. Financ. 26(7), 10.1016/S0378-4266(02)00271-6

use ndarray::Array1;
use ndarray::ArrayView1;
use stochastic_rs_distributions::special::ndtri;
use stochastic_rs_distributions::special::norm_pdf;

use super::var::PnlOrLoss;
use super::var::VarMethod;
use super::var::assert_confidence;
use super::var::loss_moments;
use super::var::sample_quantile;
use super::var::sorted_losses;
use crate::QuantError;
use crate::traits::RealExt;

/// Expected Shortfall by `method`, with that method's errors; panics unless `0 < confidence < 1`.
pub fn expected_shortfall<T: RealExt>(
  samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
  method: VarMethod,
) -> Result<T, QuantError> {
  assert_confidence(confidence);
  match method {
    VarMethod::Gaussian => gaussian_es(samples, confidence, orientation),
    VarMethod::Historical => historical_es(samples, confidence, orientation),
    VarMethod::MonteCarlo => monte_carlo_es(samples, confidence, orientation),
  }
}

/// Gaussian ES from the sample moments; `InsufficientData` below two samples, `InvalidInput`
/// for a non-finite one, `Numerical` if a moment overflows; panics unless `0 < confidence < 1`.
///
/// $$
/// \mathrm{ES}_{\alpha}=-\hat\mu+\hat\sigma\\,\frac{\phi(\Phi^{-1}(\alpha))}{1-\alpha}.
/// $$
pub fn gaussian_es<T: RealExt>(
  samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
) -> Result<T, QuantError> {
  assert_confidence(confidence);
  let (mean, sigma) = loss_moments(samples, orientation, "gaussian ES")?;
  Ok(gaussian_pair(mean, sigma, confidence).1)
}

/// Historical ES, the tail mean of the sample's loss law (Acerbi & Tasche 2002, Def. 2.6) over
/// its sorted losses `L₍₁₎ ≤ … ≤ L₍ₙ₎`; the errors and panic of `historical_var`.
///
/// $$
/// \mathrm{ES}\_\alpha=\frac1w\Big\[\sum\_{i=n-m+1}^{n}L\_{(i)}+(w-m)\\,L\_{(n-m)}\Big\],\qquad
///   w=n(1-\alpha),\quad m=\min(\lfloor w\rfloor,\\,n-1).
/// $$
pub fn historical_es<T: RealExt>(
  samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
) -> Result<T, QuantError> {
  tail_es(samples, confidence, orientation, "historical ES")
}

/// Monte Carlo ES: [`historical_es`] over simulated samples.
pub fn monte_carlo_es<T: RealExt>(
  simulated_samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
) -> Result<T, QuantError> {
  tail_es(simulated_samples, confidence, orientation, "Monte Carlo ES")
}

/// Gaussian VaR and ES from shared moments. Panics unless `0 < confidence < 1`.
pub fn gaussian_var_es<T: RealExt>(
  samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
) -> Result<(T, T), QuantError> {
  assert_confidence(confidence);
  let (mean, sigma) = loss_moments(samples, orientation, "gaussian VaR")?;
  Ok(gaussian_pair(mean, sigma, confidence))
}

fn gaussian_pair<T: RealExt>(mean: T, sigma: T, confidence: T) -> (T, T) {
  let c = confidence.to_f64().unwrap();
  let q = ndtri(c);
  let factor = T::from_f64_fast(norm_pdf(q) / (1.0 - c));
  (mean + sigma * T::from_f64_fast(q), mean + sigma * factor)
}

/// One (VaR, ES) pair per confidence in input order, sharing moments or a single loss sort.
/// Errors as in [`super::var::value_at_risk`]. Panics unless every level is in (0, 1).
pub fn var_es_levels<T: RealExt>(
  samples: ArrayView1<T>,
  confidences: ArrayView1<T>,
  orientation: PnlOrLoss,
  method: VarMethod,
) -> Result<Array1<(T, T)>, QuantError> {
  for &c in confidences {
    assert_confidence(c);
  }
  let what = match method {
    VarMethod::Gaussian => {
      let (mean, sigma) = loss_moments(samples, orientation, "gaussian VaR")?;
      return Ok(confidences.mapv(|c| gaussian_pair(mean, sigma, c)));
    }
    VarMethod::Historical => "historical VaR",
    VarMethod::MonteCarlo => "Monte Carlo VaR",
  };
  let sorted = sorted_losses(samples, orientation, what)?;
  let mut order = (0..confidences.len()).collect::<Vec<_>>();
  order.sort_unstable_by(|&i, &j| confidences[i].nan_last_descending(&confidences[j]));
  let mut out = Array1::from_elem(confidences.len(), (T::zero(), T::zero()));
  let mut worst = sorted.iter().rev().copied().peekable();
  let mut sum = T::zero();
  let mut count = 0;
  // Descending confidence grows the tail in the same worst-first order as a single ES.
  for i in order {
    let c = confidences[i];
    let w = sorted.len() as f64 * (1.0 - c.to_f64().unwrap());
    let m = w.floor() as usize;
    sum = worst
      .by_ref()
      .take(m - count)
      .fold(sum, |acc, loss| acc + loss);
    count = m;
    out[i] = (
      sample_quantile(&sorted, c),
      tail_value(sum, worst.peek().copied(), w),
    );
  }
  Ok(out)
}

fn tail_es<T: RealExt>(
  samples: ArrayView1<T>,
  confidence: T,
  orientation: PnlOrLoss,
  what: &'static str,
) -> Result<T, QuantError> {
  assert_confidence(confidence);
  let sorted = sorted_losses(samples, orientation, what)?;
  let w = sorted.len() as f64 * (1.0 - confidence.to_f64().unwrap());
  Ok(tail_mean(sorted.iter().rev().copied(), w))
}

/// Tail mean of `w ∈ (0, n]` of the `n` losses given worst first: the `⌊w⌋` worst in full, then
/// `w − ⌊w⌋` of the next, over `w`.
pub(crate) fn tail_mean<T: RealExt>(worst_first: impl IntoIterator<Item = T>, w: f64) -> T {
  let mut losses = worst_first.into_iter();
  let m = w.floor() as usize;
  let top = losses.by_ref().take(m).fold(T::zero(), |acc, l| acc + l);
  tail_value(top, losses.next(), w)
}

fn tail_value<T: RealExt>(top: T, next: Option<T>, w: f64) -> T {
  let part = next.map_or(T::zero(), |l| l * T::from_f64_fast(w.fract()));
  (top + part) / T::from_f64_fast(w)
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use ndarray::array;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  use super::*;
  use crate::risk::var::historical_var;

  fn assert_close(got: f64, expected: f64) {
    let tol = 4.0 * f64::EPSILON * expected.abs();
    assert!(
      (got - expected).abs() <= tol,
      "got {got:?}, expected {expected:?}"
    );
  }

  fn one_to(k: i32) -> Array1<f64> {
    Array1::from_iter((1..=k).map(f64::from))
  }

  #[test]
  fn levels_match_scalar_calls_for_ties_fractional_tails_and_both_orientations() {
    use ndarray::s;

    use crate::risk::value_at_risk;

    let samples = array![5.0_f64, 1.0, 0.0, 1.0, -0.0, -9.0, 5.0, 10.0, 5.0, -2.0];
    let levels = array![0.85, 0.5, 0.99, 0.25, 0.85, 0.75, 0.001, 0.9, 0.8125];
    for method in [
      VarMethod::Historical,
      VarMethod::MonteCarlo,
      VarMethod::Gaussian,
    ] {
      for orientation in [PnlOrLoss::Pnl, PnlOrLoss::Loss] {
        let data = samples.slice(s![..;-1]);
        let cs = levels.slice(s![..;-1]);
        let got = var_es_levels(data, cs, orientation, method).unwrap();
        assert_eq!(got.len(), cs.len());
        for (&(var, es), &c) in got.iter().zip(cs) {
          let v = value_at_risk(data, c, orientation, method).unwrap();
          let e = expected_shortfall(data, c, orientation, method).unwrap();
          assert_eq!((var.to_bits(), es.to_bits()), (v.to_bits(), e.to_bits()));
        }
        let data = samples.mapv(|v| v as f32);
        let cs = levels.mapv(|v| v as f32);
        let got = var_es_levels(data.view(), cs.view(), orientation, method).unwrap();
        for (&(var, es), &c) in got.iter().zip(&cs) {
          let v = value_at_risk(data.view(), c, orientation, method).unwrap();
          let e = expected_shortfall(data.view(), c, orientation, method).unwrap();
          assert_eq!((var.to_bits(), es.to_bits()), (v.to_bits(), e.to_bits()));
        }
      }
    }
  }

  #[test]
  fn levels_keep_sample_errors_and_the_single_loss_tail() {
    let bad = array![2.0, f64::NAN, 1.0];
    let levels = array![0.85, 0.999, f64::EPSILON / 4.0];
    let query = |data, method| var_es_levels(data, levels.view(), PnlOrLoss::Loss, method);
    for method in [
      VarMethod::Historical,
      VarMethod::MonteCarlo,
      VarMethod::Gaussian,
    ] {
      assert!(matches!(
        query(bad.view(), method),
        Err(QuantError::InvalidInput { .. })
      ));
      assert!(matches!(
        query(ArrayView1::from(&[]), method),
        Err(QuantError::InsufficientData { .. })
      ));
    }
    let one = array![7.0];
    let result = query(one.view(), VarMethod::Historical).unwrap();
    for &(var, es) in &result {
      assert_eq!(var, 7.0);
      assert_close(es, 7.0);
    }
    assert!(matches!(
      query(one.view(), VarMethod::Gaussian),
      Err(QuantError::InsufficientData { .. })
    ));
    assert!(
      var_es_levels(
        one.view(),
        ArrayView1::from(&[]),
        PnlOrLoss::Loss,
        VarMethod::Historical
      )
      .unwrap()
      .is_empty()
    );
  }

  #[test]
  #[should_panic(expected = "confidence must satisfy")]
  fn levels_validate_every_confidence() {
    let _ = var_es_levels(
      one_to(8).view(),
      array![0.9, f64::NAN].view(),
      PnlOrLoss::Pnl,
      VarMethod::Historical,
    );
  }

  /// With `n = 10` and `α = 0.85` the tail holds 1.5 samples: the worst loss and half of the
  /// second-worst.
  #[test]
  fn the_tail_of_ten_losses_at_85_percent_is_the_worst_and_half_the_next() {
    let losses = array![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0];
    let es = historical_es(losses.view(), 0.85, PnlOrLoss::Loss).unwrap();
    assert_close(es, 25.0 / 3.0);
  }

  #[test]
  fn es_never_exceeds_the_worst_loss_where_the_tail_holds_a_fraction_of_a_sample() {
    for c in [0.9, 0.95, 0.975, 0.99] {
      assert_close(
        historical_es(one_to(10).view(), c, PnlOrLoss::Loss).unwrap(),
        10.0,
      );
      assert_close(
        monte_carlo_es(one_to(10).view(), c, PnlOrLoss::Loss).unwrap(),
        10.0,
      );
    }
    let es = historical_es(one_to(8).view(), 0.8125, PnlOrLoss::Loss).unwrap();
    assert_close(es, 23.0 / 3.0);
    let ties = array![5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0, 10.0];
    assert_close(
      historical_es(ties.view(), 0.85, PnlOrLoss::Loss).unwrap(),
      29.0 / 3.0,
    );
  }

  /// Uryasev's six equally likely scenarios after Rockafellar & Uryasev (2002): at `α = 7/12`,
  /// `CVaR = f₄/5 + 2f₅/5 + 2f₆/5`.
  #[test]
  fn es_reads_the_six_scenario_cvar_example() {
    let es = historical_es(one_to(6).view(), 7.0 / 12.0, PnlOrLoss::Loss).unwrap();
    assert_close(es, 5.2);
  }

  #[test]
  fn constant_losses_have_that_constant_as_es() {
    let losses = Array1::from_elem(50, 1.5);
    assert_close(
      historical_es(losses.view(), 0.95, PnlOrLoss::Loss).unwrap(),
      1.5,
    );
  }

  /// CVaR as the minimum over `ζ` of `ζ + Σ(Lᵢ − ζ)⁺/w` (Acerbi & Tasche 2002, Def. 2.5 and
  /// Cor. 4.3); the function is convex and piecewise linear, so a sample attains it.
  fn cvar_by_minimisation(losses: &[f64], w: f64) -> f64 {
    let excess = |z: f64| losses.iter().map(|&l| (l - z).max(0.0)).sum::<f64>();
    losses
      .iter()
      .map(|&z| z + excess(z) / w)
      .fold(f64::INFINITY, f64::min)
  }

  #[test]
  fn es_is_the_minimised_cvar_on_random_samples_with_ties() {
    let mut fractional_tails = 0;
    for n in [1_usize, 2, 3, 5, 7, 10, 13, 20, 50, 101, 250] {
      for c in [0.5, 0.75, 0.85, 0.9, 0.95, 0.975, 0.99, 0.999] {
        for seed in 0..10 {
          let normal = SimdNormal::<f64>::new(0.0, 1.0);
          let z = normal
            .seeded(&Deterministic::new(1_000 * seed + n as u64))
            .sample_n(n);
          let losses = z.mapv(|v| (v * 10.0).round() / 10.0);
          let w = n as f64 * (1.0 - c);
          fractional_tails += usize::from(w.fract() != 0.0);
          let oracle = cvar_by_minimisation(losses.as_slice().unwrap(), w);
          let tol = 1e-12 * oracle.abs().max(1.0);
          let es = historical_es(losses.view(), c, PnlOrLoss::Loss).unwrap();
          assert!(
            (es - oracle).abs() <= tol,
            "n {n}, c {c}: {es:?} vs {oracle:?}"
          );
          let var = historical_var(losses.view(), c, PnlOrLoss::Loss).unwrap();
          let worst = losses.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
          assert!(
            var <= es + tol && es <= worst + tol,
            "n {n}, c {c}: {var} {es} {worst}"
          );
        }
      }
    }
    assert_eq!(fractional_tails, 820);
  }
}
