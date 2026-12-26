//! Jarque–Bera test for normality: sample skewness and excess kurtosis in a `χ²(2)` statistic.
//!
//! Reference: Jarque & Bera (1980), Econ. Lett. 6(3), 255–259, DOI: 10.1016/0165-1765(80)90024-5
//! Reference: Jarque & Bera (1987), Int. Stat. Rev. 55(2), 163–172, DOI: 10.2307/1403192

use ndarray::ArrayView1;
use stochastic_rs_distributions::special::gamma_p;

use crate::StatsError;
use crate::critical_values::CriticalValues;
use crate::input::as_slice_or_copy;
use crate::input::assert_alpha;
use crate::input::reject_constant;
use crate::input::validate;
use crate::stationarity::common::about_mean;

/// Configuration for the Jarque-Bera normality test.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct JarqueBeraConfig {
  /// Significance level used to compute `rejects_null`.
  pub alpha: f64,
}

impl Default for JarqueBeraConfig {
  fn default() -> Self {
    Self { alpha: 0.05 }
  }
}

impl JarqueBeraConfig {
  /// Sets the significance level. Panics unless `0 < alpha < 1`.
  #[must_use]
  pub fn with_alpha(mut self, alpha: f64) -> Self {
    assert_alpha(alpha);
    self.alpha = alpha;
    self
  }
}

/// Jarque–Bera test (null: normality), decided by its chi-square(2) p-value.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct JarqueBeraTest {
  /// JB test statistic.
  pub statistic: f64,
  /// p-value under chi-square(2) asymptotics.
  pub p_value: Option<f64>,
  /// Reference cutoffs at the reported significance levels, when available.
  pub critical_values: Option<CriticalValues>,
  /// Whether normality is rejected at `alpha`.
  pub rejects_null: bool,
  /// Sample skewness.
  pub skewness: f64,
  /// Sample excess kurtosis.
  pub excess_kurtosis: f64,
}

impl crate::traits::HypothesisTest for JarqueBeraTest {
  fn statistic(&self) -> f64 {
    self.statistic
  }

  fn null_rejected(&self) -> Option<bool> {
    Some(self.rejects_null)
  }
}

/// Jarque–Bera normality test at unit scale; `Err` below 8 points and on a non-finite or constant
/// sample, and panics unless `0 < alpha < 1`.
pub fn jarque_bera_test(
  sample: ArrayView1<f64>,
  cfg: JarqueBeraConfig,
) -> Result<JarqueBeraTest, StatsError> {
  assert_alpha(cfg.alpha);
  let sample = as_slice_or_copy(sample);
  validate(&sample, 8)?;
  reject_constant(&sample, "constant sample")?;
  let (sample, _) = about_mean(sample.into_owned());

  let n = sample.len() as f64;
  let mean = sample.iter().sum::<f64>() / n;

  let mut m2 = 0.0;
  let mut m3 = 0.0;
  let mut m4 = 0.0;
  for &x in sample.iter() {
    let d = x - mean;
    let d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  let skewness = m3 / m2.powf(1.5);
  let kurtosis = m4 / (m2 * m2);
  let excess_kurtosis = kurtosis - 3.0;
  let statistic = (n / 6.0) * (skewness * skewness + 0.25 * excess_kurtosis * excess_kurtosis);

  // χ²(2) survival function `exp(−t/2)`, as `1 − P(1, t/2)` through the regularised incomplete
  // gamma the other CDF sites use.
  let p_value = (1.0 - gamma_p(1.0, 0.5 * statistic)).clamp(0.0, 1.0);

  Ok(JarqueBeraTest {
    statistic,
    p_value: Some(p_value),
    critical_values: None,
    rejects_null: p_value < cfg.alpha,
    skewness,
    excess_kurtosis,
  })
}

#[cfg(test)]
mod tests {
  use ndarray::ArrayView1;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;
  use stochastic_rs_distributions::uniform::SimdUniform;

  use super::JarqueBeraConfig;
  use super::jarque_bera_test;
  use crate::StatsError;

  /// From a `Deterministic` seed: `fill_slice` takes no RNG and draws from the distribution's own
  /// stream, so only the constructor's seed controls the data.
  fn normal_sample(seed: u64, n: usize) -> Vec<f64> {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
    let mut x = vec![0.0; n];
    dist.fill_slice(&mut x);
    x
  }

  #[test]
  fn jarque_bera_accepts_normal_sample() {
    // A correct test rejects a true normal sample at rate `alpha`, and the SIMD stream differs by
    // platform: three independent seeds put a false failure near 1e-6 on any target.
    let best_p = [1u64, 999, 7]
      .into_iter()
      .map(|seed| {
        let x = normal_sample(seed, 5000);
        jarque_bera_test(ArrayView1::from(&x), JarqueBeraConfig::default())
          .unwrap()
          .p_value
          .unwrap()
      })
      .fold(0.0_f64, f64::max);

    assert!(
      best_p > 0.01,
      "every seed gave p <= 0.01 (best {best_p}); likely a bug, not bad luck"
    );
  }

  #[test]
  fn jarque_bera_rejects_heavy_tail_sample() {
    let mut x = normal_sample(42, 5000);

    // The ±2 shift is what makes the sample bimodal, so the coin flips drive the data and take a
    // seed of their own, apart from `normal_sample`'s.
    let mut coin = vec![0.0_f64; x.len()];
    SimdUniform::<f64>::new(0.0, 1.0)
      .seeded(&Deterministic::new(43))
      .fill_slice(&mut coin);
    for (v, u) in x.iter_mut().zip(&coin) {
      *v += if *u < 0.5 { -2.0 } else { 2.0 };
    }

    let res = jarque_bera_test(ArrayView1::from(&x), JarqueBeraConfig::default()).unwrap();
    assert!(
      res.rejects_null,
      "expected rejection for non-normal sample, got {res:?}"
    );
  }

  #[test]
  fn a_constant_sample_is_degenerate_data() {
    let x = [0.3; 10];
    assert_eq!(
      jarque_bera_test(ArrayView1::from(&x), JarqueBeraConfig::default()).unwrap_err(),
      StatsError::DegenerateData("constant sample")
    );
  }

  /// The fourth moment of `±1e80` is past the doubles; the statistic of `±c` is `n/6 = 4/3`, to
  /// its sums' rounding, and `2^-266` times the sample, an exact product, moves no bit.
  #[test]
  fn a_sample_whose_moments_would_overflow_answers_as_at_unit_scale() {
    let answer = |size: f64| {
      let x = [size, -size, size, -size, size, -size, size, -size];
      jarque_bera_test(ArrayView1::from(&x), JarqueBeraConfig::default()).unwrap()
    };
    let (far, near) = (answer(1e80), answer(1e80 * 2f64.powi(-266)));
    assert_eq!(far.statistic, near.statistic);
    let gap = (far.statistic - 4.0 / 3.0).abs();
    assert!(gap < 16.0 * f64::EPSILON, "{}", far.statistic);
  }
}
