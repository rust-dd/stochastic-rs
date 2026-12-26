//! Shapiro–Francia normality test: the squared correlation of the ordered sample and Blom scores.
//!
//! The p-value is a parametric bootstrap under the null, not the paper's normal approximation.
//!
//! Reference: Shapiro & Francia (1972), JASA 67(337), 215–216, DOI: 10.1080/01621459.1972.10481232

use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::special::ndtri;

use crate::StatsError;
use crate::critical_values::CriticalValues;
use crate::input::as_slice_or_copy;
use crate::input::assert_alpha;
use crate::input::reject_constant;
use crate::input::validate;
use crate::stationarity::common::about_mean;
use crate::traits::RealExt;

/// Configuration for the Shapiro-Francia normality test.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ShapiroFranciaConfig<S: SeedExt = Deterministic> {
  /// Significance level used to compute `rejects_null`.
  pub alpha: f64,
  /// Number of parametric bootstrap samples used for p-value approximation.
  pub bootstrap_samples: usize,
  /// Seed for bootstrap reproducibility.
  pub bootstrap_seed: S,
}

impl Default for ShapiroFranciaConfig {
  fn default() -> Self {
    Self {
      alpha: 0.05,
      bootstrap_samples: 512,
      bootstrap_seed: Deterministic::new(42),
    }
  }
}

impl<S: SeedExt> ShapiroFranciaConfig<S> {
  /// Sets the significance level. Panics unless `0 < alpha < 1`.
  #[must_use]
  pub fn with_alpha(mut self, alpha: f64) -> Self {
    assert_alpha(alpha);
    self.alpha = alpha;
    self
  }

  /// Sets the number of bootstrap replications. Panics on zero.
  #[must_use]
  pub fn with_bootstrap_samples(mut self, bootstrap_samples: usize) -> Self {
    crate::input::assert_bootstrap_samples(bootstrap_samples);
    self.bootstrap_samples = bootstrap_samples;
    self
  }

  /// Chooses the seed source for the bootstrap. Clone a deterministic configuration to replay it.
  #[must_use]
  pub fn with_bootstrap_seed<U: SeedExt>(self, bootstrap_seed: U) -> ShapiroFranciaConfig<U> {
    ShapiroFranciaConfig {
      alpha: self.alpha,
      bootstrap_samples: self.bootstrap_samples,
      bootstrap_seed,
    }
  }
}

/// Shapiro–Francia test (null: normality), decided by its parametric-bootstrap p-value.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ShapiroFranciaTest {
  /// Shapiro-Francia W statistic.
  pub statistic: f64,
  /// Bootstrap p-value (left tail, small W indicates non-normality).
  pub p_value: Option<f64>,
  /// Reference cutoffs at the reported significance levels, when available.
  pub critical_values: Option<CriticalValues>,
  /// Whether normality is rejected at `alpha`.
  pub rejects_null: bool,
}

impl crate::traits::HypothesisTest for ShapiroFranciaTest {
  fn statistic(&self) -> f64 {
    self.statistic
  }

  fn null_rejected(&self) -> Option<bool> {
    Some(self.rejects_null)
  }
}

fn shapiro_francia_statistic_sorted(sorted: &[f64]) -> f64 {
  let n = sorted.len();
  let n_f = n as f64;
  let mean = sorted.iter().sum::<f64>() / n_f;
  let s2 = sorted
    .iter()
    .map(|&x| {
      let d = x - mean;
      d * d
    })
    .sum::<f64>();

  if s2 <= 0.0 {
    return 1.0;
  }

  let mut m = Vec::with_capacity(n);
  for i in 0..n {
    let p = (i as f64 + 1.0 - 0.375) / (n_f + 0.25);
    m.push(ndtri(p));
  }
  let m_norm = m.iter().map(|v| v * v).sum::<f64>().sqrt();
  if m_norm <= 0.0 {
    return 1.0;
  }

  let num = m
    .iter()
    .zip(sorted.iter())
    .map(|(mi, xi)| (mi / m_norm) * xi)
    .sum::<f64>();
  (num * num / s2).clamp(0.0, 1.0)
}

/// Shapiro–Francia normality test with a bootstrap p-value; `Err` below 8 points, on a non-finite
/// or constant sample, and panics unless `0 < alpha < 1` and `bootstrap_samples >= 1`.
pub fn shapiro_francia_test(
  sample: ArrayView1<f64>,
  cfg: ShapiroFranciaConfig<impl SeedExt>,
) -> Result<ShapiroFranciaTest, StatsError> {
  assert_alpha(cfg.alpha);
  crate::input::assert_bootstrap_samples(cfg.bootstrap_samples);
  let sample = as_slice_or_copy(sample);
  validate(&sample, 8)?;

  reject_constant(&sample, "constant sample")?;
  let (mut obs, _) = about_mean(sample.to_vec());
  obs.sort_by(f64::nan_last);
  let obs_stat = shapiro_francia_statistic_sorted(&obs);

  let n = sample.len();
  let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&cfg.bootstrap_seed);
  let mut normal_draw = vec![0.0; n];

  let mut left_tail_hits = 0usize;
  for _ in 0..cfg.bootstrap_samples {
    normals.fill_slice(&mut normal_draw);
    normal_draw.sort_by(f64::nan_last);
    let w = shapiro_francia_statistic_sorted(&normal_draw);
    if w <= obs_stat {
      left_tail_hits += 1;
    }
  }

  let p_value = (left_tail_hits as f64 + 1.0) / (cfg.bootstrap_samples as f64 + 1.0);

  Ok(ShapiroFranciaTest {
    statistic: obs_stat,
    p_value: Some(p_value),
    critical_values: None,
    rejects_null: p_value < cfg.alpha,
  })
}

#[cfg(test)]
mod tests {
  use ndarray::ArrayView1;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::exp::SimdExp;
  use stochastic_rs_distributions::normal::SimdNormal;

  use super::ShapiroFranciaConfig;
  use super::shapiro_francia_test;
  use crate::StatsError;

  /// From a `Deterministic` seed: `fill_slice` draws from the distribution's own stream, so only
  /// the constructor's seed controls the data.
  fn normal_sample(seed: u64, n: usize) -> Vec<f64> {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(seed));
    let mut x = vec![0.0; n];
    dist.fill_slice(&mut x);
    x
  }

  #[test]
  fn shapiro_francia_accepts_normal_sample() {
    // A correct test rejects a true normal sample at rate `alpha`, and the SIMD stream differs by
    // platform: three independent seeds put a false failure near 1e-6 on any target.
    let best_p = [2718u64, 999, 42]
      .into_iter()
      .map(|seed| {
        let x = normal_sample(seed, 700);
        let cfg = ShapiroFranciaConfig {
          bootstrap_samples: 256,
          bootstrap_seed: Deterministic::new(7),
          ..ShapiroFranciaConfig::default()
        };
        shapiro_francia_test(ArrayView1::from(&x), cfg)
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
  fn shapiro_francia_rejects_skewed_sample() {
    let mut dist = SimdExp::<f64>::new(1.0).seeded(&Deterministic::new(11));
    let mut x = vec![0.0; 700];
    dist.fill_slice(&mut x);

    let cfg = ShapiroFranciaConfig {
      bootstrap_samples: 256,
      bootstrap_seed: Deterministic::new(11),
      ..ShapiroFranciaConfig::default()
    };
    let res = shapiro_francia_test(ArrayView1::from(&x), cfg).unwrap();
    assert!(
      res.rejects_null,
      "expected rejection for non-normal sample, got {res:?}"
    );
  }

  #[test]
  fn a_constant_sample_is_degenerate_data() {
    let x = [2.5; 10];
    assert_eq!(
      shapiro_francia_test(ArrayView1::from(&x), ShapiroFranciaConfig::default()).unwrap_err(),
      StatsError::DegenerateData("constant sample")
    );
  }
}
