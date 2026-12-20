//! Rescaled-range Hurst estimator with the Anis–Lloyd (1976) bias correction.
//!
//! $$
//! \frac RS = \frac{\max_k Y_k - \min_k Y_k}{s},\quad Y_k = \sum_{i \le k}(X_i - \bar X),\qquad
//! \log\Bigl(\frac RS - E\Bigl\[\frac RS\Bigr\]_{iid} + \sqrt{\pi n_w / 2}\Bigr) \sim H \log n_w
//! $$
//!
//! $$
//! E\Bigl\[\frac RS\Bigr\]\_{iid} = \frac{n - \tfrac12}{n}\\,c\_n \sum\_{i=1}^{n-1}\sqrt{\frac{n-i}{i}},
//! \qquad c\_n = \frac{\Gamma((n-1)/2)}{\sqrt\pi\\,\Gamma(n/2)}\ (n \le 340),\qquad
//! c\_n = \sqrt{\frac{2}{n\pi}}\ (n > 340)
//! $$
//!
//! `R/S` averages the `⌊N / n_w⌋` chunks of a window, `s` a chunk's biased standard deviation.
//!
//! Reference: Hurst (1951), Trans. ASCE 116, 770–799, DOI: 10.1061/TACEAT.0006518
//! Reference: Anis & Lloyd (1976), Biometrika 63(1), 111–116, DOI: 10.1093/biomet/63.1.111
//! Reference: Weron (2002), Physica A 312, 285–299, DOI: 10.1016/S0378-4371(02)00961-5, §3.1

use ndarray::ArrayView1;
use stochastic_rs_distributions::special::ln_gamma;

use super::HurstDiagnostic;
use super::HurstEstimator;
use super::HurstFit;
use super::log_spaced_windows;
use super::to_f64_vec;
use super::weighted_linreg;
use crate::StatsError;
use crate::input::reject_constant;
use crate::stationarity::common::unit_scaled;
use crate::traits::FloatExt;

/// Rescaled-range Hurst estimator.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RescaledRange {
  /// Apply the Anis-Lloyd (1976) bias correction.
  pub anis_lloyd: bool,
  /// First-difference the input before estimation (default `true`): R/S is defined on stationary
  /// increments, so pass `false` only for a series that is already returns or noise.
  pub take_differences: bool,
  /// Smallest window in the log-log regression.
  pub min_window: usize,
  /// Largest window in the log-log regression (`None` → `N / 4`).
  pub max_window: Option<usize>,
  /// Number of log-spaced windows.
  pub n_windows: usize,
}

impl Default for RescaledRange {
  fn default() -> Self {
    Self {
      anis_lloyd: true,
      take_differences: true,
      min_window: 16,
      max_window: None,
      n_windows: 30,
    }
  }
}

impl RescaledRange {
  /// Estimates persistence from the scaling of the rescaled range.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Applies the Anis–Lloyd finite-sample correction to the rescaled range.
  #[must_use]
  pub fn with_anis_lloyd(mut self, anis_lloyd: bool) -> Self {
    self.anis_lloyd = anis_lloyd;
    self
  }

  /// Differences a walk before estimation. Use `false` for stationary increments.
  #[must_use]
  pub fn with_take_differences(mut self, take_differences: bool) -> Self {
    self.take_differences = take_differences;
    self
  }

  /// Sets the smallest window in the log-log regression.
  #[must_use]
  pub fn with_min_window(mut self, min_window: usize) -> Self {
    self.min_window = min_window;
    self
  }

  /// Caps the regression window. Pass `None` to choose it from the sample length.
  #[must_use]
  pub fn with_max_window(mut self, max_window: Option<usize>) -> Self {
    self.max_window = max_window;
    self
  }

  /// Sets the number of log-spaced window sizes to try.
  #[must_use]
  pub fn with_n_windows(mut self, n_windows: usize) -> Self {
    self.n_windows = n_windows;
    self
  }
}

impl<T: FloatExt> HurstEstimator<T> for RescaledRange {
  fn estimate(&self, x: ArrayView1<T>) -> Result<HurstFit<T>, StatsError> {
    let n = x.len();
    if self.min_window < 4 {
      return Err(StatsError::InvalidParameter {
        name: "min_window",
        value: self.min_window as f64,
        constraint: "min_window >= 4",
      });
    }
    if self.n_windows < 4 {
      return Err(StatsError::InvalidParameter {
        name: "n_windows",
        value: self.n_windows as f64,
        constraint: "n_windows >= 4",
      });
    }
    // The largest window, `max_window` or else `n / 4`, is capped at `n / 2` and must exceed
    // `min_window`.
    let per_window = if self.max_window.is_some() { 2 } else { 4 };
    let min_required = self
      .min_window
      .saturating_add(1)
      .saturating_mul(per_window)
      .max(self.min_window.max(8).saturating_mul(2));
    if n < min_required {
      return Err(StatsError::InsufficientData {
        needed: min_required,
        got: n,
      });
    }
    if let Some(max_window) = self.max_window
      && max_window <= self.min_window
    {
      return Err(StatsError::InvalidParameter {
        name: "max_window",
        value: max_window as f64,
        constraint: "max_window > min_window",
      });
    }
    let max_window = self.max_window.unwrap_or(n / 4).min(n / 2);
    let windows = log_spaced_windows(self.min_window, max_window, self.n_windows);
    if windows.len() < 2 {
      return Err(StatsError::DegenerateData("fewer than two valid scales"));
    }

    let xs_raw = to_f64_vec::<T>(x);
    reject_constant(&xs_raw, "constant series")?;
    let (xs_raw, _) = unit_scaled(xs_raw);
    let xs: Vec<f64> = if self.take_differences {
      xs_raw.windows(2).map(|w| w[1] - w[0]).collect()
    } else {
      xs_raw
    };
    let n_series = xs.len();
    let mut log_n = Vec::with_capacity(windows.len());
    let mut log_rs = Vec::with_capacity(windows.len());

    for &nw in &windows {
      let n_chunks = n_series / nw;
      if n_chunks == 0 {
        continue;
      }
      let mut rs_acc = 0.0;
      let mut rs_count = 0usize;
      for c in 0..n_chunks {
        let chunk = &xs[c * nw..(c + 1) * nw];
        if let Some(rs) = chunk_rs(chunk) {
          rs_acc += rs;
          rs_count += 1;
        }
      }
      if rs_count == 0 {
        continue;
      }
      let mut rs_mean = rs_acc / rs_count as f64;

      if self.anis_lloyd {
        let expected = expected_rs_iid(nw);
        let asymptotic = (std::f64::consts::PI * nw as f64 * 0.5).sqrt();
        rs_mean = rs_mean - expected + asymptotic;
        if rs_mean <= 0.0 {
          continue;
        }
      }
      log_n.push((nw as f64).ln());
      log_rs.push(rs_mean.ln());
    }

    if log_n.len() < 2 {
      return Err(StatsError::DegenerateData("fewer than two valid scales"));
    }

    let (slope, intercept, r_squared) =
      weighted_linreg(&log_n, &log_rs, None).ok_or(StatsError::Singular("log-log regression"))?;
    if !slope.is_finite() {
      return Err(StatsError::Singular("log-log regression"));
    }

    Ok(HurstFit {
      hurst: T::from_f64_fast(slope),
      std_err: None,
      nobs: n,
      diagnostic: HurstDiagnostic::LogLogRegression {
        slope: T::from_f64_fast(slope),
        intercept: T::from_f64_fast(intercept),
        r_squared: T::from_f64_fast(r_squared),
        log_scales: log_n.into_iter().map(T::from_f64_fast).collect(),
        log_stats: log_rs.into_iter().map(T::from_f64_fast).collect(),
      },
    })
  }
}

/// Single-chunk biased rescaled range.
fn chunk_rs(chunk: &[f64]) -> Option<f64> {
  let n = chunk.len();
  if n < 4 {
    return None;
  }
  let n_f = n as f64;
  let mean = chunk.iter().sum::<f64>() / n_f;
  let mut var = 0.0;
  for &v in chunk {
    var += (v - mean).powi(2);
  }
  var /= n_f;
  let std = var.sqrt();
  if !(std > 0.0 && std.is_finite()) {
    return None;
  }
  let mut acc = 0.0;
  let mut max = f64::NEG_INFINITY;
  let mut min = f64::INFINITY;
  for &v in chunk {
    acc += v - mean;
    if acc > max {
      max = acc;
    }
    if acc < min {
      min = acc;
    }
  }
  let r = max - min;
  if !(r > 0.0 && r.is_finite()) {
    return None;
  }
  Some(r / std)
}

/// Anis-Lloyd (1976) closed-form expectation `E[R/S | iid normal]`.
pub(crate) fn expected_rs_iid(n: usize) -> f64 {
  let pi = std::f64::consts::PI;
  let n_f = n as f64;
  let sum: f64 = (1..n).map(|i| ((n - i) as f64 / i as f64).sqrt()).sum();
  let prefactor = if n <= 340 {
    let ln_num = ln_gamma(0.5 * (n_f - 1.0));
    let ln_den = 0.5 * pi.ln() + ln_gamma(0.5 * n_f);
    (n_f - 0.5) / n_f * (ln_num - ln_den).exp()
  } else {
    (n_f - 0.5) / n_f * (2.0 / (n_f * pi)).sqrt()
  };
  prefactor * sum
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;
  use stochastic_rs_stochastic::process::fbm::Fbm;

  use super::*;
  use crate::traits::ProcessExt;

  #[test]
  fn expected_rs_table_match() {
    let r10 = expected_rs_iid(10);
    let r100 = expected_rs_iid(100);
    let r1000 = expected_rs_iid(1000);
    assert!(r10 > 1.5 && r10 < 4.5, "E[R/S](10) = {r10}");
    assert!(r100 > 9.0 && r100 < 13.5, "E[R/S](100) = {r100}");
    assert!(r1000 > 35.0 && r1000 < 42.0, "E[R/S](1000) = {r1000}");
  }

  #[test]
  fn anis_lloyd_corrects_iid_bias() {
    let n = 2048_usize;
    let mut normals = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(0x125));
    let mut x = vec![0.0_f64; n];
    normals.fill_slice(&mut x);
    let view = Array1::from_vec(x);

    // iid Gaussian is stationary noise — pass take_differences=false so
    // we don't antipersistent-ify it via first-diff
    let naive = RescaledRange {
      anis_lloyd: false,
      take_differences: false,
      ..Default::default()
    }
    .estimate(view.view())
    .expect("naive RS");
    let corrected = RescaledRange {
      anis_lloyd: true,
      take_differences: false,
      ..Default::default()
    }
    .estimate(view.view())
    .expect("corrected RS");

    // for iid the true H = 0.5; Anis-Lloyd should pull the estimate close
    assert!(
      (corrected.hurst - 0.5).abs() < 0.08,
      "AL corrected H={:.3} too far from 0.5 (naive={:.3})",
      corrected.hurst,
      naive.hurst,
    );
  }

  #[test]
  fn rs_matches_known_h_on_fbm() {
    let h = 0.7_f64;
    let m = 16;
    let mut acc = 0.0;
    for _ in 0..m {
      let fbm = Fbm::new(h, 8192, Some(1.0), Unseeded);
      let path = fbm.sample();
      let r = RescaledRange::default()
        .estimate(path.view())
        .expect("rs estimator");
      acc += r.hurst;
    }
    let h_est = acc / m as f64;
    assert!(
      (h_est - h).abs() < 0.08,
      "R/S H={h_est:.3}, expected {h:.3}"
    );
  }

  /// With `max_window` unset the largest window is `n / 4`, which must exceed `min_window`.
  #[test]
  fn the_window_range_folds_into_the_length_check() {
    let x = Array1::<f64>::linspace(0.0, 1.0, 40);
    assert_eq!(
      HurstEstimator::<f64>::estimate(&RescaledRange::default(), x.view()).unwrap_err(),
      StatsError::InsufficientData {
        needed: 68,
        got: 40
      }
    );
    let set = RescaledRange {
      max_window: Some(100),
      ..RescaledRange::default()
    };
    let short = Array1::<f64>::linspace(0.0, 1.0, 33);
    assert_eq!(
      HurstEstimator::<f64>::estimate(&set, short.view()).unwrap_err(),
      StatsError::InsufficientData {
        needed: 34,
        got: 33
      }
    );
    let at_min = RescaledRange {
      max_window: Some(16),
      ..RescaledRange::default()
    };
    let long = Array1::<f64>::linspace(0.0, 1.0, 200);
    assert!(matches!(
      HurstEstimator::<f64>::estimate(&at_min, long.view()),
      Err(StatsError::InvalidParameter {
        name: "max_window",
        ..
      })
    ));
  }

  /// A bad window configuration is reported as such whatever the length, as in DFA.
  #[test]
  fn the_configuration_is_checked_before_the_length() {
    let short = Array1::<f64>::linspace(0.0, 1.0, 10);
    let narrow = RescaledRange {
      min_window: 2,
      ..RescaledRange::default()
    };
    assert_eq!(
      HurstEstimator::<f64>::estimate(&narrow, short.view()).unwrap_err(),
      StatsError::InvalidParameter {
        name: "min_window",
        value: 2.0,
        constraint: "min_window >= 4"
      }
    );
    let sparse = RescaledRange {
      n_windows: 2,
      ..RescaledRange::default()
    };
    assert!(matches!(
      HurstEstimator::<f64>::estimate(&sparse, short.view()),
      Err(StatsError::InvalidParameter {
        name: "n_windows",
        ..
      })
    ));
  }
}
