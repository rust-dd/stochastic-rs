//! Veitch–Abry (1999) wavelet Hurst estimator: a weighted regression of detail energies on scale.
//!
//! $$
//! \mu_j = \frac{1}{N_j}\sum_k d_{j,k}^2,\qquad
//! g_j = \frac{\psi(N_j/2) - \ln(N_j/2)}{\ln 2},\qquad
//! \log_2\mu_j - g_j \sim \mathrm{slope}\cdot j + c,\quad w_j = \frac{N_j(\ln 2)^2}{2}
//! $$
//!
//! $$
//! H = \frac{\mathrm{slope} + 1}{2},\qquad
//! \mathrm{SE}(H) = \frac12\sqrt{\frac{2}{\sum_j w_j}}
//! $$
//!
//! `d_{j,k}` are periodic Daubechies-4 DWT details; `g_j` is Eq. 21's bias under Gaussianity.
//!
//! Reference: Veitch & Abry (1999), IEEE Trans. Inf. Theory 45(3), 878–897, DOI: 10.1109/18.761330
//! Reference: Abry et al. (2003), Theory and Applications of Long-Range Dependence, 527–556

use std::f64::consts::LN_2;

use ndarray::ArrayView1;
use stochastic_rs_distributions::special::digamma;

use super::HurstDiagnostic;
use super::HurstEstimator;
use super::HurstFit;
use super::to_f64_vec;
use super::weighted_linreg;
use crate::StatsError;
use crate::input::reject_constant;
use crate::stationarity::common::unit_scaled;
use crate::traits::FloatExt;

/// The Daubechies-4 scaling (low-pass) filter, `Σ hₖ = √2` and `Σ h²ₖ = 1`; not Brouste & Iacus's
/// high-pass [`super::variations::daubechies_coeffs`].
fn daubechies4_scaling() -> Vec<f64> {
  vec![
    0.482_962_913_144_534_1,
    0.836_516_303_737_807_9,
    0.224_143_868_042_013_4,
    -0.129_409_522_551_260_4,
  ]
}

/// Wavelet family used by [`Wavelet`].  Currently only Daubechies-4.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum WaveletKind {
  /// Four-coefficient Daubechies wavelet.
  Daubechies4,
}

/// Veitch–Abry wavelet Hurst estimator, defined on FGN-like input: `take_differences` (default
/// `true`) differences a walk first, and the slope maps as `H = (slope + 1) / 2` either way.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Wavelet {
  /// Filter family used to decompose the observed path.
  pub wavelet: WaveletKind,
  /// First-difference the input before estimation (set `false` when
  /// the input is already a stationary FGN-like series).
  pub take_differences: bool,
  /// Smallest dyadic scale included in the regression (1-based).
  pub j_min: usize,
  /// Largest dyadic scale (`None` → `⌊log₂ N⌋ - 2`).
  pub j_max: Option<usize>,
}

impl Default for Wavelet {
  fn default() -> Self {
    Self {
      wavelet: WaveletKind::Daubechies4,
      take_differences: true,
      j_min: 2,
      j_max: None,
    }
  }
}

impl Wavelet {
  /// Uses the default wavelet filter for the scale regression.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Selects the filter family for the dyadic decomposition.
  #[must_use]
  pub fn with_wavelet(mut self, wavelet: WaveletKind) -> Self {
    self.wavelet = wavelet;
    self
  }

  /// Differences a walk before estimation. Use `false` for stationary increments.
  #[must_use]
  pub fn with_take_differences(mut self, take_differences: bool) -> Self {
    self.take_differences = take_differences;
    self
  }

  /// Sets the first dyadic level included in the regression, counting from one.
  #[must_use]
  pub fn with_j_min(mut self, j_min: usize) -> Self {
    self.j_min = j_min;
    self
  }

  /// Caps the dyadic levels in the regression. Pass `None` for the data-dependent limit.
  #[must_use]
  pub fn with_j_max(mut self, j_max: Option<usize>) -> Self {
    self.j_max = j_max;
    self
  }
}

impl<T: FloatExt> HurstEstimator<T> for Wavelet {
  fn estimate(&self, x: ArrayView1<T>) -> Result<HurstFit<T>, StatsError> {
    let nobs = x.len();
    if self.j_min < 1 {
      return Err(StatsError::InvalidParameter {
        name: "j_min",
        value: self.j_min as f64,
        constraint: "j_min >= 1",
      });
    }
    if let Some(j_max) = self.j_max
      && j_max <= self.j_min
    {
      return Err(StatsError::InvalidParameter {
        name: "j_max",
        value: j_max as f64,
        constraint: "j_max >= j_min + 1",
      });
    }
    // Scale `j` holds `⌊n / 2^j⌋` coefficients and a regression scale needs four, so scales `j_min`
    // and `j_min + 1` need `2^(j_min + 3)` points after differencing.
    let levels_needed = u32::try_from(self.j_min.saturating_add(3))
      .ok()
      .and_then(|shift| 1usize.checked_shl(shift))
      .unwrap_or(usize::MAX);
    let needed = levels_needed
      .saturating_add(usize::from(self.take_differences))
      .max(64);
    if nobs < needed {
      return Err(StatsError::InsufficientData { needed, got: nobs });
    }

    let signal_raw = to_f64_vec::<T>(x);
    reject_constant(&signal_raw, "constant series")?;
    let (signal_raw, unit) = unit_scaled(signal_raw);
    let in_units = 2.0 * unit.log2();
    let signal: Vec<f64> = if self.take_differences {
      signal_raw.windows(2).map(|w| w[1] - w[0]).collect()
    } else {
      signal_raw
    };
    let n_series = signal.len();
    let (h_filter, g_filter) = match self.wavelet {
      WaveletKind::Daubechies4 => qmf_from_low(&daubechies4_scaling()),
    };

    let max_levels = (n_series as f64).log2().floor() as usize;
    let j_cap = self
      .j_max
      .unwrap_or(max_levels.saturating_sub(2))
      .min(max_levels);

    let levels = pyramidal_dwt(&signal, &h_filter, &g_filter, j_cap);
    if levels.len() < 2 {
      return Err(StatsError::DegenerateData("fewer than two valid scales"));
    }

    let mut log_j = Vec::with_capacity(levels.len());
    let mut log_mu_corr = Vec::with_capacity(levels.len());
    let mut weights = Vec::with_capacity(levels.len());

    for (idx, detail) in levels.iter().enumerate() {
      let j = idx + 1;
      if j < self.j_min || j > j_cap {
        continue;
      }
      let n_j = detail.len();
      if n_j < 4 {
        break;
      }
      let mu_j: f64 = detail.iter().map(|d| d * d).sum::<f64>() / n_j as f64;
      if !(mu_j > 0.0 && mu_j.is_finite()) {
        continue;
      }
      let nj_half = (n_j as f64) * 0.5;
      let g_j = (digamma(nj_half) - nj_half.ln()) / LN_2;
      let y_j = mu_j.log2() - g_j;
      let w_j = (n_j as f64) * LN_2 * LN_2 * 0.5;

      log_j.push(j as f64);
      log_mu_corr.push(y_j);
      weights.push(w_j);
    }

    if log_j.len() < 2 {
      return Err(StatsError::DegenerateData("fewer than two valid scales"));
    }

    let (slope, intercept, r_squared) = weighted_linreg(&log_j, &log_mu_corr, Some(&weights))
      .ok_or(StatsError::Singular("log-log regression"))?;
    if !slope.is_finite() {
      return Err(StatsError::Singular("log-log regression"));
    }

    // After (optional) differencing the series is FGN-like with
    // slope = 2H − 1, hence H = (slope + 1) / 2.
    let h = 0.5 * (slope + 1.0);
    let w_sum: f64 = weights.iter().sum();
    let std_err = if w_sum > 0.0 {
      Some((2.0 / w_sum).sqrt() * 0.5)
    } else {
      None
    };

    Ok(HurstFit {
      hurst: T::from_f64_fast(h),
      std_err: std_err.map(T::from_f64_fast),
      nobs,
      diagnostic: HurstDiagnostic::LogLogRegression {
        slope: T::from_f64_fast(slope),
        intercept: T::from_f64_fast(intercept - in_units),
        r_squared: T::from_f64_fast(r_squared),
        log_scales: log_j.into_iter().map(T::from_f64_fast).collect(),
        log_stats: log_mu_corr
          .iter()
          .map(|m| T::from_f64_fast(m - in_units))
          .collect(),
      },
    })
  }
}

/// Quadrature-mirror filter pair from a low-pass scaling filter.
/// Returns `(h, g)` where `g[k] = (-1)^k · h[L-1-k]`.
fn qmf_from_low(h: &[f64]) -> (Vec<f64>, Vec<f64>) {
  let l = h.len();
  let mut g = vec![0.0_f64; l];
  for k in 0..l {
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    g[k] = sign * h[l - 1 - k];
  }
  (h.to_vec(), g)
}

/// Pyramidal DWT with periodic boundary: one detail vector per scale `j = 1..=max_levels`, or
/// until the working vector is shorter than the filter.
pub(crate) fn pyramidal_dwt(
  signal: &[f64],
  h_filter: &[f64],
  g_filter: &[f64],
  max_levels: usize,
) -> Vec<Vec<f64>> {
  let l = h_filter.len();
  let mut levels = Vec::with_capacity(max_levels);
  let mut current = signal.to_vec();
  for _ in 0..max_levels {
    let n = current.len();
    if n < l * 2 {
      break;
    }
    let n_half = n / 2;
    let mut low = vec![0.0_f64; n_half];
    let mut detail = vec![0.0_f64; n_half];
    for k in 0..n_half {
      for i in 0..l {
        let idx = (2 * k + i) % n;
        low[k] += h_filter[i] * current[idx];
        detail[k] += g_filter[i] * current[idx];
      }
    }
    levels.push(detail);
    current = low;
  }
  levels
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use stochastic_rs_core::simd_rng::Unseeded;
  use stochastic_rs_stochastic::noise::fgn::Fgn;
  use stochastic_rs_stochastic::process::fbm::Fbm;

  use super::*;
  use crate::traits::ProcessExt;

  #[test]
  fn wavelet_matches_known_h_on_fbm() {
    let h = 0.7_f64;
    let m = 16;
    let mut acc = 0.0;
    for _ in 0..m {
      let fbm = Fbm::new(h, 8192, Some(1.0), Unseeded);
      let path = fbm.sample();
      let r = Wavelet::default().estimate(path.view()).expect("wavelet");
      acc += r.hurst;
    }
    let h_est = acc / m as f64;
    assert!(
      (h_est - h).abs() < 0.08,
      "Wavelet H(FBM)={h_est:.3}, expected {h:.3}"
    );
  }

  #[test]
  fn wavelet_matches_known_h_on_fgn() {
    let h = 0.3_f64;
    let m = 16;
    let mut acc = 0.0;
    for _ in 0..m {
      let fgn = Fgn::new(h, 8192, Some(1.0), Unseeded);
      let incs = fgn.sample();
      let r = Wavelet {
        take_differences: false,
        ..Default::default()
      }
      .estimate(incs.view())
      .expect("wavelet fgn");
      acc += r.hurst;
    }
    let h_est = acc / m as f64;
    assert!(
      (h_est - h).abs() < 0.10,
      "Wavelet H(FGN)={h_est:.3}, expected {h:.3}"
    );
  }

  #[test]
  fn wavelet_returns_std_err() {
    let fbm = Fbm::new(0.5_f64, 4096, Some(1.0), Unseeded);
    let path = fbm.sample();
    let r = Wavelet::default().estimate(path.view()).expect("wavelet");
    let se = r.std_err.expect("std_err present");
    assert!(se > 0.0 && se < 1.0, "SE={se}");
  }

  #[test]
  fn a_scale_range_without_two_levels_is_invalid_parameter() {
    let x = Array1::<f64>::linspace(0.0, 1.0, 256);
    let narrow = Wavelet {
      j_max: Some(2),
      ..Wavelet::default()
    };
    assert_eq!(
      HurstEstimator::<f64>::estimate(&narrow, x.view()).unwrap_err(),
      StatsError::InvalidParameter {
        name: "j_max",
        value: 2.0,
        constraint: "j_max >= j_min + 1"
      }
    );
  }

  /// Scales `j_min` and `j_min + 1` need four coefficients each: `2^(j_min + 3)` differences.
  #[test]
  fn the_scale_range_folds_into_the_length_check() {
    let coarse = Wavelet {
      j_min: 4,
      ..Wavelet::default()
    };
    let x = Array1::from_iter((0..129).map(|t| (t as f64 * 0.7).sin() + 0.01 * t as f64));
    assert_eq!(
      HurstEstimator::<f64>::estimate(&coarse, x.slice(ndarray::s![..128])).unwrap_err(),
      StatsError::InsufficientData {
        needed: 129,
        got: 128
      }
    );
    assert!(HurstEstimator::<f64>::estimate(&coarse, x.view()).is_ok());
    let levels = Wavelet {
      take_differences: false,
      ..coarse
    };
    assert_eq!(
      HurstEstimator::<f64>::estimate(&levels, x.slice(ndarray::s![..127])).unwrap_err(),
      StatsError::InsufficientData {
        needed: 128,
        got: 127
      }
    );
    assert!(HurstEstimator::<f64>::estimate(&levels, x.slice(ndarray::s![..128])).is_ok());
  }
}
