//! Geweke–Porter-Hudak (1983) log-periodogram regression for the fractional integration `d`.
//!
//! $$
//! I(\lambda_j) = \frac{1}{2\pi n}\Bigl|\sum_t Z_t e^{-i\lambda_j t}\Bigr|^2,\quad
//! \lambda_j = \frac{2\pi j}{n},\qquad
//! \log I(\lambda_j) = c - d \log\bigl(4\sin^2(\lambda_j/2)\bigr) + \varepsilon_j,\quad
//! j \le m = \lfloor n^\alpha \rfloor
//! $$
//!
//! $$
//! H = d + \tfrac12,\qquad \mathrm{SE}(\hat d) = \frac{\pi}{\sqrt{24 m}}
//! $$
//!
//! The first `m` frequencies enter, `α = 0.6` by default; the standard error is Hurvich–Deo's.
//!
//! Reference: Geweke & Porter-Hudak (1983), JTSA 4(4), 221–238, 10.1111/j.1467-9892.1983.tb00371.x

use std::f64::consts::PI;

use ndarray::ArrayView1;

use super::HurstDiagnostic;
use super::HurstEstimator;
use super::HurstFit;
use super::to_f64_vec;
use super::weighted_linreg;
use crate::StatsError;
use crate::input::reject_constant;
use crate::stationarity::common::unit_scaled;
use crate::traits::FloatExt;

/// GPH log-periodogram Hurst estimator.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Gph {
  /// Bandwidth exponent for `m = ⌊n^α⌋`; typical `α ∈ [0.5, 0.8]`.
  pub bandwidth_alpha: f64,
  /// First-difference the input before estimation: `true` for an FBM-like walk, `false` for a
  /// series that is already FGN-like noise.
  pub take_differences: bool,
}

impl Default for Gph {
  fn default() -> Self {
    Self {
      bandwidth_alpha: 0.6,
      take_differences: true,
    }
  }
}

impl Gph {
  /// Estimates memory by a regression on low-frequency periodogram ordinates.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Sets the exponent that determines the number of low Fourier frequencies.
  #[must_use]
  pub fn with_bandwidth_alpha(mut self, bandwidth_alpha: f64) -> Self {
    self.bandwidth_alpha = bandwidth_alpha;
    self
  }

  /// Differences a walk before estimation. Use `false` for stationary increments.
  #[must_use]
  pub fn with_take_differences(mut self, take_differences: bool) -> Self {
    self.take_differences = take_differences;
    self
  }
}

impl<T: FloatExt> HurstEstimator<T> for Gph {
  fn estimate(&self, x: ArrayView1<T>) -> Result<HurstFit<T>, StatsError> {
    if !(0.1..1.0).contains(&self.bandwidth_alpha) {
      return Err(StatsError::InvalidParameter {
        name: "bandwidth_alpha",
        value: self.bandwidth_alpha,
        constraint: "0.1 <= bandwidth_alpha < 1.0",
      });
    }
    let nobs = x.len();
    if nobs < 64 {
      return Err(StatsError::InsufficientData {
        needed: 64,
        got: nobs,
      });
    }

    let xs = to_f64_vec::<T>(x);
    reject_constant(&xs, "constant series")?;
    let (xs, unit) = unit_scaled(xs);
    let in_units = 2.0 * unit.ln();
    let series: Vec<f64> = if self.take_differences {
      xs.windows(2).map(|w| w[1] - w[0]).collect()
    } else {
      xs
    };
    let n = series.len();
    if n < 32 {
      return Err(StatsError::InsufficientData { needed: 32, got: n });
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let demeaned: Vec<f64> = series.iter().map(|v| *v - mean).collect();

    let m = ((n as f64).powf(self.bandwidth_alpha).floor() as usize)
      .max(8)
      .min(n / 2);
    if m < 4 {
      return Err(StatsError::DegenerateData(
        "fewer than four valid frequencies",
      ));
    }

    let mut log_freq = Vec::with_capacity(m);
    let mut log_periodogram = Vec::with_capacity(m);
    for j in 1..=m {
      let lambda = 2.0 * PI * (j as f64) / (n as f64);
      let mut cr = 0.0;
      let mut ci = 0.0;
      for (t, &v) in demeaned.iter().enumerate() {
        let phase = lambda * (t as f64);
        cr += v * phase.cos();
        ci += v * phase.sin();
      }
      let i_lambda = (cr * cr + ci * ci) / (2.0 * PI * n as f64);
      let sin_half = (lambda * 0.5).sin();
      let regressor = 4.0 * sin_half * sin_half;
      if !(i_lambda > 0.0 && regressor > 0.0 && i_lambda.is_finite()) {
        continue;
      }
      log_freq.push(regressor.ln());
      log_periodogram.push(i_lambda.ln());
    }
    if log_freq.len() < 4 {
      return Err(StatsError::DegenerateData(
        "fewer than four valid frequencies",
      ));
    }

    let m_used = log_freq.len();
    let (slope, intercept, r_squared) = weighted_linreg(&log_freq, &log_periodogram, None)
      .ok_or(StatsError::Singular("log-log regression"))?;
    if !slope.is_finite() {
      return Err(StatsError::Singular("log-log regression"));
    }
    let d = -slope;
    let h = d + 0.5;
    let std_err = PI / (24.0 * m_used as f64).sqrt();

    Ok(HurstFit {
      hurst: T::from_f64_fast(h),
      std_err: Some(T::from_f64_fast(std_err)),
      nobs,
      diagnostic: HurstDiagnostic::LogLogRegression {
        slope: T::from_f64_fast(slope),
        intercept: T::from_f64_fast(intercept - in_units),
        r_squared: T::from_f64_fast(r_squared),
        log_scales: log_freq.into_iter().map(T::from_f64_fast).collect(),
        log_stats: log_periodogram
          .iter()
          .map(|p| T::from_f64_fast(p - in_units))
          .collect(),
      },
    })
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Unseeded;
  use stochastic_rs_stochastic::process::fbm::Fbm;

  use super::*;
  use crate::traits::ProcessExt;

  #[test]
  fn gph_matches_known_h_on_fbm() {
    let h = 0.7_f64;
    let m_paths = 24;
    let mut acc = 0.0;
    for _ in 0..m_paths {
      let fbm = Fbm::new(h, 8192, Some(1.0), Unseeded);
      let path = fbm.sample();
      let r = Gph::default().estimate(path.view()).expect("gph");
      acc += r.hurst;
    }
    let h_est = acc / m_paths as f64;
    assert!(
      (h_est - h).abs() < 0.08,
      "GPH H={h_est:.3}, expected {h:.3}"
    );
  }

  #[test]
  fn gph_returns_finite_std_err() {
    let fbm = Fbm::new(0.5_f64, 4096, Some(1.0), Unseeded);
    let path = fbm.sample();
    let r = Gph::default().estimate(path.view()).expect("gph");
    let se = r.std_err.expect("std_err present");
    assert!(se > 0.0 && se < 1.0, "SE={se}");
  }

  #[test]
  fn gph_rejects_too_short() {
    let path = ndarray::Array1::<f64>::zeros(32);
    let r = Gph::default().estimate(path.view());
    assert!(matches!(r, Err(StatsError::InsufficientData { .. })));
  }
}
