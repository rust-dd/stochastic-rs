//! Detrended fluctuation analysis (Peng et al. 1994): the log-log slope of the detrended profile.
//!
//! $$
//! Y(i) = \sum_{k \le i} (X_k - \bar X),\qquad
//! F^2(s) = \frac{1}{N_s}\sum_{v=1}^{N_s}\frac1s\sum_{i=1}^{s}\bigl(Y_v(i) - p_v(i)\bigr)^2,\qquad
//! \log F(s) \sim \alpha \log s
//! $$
//!
//! `p_v` is segment `v`'s degree-`order` fit; how `α` maps to `H` is on `assume_integrated`.
//!
//! Reference: Peng et al. (1994), Phys. Rev. E 49(2), 1685–1689, DOI: 10.1103/PhysRevE.49.1685
//! Reference: Kantelhardt et al. (2001), Physica A 295, 441–454, DOI: 10.1016/S0378-4371(01)00144-3

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use super::HurstDiagnostic;
use super::HurstEstimator;
use super::HurstFit;
use super::log_spaced_windows;
use super::to_f64_vec;
use super::weighted_linreg;
use crate::StatsError;
use crate::input::reject_constant;
use crate::stationarity::common::about_mean;
use crate::traits::FloatExt;

/// Detrended fluctuation analysis Hurst estimator.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Dfa {
  /// Polynomial detrending order (1 = linear, 2 = quadratic, …).
  pub order: usize,
  /// Smallest window in the log-log regression (default 8).
  pub min_window: usize,
  /// Largest window in the log-log regression (`None` → `N / 4`).
  pub max_window: Option<usize>,
  /// Number of log-spaced windows.
  pub n_windows: usize,
  /// Segment overlap, in `[0, 1)`.  `0.0` = no overlap (Peng 1994),
  /// `0.5` = 50% overlap (common refinement).
  pub overlap_pct: f64,
  /// `true`: the input is already an integrated, FBM-like walk and `H = α`; `false` (default): the
  /// estimator integrates it, and `H = α - 1` for `α > 1`, else `H = α`.
  pub assume_integrated: bool,
}

impl Default for Dfa {
  fn default() -> Self {
    Self {
      order: 1,
      min_window: 8,
      max_window: None,
      n_windows: 24,
      overlap_pct: 0.0,
      assume_integrated: false,
    }
  }
}

impl Dfa {
  /// Fits a polynomial of the given order to remove the trend in each window.
  #[must_use]
  pub fn new(order: usize) -> Self {
    Self {
      order,
      ..Self::default()
    }
  }

  /// Sets the polynomial degree for detrending within each window.
  #[must_use]
  pub fn with_order(mut self, order: usize) -> Self {
    self.order = order;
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

  /// Sets the fraction shared by adjacent windows, from zero up to but excluding one.
  #[must_use]
  pub fn with_overlap_pct(mut self, overlap_pct: f64) -> Self {
    self.overlap_pct = overlap_pct;
    self
  }

  /// Skips cumulative summation when the input is already a walk.
  #[must_use]
  pub fn with_assume_integrated(mut self, assume_integrated: bool) -> Self {
    self.assume_integrated = assume_integrated;
    self
  }
}

impl<T: FloatExt> HurstEstimator<T> for Dfa {
  fn estimate(&self, x: ArrayView1<T>) -> Result<HurstFit<T>, StatsError> {
    let n = x.len();
    if self.order < 1 {
      return Err(StatsError::InvalidParameter {
        name: "order",
        value: self.order as f64,
        constraint: "order >= 1",
      });
    }
    if !(0.0..1.0).contains(&self.overlap_pct) {
      return Err(StatsError::InvalidParameter {
        name: "overlap_pct",
        value: self.overlap_pct,
        constraint: "0.0 <= overlap_pct < 1.0",
      });
    }
    if self.min_window < self.order + 2 {
      return Err(StatsError::InvalidParameter {
        name: "min_window",
        value: self.min_window as f64,
        constraint: "min_window >= order + 2",
      });
    }
    // Unset, the largest window is `n / 4`, which must exceed `min_window`.
    let windows = self
      .min_window
      .saturating_add(usize::from(self.max_window.is_none()));
    let min_required = windows.saturating_mul(4).max(self.order.saturating_add(4));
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

    let xs = to_f64_vec::<T>(x);
    reject_constant(&xs, "constant series")?;
    let (mut profile, units) = about_mean(xs);
    let in_units = units[0].ln() + units[1].ln();
    if !self.assume_integrated {
      let mean = profile.iter().sum::<f64>() / profile.len() as f64;
      let mut acc = 0.0;
      for v in &mut profile {
        acc += *v - mean;
        *v = acc;
      }
    }

    let stride_for = |s: usize| -> usize {
      if self.overlap_pct <= 0.0 {
        s
      } else {
        ((s as f64) * (1.0 - self.overlap_pct)).round().max(1.0) as usize
      }
    };

    let mut log_s = Vec::with_capacity(windows.len());
    let mut log_f = Vec::with_capacity(windows.len());

    for &s in &windows {
      let stride = stride_for(s);
      if profile.len() < s {
        continue;
      }
      let n_segments = (profile.len() - s) / stride + 1;
      let Some(mut detrend) = Detrend::new(s, self.order) else {
        continue;
      };

      let mut f2_acc = 0.0_f64;
      let mut count = 0usize;
      for seg_idx in 0..n_segments {
        let start = seg_idx * stride;
        let segment = &profile[start..start + s];
        if let Some(rss) = detrend.rss(segment) {
          f2_acc += rss / s as f64;
          count += 1;
        }
      }
      if count == 0 {
        continue;
      }
      let f_s = (f2_acc / count as f64).sqrt();
      if !(f_s > 0.0 && f_s.is_finite()) {
        continue;
      }
      log_s.push((s as f64).ln());
      log_f.push(f_s.ln());
    }

    if log_s.len() < 2 {
      return Err(StatsError::DegenerateData("fewer than two valid scales"));
    }

    let (alpha, intercept, r_squared) =
      weighted_linreg(&log_s, &log_f, None).ok_or(StatsError::Singular("log-log regression"))?;
    if !alpha.is_finite() {
      return Err(StatsError::Singular("log-log regression"));
    }

    let h = if self.assume_integrated {
      alpha
    } else if alpha > 1.0 {
      alpha - 1.0
    } else {
      alpha
    };

    Ok(HurstFit {
      hurst: T::from_f64_fast(h),
      std_err: None,
      nobs: n,
      diagnostic: HurstDiagnostic::LogLogRegression {
        slope: T::from_f64_fast(alpha),
        intercept: T::from_f64_fast(intercept - in_units),
        r_squared: T::from_f64_fast(r_squared),
        log_scales: log_s.into_iter().map(T::from_f64_fast).collect(),
        log_stats: log_f
          .iter()
          .map(|f| T::from_f64_fast(f - in_units))
          .collect(),
      },
    })
  }
}

// Each window length has one Vandermonde system. Replay its row operations on each
// right-hand side to preserve the rounding of the pivoted Gauss-Jordan solve.
struct Detrend {
  swaps: Vec<usize>,
  steps: Array2<f64>,
  coefficients: Array1<f64>,
}

impl Detrend {
  fn new(len: usize, order: usize) -> Option<Self> {
    let n = order + 1;
    let mut moments = Array1::<f64>::zeros(2 * n - 1);
    for t in 0..len {
      let mut power = 1.0;
      for moment in &mut moments {
        *moment += power;
        power *= t as f64;
      }
    }
    let mut a = Array2::from_shape_fn((n, n), |(j, k)| moments[j + k]);
    let mut swaps = Vec::with_capacity(n);
    let mut steps = Array2::zeros((n, n));
    for i in 0..n {
      let mut row = i;
      for k in i + 1..n {
        if a[[k, i]].abs() > a[[row, i]].abs() {
          row = k;
        }
      }
      let pivot = a[[row, i]];
      if pivot.abs() < 1e-12 {
        return None;
      }
      swaps.push(row);
      steps[[i, i]] = pivot;
      for j in 0..n {
        a.swap((i, j), (row, j));
        a[[i, j]] /= pivot;
      }
      for k in 0..n {
        if k != i {
          let factor = a[[k, i]];
          steps[[i, k]] = factor;
          if factor != 0.0 {
            for j in 0..n {
              a[[k, j]] -= factor * a[[i, j]];
            }
          }
        }
      }
    }
    Some(Self {
      swaps,
      steps,
      coefficients: Array1::zeros(n),
    })
  }

  fn rss(&mut self, segment: &[f64]) -> Option<f64> {
    let b = self.coefficients.as_slice_mut().unwrap();
    b.fill(0.0);
    for (t, &y) in segment.iter().enumerate() {
      let mut power = 1.0;
      for c in b.iter_mut() {
        *c += y * power;
        power *= t as f64;
      }
    }
    for (i, &row) in self.swaps.iter().enumerate() {
      b.swap(i, row);
      b[i] /= self.steps[[i, i]];
      for k in 0..b.len() {
        let factor = self.steps[[i, k]];
        if k != i && factor != 0.0 {
          b[k] -= factor * b[i];
        }
      }
    }

    let mut rss = 0.0;
    for (t, &y) in segment.iter().enumerate() {
      let mut fit = 0.0;
      let mut power = 1.0;
      for &c in b.iter() {
        fit += c * power;
        power *= t as f64;
      }
      let r = y - fit;
      rss += r * r;
    }
    rss.is_finite().then_some(rss)
  }
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use stochastic_rs_core::simd_rng::Unseeded;
  use stochastic_rs_stochastic::process::fbm::Fbm;

  use super::*;
  use crate::traits::ProcessExt;

  #[test]
  fn dfa_matches_known_h_on_fbm() {
    let h = 0.7_f64;
    let m = 16;
    let mut acc = 0.0;
    for _ in 0..m {
      let fbm = Fbm::new(h, 8192, Some(1.0), Unseeded);
      let path = fbm.sample();
      let r = Dfa {
        assume_integrated: true,
        ..Default::default()
      }
      .estimate(path.view())
      .expect("dfa");
      acc += r.hurst;
    }
    let h_est = acc / m as f64;
    assert!(
      (h_est - h).abs() < 0.08,
      "DFA-1 H={h_est:.3}, expected {h:.3}"
    );
  }

  #[test]
  fn dfa_quadratic_detrending_works() {
    let h = 0.3_f64;
    let m = 16;
    let mut acc = 0.0;
    for _ in 0..m {
      let fbm = Fbm::new(h, 8192, Some(1.0), Unseeded);
      let path = fbm.sample();
      let r = Dfa {
        order: 2,
        assume_integrated: true,
        ..Default::default()
      }
      .estimate(path.view())
      .expect("dfa-2");
      acc += r.hurst;
    }
    let h_est = acc / m as f64;
    assert!(
      (h_est - h).abs() < 0.10,
      "DFA-2 H={h_est:.3}, expected {h:.3}"
    );
  }

  #[test]
  fn detrend_constant_segment_zero_rss() {
    let seg = vec![3.0_f64; 16];
    let rss = Detrend::new(seg.len(), 1).unwrap().rss(&seg).unwrap();
    assert!(
      rss.abs() < 1e-10,
      "constant detrend should leave 0 rss, got {rss}"
    );
  }

  #[test]
  fn detrend_linear_segment_zero_rss() {
    let seg: Vec<f64> = (0..16).map(|i| 2.0 + 0.5 * i as f64).collect();
    let rss = Detrend::new(seg.len(), 1).unwrap().rss(&seg).unwrap();
    assert!(
      rss.abs() < 1e-10,
      "linear detrend should leave 0 rss, got {rss}"
    );
  }

  #[test]
  fn the_window_range_folds_into_the_length_check() {
    let x = Array1::<f64>::linspace(0.0, 1.0, 34);
    assert_eq!(
      HurstEstimator::<f64>::estimate(&Dfa::default(), x.view()).unwrap_err(),
      StatsError::InsufficientData {
        needed: 36,
        got: 34
      }
    );
    let at_min = Dfa {
      max_window: Some(8),
      ..Dfa::default()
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

  #[test]
  fn reused_factors_remove_the_polynomial_from_each_new_segment() {
    // The fourth difference is orthogonal to every polynomial through degree three.
    let mut detrend = Detrend::new(17, 3).unwrap();
    for amplitude in [1.0, 0.0, -0.5, 2.0] {
      let segment = Array1::from_shape_fn(17, |i| {
        let t = i as f64;
        let noise = [1.0, -4.0, 6.0, -4.0, 1.0].get(i).copied().unwrap_or(0.0);
        4.0 - t + 0.75 * t * t + 0.125 * t * t * t + amplitude * noise
      });
      let rss = detrend.rss(segment.as_slice().unwrap()).unwrap();
      assert!((rss - 70.0 * amplitude * amplitude).abs() < 1e-10);
    }
  }
}
