//! Changepoint detection: Page's two-sided CUSUM for a mean shift, and PELT.
//!
//! PELT is quadratic in the worst case and linear in expectation under Killick et al.'s assumptions.
//!
//! Reference: Page (1954), Biometrika 41(1/2), 100-115, DOI: 10.2307/2333009
//! Reference: Killick et al. (2012), JASA 107(500), 1590-1598, DOI: 10.1080/01621459.2012.737745

use ndarray::Array1;
use ndarray::ArrayView1;

use crate::StatsError;
use crate::input::as_slice_or_copy;
use crate::input::validate_view;
use crate::stationarity::common::centred;
use crate::stationarity::common::checked_deviations;
use crate::traits::FloatExt;

/// Result of a CUSUM control-chart pass.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ChangepointCusumResult {
  /// Upper-side CUSUM statistic $S_t^+$.
  pub upper: Array1<f64>,
  /// Lower-side CUSUM statistic $S_t^-$.
  pub lower: Array1<f64>,
  /// Indices `t` at which $S_t^+ > h$ or $S_t^- < -h$.
  pub alarms: Vec<usize>,
}

/// Two-sided CUSUM chart, reference `k` (half the smallest shift, in sds) and threshold `h`; `Err`
/// below 2 points, on a non-finite or constant series; panics unless `k` and `h` are finite, ≥ 0.
pub fn cusum<T: FloatExt>(
  series: ArrayView1<T>,
  k: f64,
  h: f64,
) -> Result<ChangepointCusumResult, StatsError> {
  assert!(
    k.is_finite() && k >= 0.0,
    "k must satisfy `k.is_finite() && k >= 0.0`, got k = {k:?}"
  );
  assert!(
    h.is_finite() && h >= 0.0,
    "h must satisfy `h.is_finite() && h >= 0.0`, got h = {h:?}"
  );
  let y = as_slice_or_copy(series);
  let x = checked_deviations(&y)?;
  let n = x.len();
  let mean = x.iter().sum::<f64>() / n as f64;
  let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
  let sd = var.sqrt();
  // Each deviation is consumed once, just before its slot holds the upper statistic.
  let mut upper = Array1::from_vec(x);
  let mut lower = Array1::<f64>::zeros(n);
  let mut alarms = Vec::new();
  let mut s_plus = 0.0;
  let mut s_minus = 0.0;
  for i in 0..n {
    let z = (upper[i] - mean) / sd;
    s_plus = (s_plus + z - k).max(0.0);
    s_minus = (s_minus + z + k).min(0.0);
    upper[i] = s_plus;
    lower[i] = s_minus;
    if s_plus > h || s_minus < -h {
      alarms.push(i);
    }
  }
  Ok(ChangepointCusumResult {
    upper,
    lower,
    alarms,
  })
}

/// Result of a PELT pass.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PeltResult {
  /// Sorted changepoint indices (exclusive end of each segment, except the
  /// last which is `n`).
  pub changepoints: Vec<usize>,
  /// Total cost at the optimum.
  pub cost: f64,
}

/// PELT with the mean-shift cost $\sum_{t=a}^{b-1}(y_t - \bar y_{a:b})^2$ and `penalty` per change;
/// `Err` on no or a non-finite point, panics unless `penalty` is finite and `min_size >= 1`.
pub fn pelt<T: FloatExt>(
  series: ArrayView1<T>,
  penalty: f64,
  min_size: usize,
) -> Result<PeltResult, StatsError> {
  assert!(
    penalty.is_finite(),
    "penalty must satisfy `penalty.is_finite()`, got penalty = {penalty:?}"
  );
  assert!(
    min_size >= 1,
    "min_size must satisfy `min_size >= 1`, got min_size = {min_size:?}"
  );
  validate_view(series, 1)?;
  let n = series.len();
  // About the mean: `s₂ − s²/len` cancels at a level, which no segment's cost depends on.
  let values = centred(
    &series
      .iter()
      .map(|v| v.to_f64().unwrap())
      .collect::<Vec<_>>(),
  );
  let mut prefix = vec![0.0_f64; n + 1];
  let mut prefix_sq = vec![0.0_f64; n + 1];
  for (i, v) in values.into_iter().enumerate() {
    prefix[i + 1] = prefix[i] + v;
    prefix_sq[i + 1] = prefix_sq[i] + v * v;
  }
  let mut f = vec![f64::INFINITY; n + 1];
  let mut prev = vec![0_usize; n + 1];
  f[0] = -penalty;
  let mut candidates = Vec::new();
  for end in min_size..=n {
    // Admit a start only once its segment is long enough. The first segment starts at zero.
    let start = end - min_size;
    if start == 0 || start >= min_size {
      candidates.push((start, 0.0, usize::MAX));
    }
    let mut best = f64::INFINITY;
    let mut arg = 0usize;
    for (start, unpenalised, _) in &mut candidates {
      let start = *start;
      let s = prefix[end] - prefix[start];
      let s2 = prefix_sq[end] - prefix_sq[start];
      *unpenalised = f[start] + (s2 - s * s / (end - start) as f64);
      let cost = *unpenalised + penalty;
      if cost < best {
        best = cost;
        arg = start;
      }
    }
    f[end] = best;
    prev[end] = arg;
    // A start dominated at `end` can still win until a segment starting at `end` is legal.
    candidates.retain_mut(|(_, cost, expires)| {
      if *cost > best {
        *expires = (*expires).min(end + min_size);
      }
      *expires > end + 1
    });
  }
  let mut cps = Vec::new();
  let mut current = n;
  while current > 0 {
    let p = prev[current];
    if p > 0 {
      cps.push(p);
    }
    if p == current {
      break;
    }
    current = p;
  }
  cps.reverse();
  Ok(PeltResult {
    changepoints: cps,
    cost: f[n],
  })
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use ndarray::arr1;
  use ndarray::s;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  use super::*;

  #[test]
  fn cusum_few_alarms_under_pure_noise() {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(5));
    let mut buf = vec![0.0_f64; 1_000];
    dist.fill_slice(&mut buf);
    let s = Array1::from(buf);
    let res = cusum(s.view(), 0.5, 8.0).unwrap();
    assert!(res.alarms.is_empty());
  }

  #[test]
  fn cusum_preserves_the_order_of_a_strided_view() {
    let y = arr1(&[1e200, f64::NAN, -1e200, f64::NAN, 1e199, f64::NAN, 3e199]);
    let view = y.slice(s![..;-2]);
    let copy = Array1::from_iter(view.iter().copied());
    let chart = cusum(view, 0.1, 0.5).unwrap();
    let expected = cusum(copy.view(), 0.1, 0.5).unwrap();
    assert_eq!(chart.alarms, expected.alarms);
    assert_eq!(
      chart.upper.mapv(f64::to_bits),
      expected.upper.mapv(f64::to_bits)
    );
    assert_eq!(
      chart.lower.mapv(f64::to_bits),
      expected.lower.mapv(f64::to_bits)
    );
  }

  #[test]
  fn cusum_checks_the_input_range_before_widening() {
    let pair = |steps| arr1(&[1.0, 1.0 + steps * f32::EPSILON]);
    assert_eq!(
      cusum(pair(4.0).view(), 0.5, 4.0).unwrap_err(),
      StatsError::DegenerateData("constant series")
    );
    assert!(cusum(pair(5.0).view(), 0.5, 4.0).is_ok());
  }

  #[test]
  fn cusum_reports_length_then_the_first_nonfinite_observation() {
    let y = arr1(&[f64::INFINITY, 0.0, f64::NEG_INFINITY, 0.0, 1.0]);
    assert_eq!(
      cusum(y.slice(s![..1]), 0.5, 4.0).unwrap_err(),
      StatsError::InsufficientData { needed: 2, got: 1 }
    );
    assert_eq!(
      cusum(y.slice(s![..;-2]), 0.5, 4.0).unwrap_err(),
      StatsError::InvalidObservation {
        index: 1,
        value: f64::NEG_INFINITY,
        constraint: "finite"
      }
    );
  }

  #[test]
  fn cusum_detects_mean_shift() {
    let mut dist = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(7));
    let mut buf = vec![0.0_f64; 500];
    dist.fill_slice(&mut buf);
    for v in buf.iter_mut().take(500).skip(250) {
      *v += 5.0;
    }
    let s = Array1::from(buf);
    let res = cusum(s.view(), 0.5, 4.0).unwrap();
    assert!(!res.alarms.is_empty());
  }

  #[test]
  fn pelt_no_changepoints_for_constant_series() {
    let s = Array1::<f64>::from_elem(100, 1.5);
    let res = pelt(s.view(), 5.0, 5).unwrap();
    assert!(res.changepoints.is_empty());
  }

  #[test]
  fn pelt_finds_changepoint_at_known_break() {
    let mut buf = Array1::<f64>::zeros(200);
    for i in 0..200 {
      buf[i] = if i < 100 { 0.0 } else { 5.0 };
    }
    let res = pelt(buf.view(), 1.0, 5).unwrap();
    assert!(!res.changepoints.is_empty());
    assert!(
      res
        .changepoints
        .iter()
        .any(|&cp| (cp as i64 - 100).abs() <= 5)
    );
  }

  #[test]
  fn cusum_rejects_a_constant_series() {
    assert_eq!(
      cusum(Array1::<f64>::from_elem(50, 1.5).view(), 0.5, 4.0).unwrap_err(),
      StatsError::DegenerateData("constant series")
    );
  }

  #[test]
  fn pelt_preserves_ties_and_the_minimum_segment_length() {
    let data = ndarray::array![0.0, 0.0, 4.0, 4.0, 0.0, 0.0];
    let split = pelt(data.view(), 1.0, 2).unwrap();
    assert_eq!(split.changepoints, [2, 4]);
    assert!((split.cost - 2.0).abs() < 1e-13);
    let joined = pelt(data.view(), 1.0, 3).unwrap();
    assert!(joined.changepoints.is_empty());
    assert!((joined.cost - 64.0 / 3.0).abs() < 1e-13);
    let constant = Array1::from_elem(32, 1.0_f64);
    let tied = pelt(constant.view(), 0.0, 1).unwrap();
    assert!(tied.changepoints.is_empty());
    assert_eq!(tied.cost, 0.0);
    assert_eq!(pelt(constant.view(), 1.0, 33).unwrap().cost, f64::INFINITY);
  }

  fn optimal_cost(x: &[f64], penalty: f64, min_size: usize) -> f64 {
    let mut best = Array1::from_elem(x.len() + 1, f64::INFINITY);
    best[0] = -penalty;
    for end in min_size..=x.len() {
      for start in 0..=end - min_size {
        let segment = &x[start..end];
        let mean = segment.iter().sum::<f64>() / segment.len() as f64;
        let sse = segment.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        best[end] = best[end].min(best[start] + sse + penalty);
      }
    }
    best[x.len()]
  }

  #[test]
  fn pelt_keeps_a_start_until_its_replacement_is_feasible() {
    let x = ndarray::array![0.0, 1.0, 2.0, 2.0, 0.0];
    let fit = pelt(x.view(), 1.0, 2).unwrap();
    assert!(fit.changepoints.is_empty());
    assert_eq!(fit.cost, 4.0);
  }

  #[test]
  fn pelt_matches_unpruned_optimal_partitioning_on_short_series() {
    for n in 5..=9 {
      for mut code in 0..3_usize.pow(n) {
        let x = Array1::from_shape_fn(n as usize, |_| {
          let digit = code % 3;
          code /= 3;
          digit as f64
        });
        for min_size in 1..=3 {
          let expected = optimal_cost(x.as_slice().unwrap(), 1.0, min_size);
          let fit = pelt(x.view(), 1.0, min_size).unwrap();
          assert!(
            (fit.cost - expected).abs() < 1e-10,
            "{x:?} {min_size}: {fit:?} vs {expected}"
          );
        }
      }
    }
  }
}
