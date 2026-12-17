//! Bid-ask spread estimators: Roll's from the serial covariance of price changes, the effective
//! spread from trades and mids, and Corwin–Schultz from daily highs and lows.
//!
//! Reference: Roll (1984), Journal of Finance 39(4), DOI 10.1111/j.1540-6261.1984.tb03897.x
//! Reference: Corwin & Schultz (2012), J. Finance 67(2), DOI 10.1111/j.1540-6261.2012.01729.x

use ndarray::ArrayView1;

use crate::traits::RealExt;

/// Roll's implicit spread $2\sqrt{\max(0, -\widehat{\mathrm{Cov}}(\Delta p_t, \Delta p_{t-1}))}$;
/// the covariance divides by the number of cross-product pairs, as in Roll (1984).
pub fn roll_spread<T: RealExt>(prices: ArrayView1<T>) -> T {
  let n = prices.len();
  if n < 3 {
    return T::zero();
  }
  // Keep the sum of rounded differences in tick order, including for strided prices.
  let mut sum = T::zero();
  for i in 1..n {
    sum += prices[i] - prices[i - 1];
  }
  let mean = sum / T::from_usize_(n - 1);
  let mut prev = prices[1] - prices[0] - mean;
  let mut cov = T::zero();
  for i in 2..n {
    let current = prices[i] - prices[i - 1] - mean;
    cov += current * prev;
    prev = current;
  }
  let cov = cov / T::from_usize_(n - 2);
  if cov >= T::zero() {
    return T::zero();
  }
  T::from_f64_fast(2.0) * (-cov).sqrt()
}

/// Realised effective spread $\frac{1}{N}\sum_i 2\\,|p_i - m_i|$, the round-trip cost, from
/// trade prices and the mid-quotes prevailing at the same ticks.
pub fn effective_spread<T: RealExt>(trade_price: ArrayView1<T>, mid: ArrayView1<T>) -> T {
  assert_eq!(
    trade_price.len(),
    mid.len(),
    "trade-price and mid series must have the same length"
  );
  let n = trade_price.len();
  if n == 0 {
    return T::zero();
  }
  let mut acc = T::zero();
  for i in 0..n {
    let d = trade_price[i] - mid[i];
    let absd = if d < T::zero() { -d } else { d };
    acc += T::from_f64_fast(2.0) * absd;
  }
  acc / T::from_usize_(n)
}

/// Corwin–Schultz spread averaged over consecutive day pairs; $\beta$ sums the two days'
/// squared log ranges and $\gamma$ is the squared log range of the 2-day high and low.
///
/// $$
/// S = \frac{2(e^\alpha-1)}{1+e^\alpha},
/// \quad
/// \alpha = \frac{\sqrt{2\beta}-\sqrt{\beta}}{3-2\sqrt 2} - \sqrt{\frac{\gamma}{3-2\sqrt 2}},
/// $$
pub fn corwin_schultz_spread<T: RealExt>(high: ArrayView1<T>, low: ArrayView1<T>) -> T {
  assert_eq!(high.len(), low.len(), "high and low must have equal length");
  let n = high.len();
  if n < 2 {
    return T::zero();
  }
  let three_minus_2sqrt2 = T::from_f64_fast(3.0 - 2.0 * std::f64::consts::SQRT_2);
  let two = T::from_f64_fast(2.0);
  let mut acc = T::zero();
  let mut count = 0usize;
  for t in 0..(n - 1) {
    let h_t = high[t];
    let l_t = low[t];
    let h_t1 = high[t + 1];
    let l_t1 = low[t + 1];
    if h_t <= T::zero() || l_t <= T::zero() || h_t1 <= T::zero() || l_t1 <= T::zero() {
      continue;
    }
    let ln_hl_t = (h_t / l_t).ln();
    let ln_hl_t1 = (h_t1 / l_t1).ln();
    let beta = ln_hl_t * ln_hl_t + ln_hl_t1 * ln_hl_t1;
    let h2 = if h_t > h_t1 { h_t } else { h_t1 };
    let l2 = if l_t < l_t1 { l_t } else { l_t1 };
    if h2 <= T::zero() || l2 <= T::zero() {
      continue;
    }
    let ln_hl_2 = (h2 / l2).ln();
    let gamma = ln_hl_2 * ln_hl_2;
    let alpha = ((two * beta).sqrt() - beta.sqrt()) / three_minus_2sqrt2
      - (gamma / three_minus_2sqrt2).sqrt();
    let exp_alpha = alpha.exp();
    let s = two * (exp_alpha - T::one()) / (T::one() + exp_alpha);
    acc += s;
    count += 1;
  }
  if count == 0 {
    T::zero()
  } else {
    acc / T::from_usize_(count)
  }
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

  fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
  }

  #[test]
  fn roll_matches_materialized_changes_for_short_and_strided_prices() {
    use ndarray::s;

    fn check<T: RealExt>(p: ArrayView1<T>) {
      let diffs = Array1::from_iter((1..p.len()).map(|i| p[i] - p[i - 1]));
      let expected = if diffs.len() < 2 {
        T::zero()
      } else {
        let mean =
          diffs.iter().copied().fold(T::zero(), |a, v| a + v) / T::from_usize_(diffs.len());
        let cov = (1..diffs.len()).fold(T::zero(), |a, i| {
          a + (diffs[i] - mean) * (diffs[i - 1] - mean)
        }) / T::from_usize_(diffs.len() - 1);
        if cov >= T::zero() {
          T::zero()
        } else {
          T::from_f64_fast(2.0) * (-cov).sqrt()
        }
      };
      assert_eq!(roll_spread(p), expected);
    }
    let p = Array1::from_shape_fn(67, |i| 100.0 + ((i * 43) % 79) as f64 * 1e-14);
    let q = Array1::from_shape_fn(67, |i| 100.0 + ((i * 43) % 79) as f32 * 1e-5);
    for n in [0, 1, 2, 3, 5, 17, 67] {
      check(p.slice(s![..n]));
      check(q.slice(s![..n]));
      check(p.slice(s![..n;-2]));
      check(q.slice(s![..n;-2]));
    }
    check(array![1e16, -1.0, -1e16, 3.0, 9.0, 0.01].view());
    assert!(roll_spread(array![1.0_f64, f64::NAN, 1.0].view()).is_nan());
  }

  #[test]
  fn roll_zero_when_no_bounce() {
    let p = array![100.0_f64, 100.5, 101.0, 101.5, 102.0];
    assert!(approx(roll_spread(p.view()), 0.0, 1e-12));
  }

  #[test]
  fn roll_recovers_known_spread_under_pure_bounce() {
    // Roll's standard error is about s/√(2n), 7e-4 at n = 10 000 and s = 0.10, so the 0.03
    // tolerance is some 40σ.
    let mid = 100.0_f64;
    let s = 0.10;
    let n = 10_000;
    let mut buy_sell = SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(11));
    let mut signs = vec![0.0_f64; n];
    buy_sell.fill_slice(&mut signs);
    let p = Array1::from_iter(signs.iter().map(|&z| {
      let sign = if z >= 0.0 { 1.0 } else { -1.0 };
      mid + 0.5 * s * sign
    }));
    let est = roll_spread(p.view());
    assert!(approx(est, s, 0.03));
  }

  #[test]
  fn effective_spread_matches_hand_average() {
    let p = array![100.05_f64, 99.95, 100.10, 99.90];
    let m = array![100.00_f64, 100.00, 100.00, 100.00];
    let est = effective_spread(p.view(), m.view());
    assert!(approx(est, (0.10 + 0.10 + 0.20 + 0.20) / 4.0, 1e-12));
  }

  #[test]
  fn corwin_schultz_finite_for_simple_path() {
    let h = array![101.0_f64, 102.0, 103.0, 102.5];
    let l = array![100.0_f64, 100.5, 101.0, 101.0];
    let s = corwin_schultz_spread(h.view(), l.view());
    assert!(s.is_finite());
  }

  #[test]
  fn corwin_schultz_zero_when_high_equals_low() {
    let h = array![100.0_f64, 100.0, 100.0];
    let l = array![100.0_f64, 100.0, 100.0];
    let s = corwin_schultz_spread(h.view(), l.view());
    assert!(approx(s, 0.0, 1e-12));
  }
}
