//! Arbitrage-free conditions for implied-volatility surfaces; the butterfly density (§2):
//!
//! $$
//! g(k)=\Bigl(1-\frac{k\\,w\'(k)}{2\\,w(k)}\Bigr)^2
//!     -\frac{w\'(k)^2}{4}\Bigl(\frac{1}{w(k)}+\frac{1}{4}\Bigr)
//!     +\frac{w\'\'(k)}{2}
//! $$
//!
//! Butterfly-free iff `g(k) ≥ 0`, calendar-free iff `∂_t w ≥ 0`; Lee: `limsup w(k)/|k| ≤ 2`.
//! Reference: Gatheral & Jacquier (2012), arXiv:1204.0646
//! Reference: Lee (2004), Math. Finance 14(3), 469–480

use super::ssvi::SsviParams;
use super::svi::SviRawParams;
use crate::traits::RealExt;

/// Butterfly arbitrage density $g(k)$ at point $k$.
///
/// $$
/// g(k) = \Bigl(1 - \frac{k\\,w\'(k)}{2\\,w(k)}\Bigr)^2
///     - \frac{w\'(k)^2}{4}\Bigl(\frac{1}{w(k)} + \frac{1}{4}\Bigr)
///     + \frac{w\'\'(k)}{2}
/// $$
#[inline]
pub fn butterfly_density_at<T: RealExt>(k: T, w: T, w_prime: T, w_double_prime: T) -> T {
  if !w.is_finite() || w <= T::zero() {
    return T::nan();
  }
  let half = T::from_f64_fast(0.5);
  let quarter = T::from_f64_fast(0.25);
  let two = T::from_f64_fast(2.0);
  let one = T::one();

  let p = one - k * w_prime / (two * w);
  p * p - quarter * w_prime * w_prime * (one / w + quarter) + half * w_double_prime
}

fn check_density<T: RealExt>(ks: &[T], density: impl Fn(T) -> T) -> (bool, T) {
  let mut min_g = T::infinity();
  for &k in ks {
    let g = density(k);
    if !k.is_finite() || !g.is_finite() {
      return (false, T::nan());
    }
    if g < min_g {
      min_g = g;
    }
  }
  (min_g >= T::zero(), min_g)
}

/// Return the SVI butterfly verdict and minimum density. An empty grid gives
/// `(true, +∞)`. Invalid parameters or observations on a nonempty grid give `(false, NaN)`.
pub fn check_butterfly_svi<T: RealExt>(params: &SviRawParams<T>, ks: &[T]) -> (bool, T) {
  if !ks.is_empty() && !params.is_admissible() {
    return (false, T::nan());
  }
  check_density(ks, |k| {
    butterfly_density_at(
      k,
      params.total_variance(k),
      params.w_prime(k),
      params.w_double_prime(k),
    )
  })
}

/// SSVI butterfly check at ATM variance θ, with the same verdicts as [`check_butterfly_svi`].
pub fn check_butterfly_ssvi<T: RealExt>(params: &SsviParams<T>, theta: T, ks: &[T]) -> (bool, T) {
  if !ks.is_empty() && (!params.has_valid_parameters() || !theta.is_finite() || theta <= T::zero())
  {
    return (false, T::nan());
  }
  check_density(ks, |k| {
    butterfly_density_at(
      k,
      params.total_variance(k, theta),
      params.w_prime_k(k, theta),
      params.w_double_prime_k(k, theta),
    )
  })
}

/// Calendar-spread check `∂_t w(k, t) ≥ 0` over the grid; returns `(is_free, worst_violation)`.
pub fn check_calendar_spread(
  total_variance: ndarray::ArrayView2<f64>,
  maturities: &[f64],
) -> (bool, f64) {
  let nt = maturities.len();
  let nk = total_variance.ncols();
  let mut worst = f64::INFINITY;

  for j in 1..nt {
    let dt = maturities[j] - maturities[j - 1];
    if dt <= 0.0 {
      continue;
    }
    for i in 0..nk {
      let dw = total_variance[[j, i]] - total_variance[[j - 1, i]];
      if dw.is_finite() && dw < worst {
        worst = dw;
      }
    }
  }

  (worst >= 0.0, worst)
}

/// Roger Lee moment formula asymptotic slope bounds.
///
/// Returns `(right_slope, left_slope)` estimated from the outermost points.
pub fn lee_moment_slopes<T: RealExt>(ks: &[T], ws: &[T]) -> (T, T) {
  assert!(
    ks.len() >= 2,
    "ks must satisfy `ks.len() >= 2`, got ks.len() = {}",
    ks.len()
  );
  let n = ks.len();
  let zero = T::zero();

  let right_slope = if ks[n - 1] > zero {
    ws[n - 1] / ks[n - 1]
  } else {
    zero
  };

  let left_slope = if ks[0] < zero {
    ws[0] / ks[0].abs()
  } else {
    zero
  };

  (right_slope, left_slope)
}

/// Check whether wing slopes satisfy Roger Lee bounds ($\leq 2$).
pub fn check_lee_bounds<T: RealExt>(ks: &[T], ws: &[T]) -> bool {
  let (right, left) = lee_moment_slopes(ks, ws);
  let two = T::from_f64_fast(2.0);
  let eps = T::from_f64_fast(1e-10);
  right <= two + eps && left <= two + eps
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn butterfly_admissible_svi() {
    let p = SviRawParams::<f64>::new(0.04, 0.2, -0.3, 0.0, 0.3);
    let ks: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.05).collect();
    let (free, min_g) = check_butterfly_svi(&p, &ks);
    assert!(
      free,
      "admissible SVI should be butterfly-free, min_g={min_g}"
    );
  }

  #[test]
  fn butterfly_admissible_ssvi() {
    let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
    assert!(p.satisfies_no_butterfly_condition());

    let ks: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.05).collect();
    let (free, min_g) = check_butterfly_ssvi(&p, 0.04, &ks);
    assert!(
      free,
      "SSVI with η(1+|ρ|)≤2 should be butterfly-free, min_g={min_g}"
    );
  }

  #[test]
  fn lee_bounds_svi() {
    let p = SviRawParams::<f64>::new(0.04, 0.2, -0.3, 0.0, 0.3);
    let ks: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.1).collect();
    let ws: Vec<f64> = ks.iter().map(|&k| p.total_variance(k)).collect();
    assert!(check_lee_bounds(&ks, &ws));
  }

  #[test]
  fn calendar_spread_increasing_theta() {
    let p = SsviParams::<f64>::new(-0.3, 0.5, 0.5);
    let thetas = [0.02, 0.04, 0.08];
    let ks: Vec<f64> = (-10..=10).map(|i| i as f64 * 0.1).collect();

    let mut surface = ndarray::Array2::<f64>::zeros((thetas.len(), ks.len()));
    for (j, &theta) in thetas.iter().enumerate() {
      for (i, &k) in ks.iter().enumerate() {
        surface[[j, i]] = p.total_variance(k, theta);
      }
    }

    let maturities = [0.25, 0.50, 1.0];
    let (free, _worst) = check_calendar_spread(surface.view(), &maturities);
    assert!(free, "increasing thetas should be calendar-spread free");
  }

  #[test]
  fn butterfly_checks_distinguish_an_empty_grid_from_invalid_samples() {
    let svi = SviRawParams::new(0.04, 0.2, -0.3, 0.0, 0.3);
    let ssvi = SsviParams::new(-0.3, 0.5, 0.5);
    assert_eq!(check_butterfly_svi(&svi, &[]), (true, f64::INFINITY));
    assert_eq!(
      check_butterfly_ssvi(&ssvi, 0.04, &[]),
      (true, f64::INFINITY)
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      for grid in [&[bad][..], &[0.0, bad], &[bad, 0.0]] {
        for (free, g) in [
          check_butterfly_svi(&svi, grid),
          check_butterfly_ssvi(&ssvi, 0.04, grid),
        ] {
          assert!(!free && g.is_nan());
        }
        assert!(!svi.is_butterfly_arb_free(grid));
      }
      let mut invalid = svi;
      invalid.m = bad;
      assert!(!invalid.is_admissible());
      assert!(!invalid.project_with_butterfly_check(&[0.0]));
      assert!(!svi.is_butterfly_arb_free_with_tol(&[0.0], bad));
      assert!(!check_butterfly_ssvi(&SsviParams::new(-0.3, 0.5, bad), 0.04, &[0.0]).0);
    }
    for w in [-0.1, 0.0, f64::INFINITY] {
      let flat = SviRawParams::new(w, 0.0, 0.0, 0.0, 0.3);
      let (free, g) = check_butterfly_svi(&flat, &[0.0]);
      assert!(!free && g.is_nan());
      assert!(!flat.is_butterfly_arb_free(&[0.0]));
    }
  }
}
