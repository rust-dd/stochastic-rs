use super::params::SsviParams;
use crate::traits::RealExt;
use crate::vol_surface::arbitrage::valid_maturities;

/// Full SSVI volatility surface.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SsviSurface<T: RealExt> {
  /// Global SSVI parameters
  pub params: SsviParams<T>,
  pub(crate) thetas: Vec<T>,
  pub(crate) maturities: Vec<T>,
}

impl<T: RealExt> SsviSurface<T> {
  /// Pairs ATM total variances with maturities. Panics unless `thetas.len() == maturities.len()`.
  pub fn new(params: SsviParams<T>, thetas: Vec<T>, maturities: Vec<T>) -> Self {
    assert!(
      thetas.len() == maturities.len(),
      "maturities must satisfy `thetas.len() == maturities.len()`, got thetas.len() = {}, \
       maturities.len() = {}",
      thetas.len(),
      maturities.len()
    );
    Self {
      params,
      thetas,
      maturities,
    }
  }

  checked_inputs! {
    |p| Self::new(p.params, p.thetas, p.maturities);
    /// ATM total variance $\theta_t$ for each maturity (ascending in time)
    thetas: Vec<T> => with_thetas as [T],
    /// Maturities in years (ascending)
    maturities: Vec<T> => with_maturities as [T],
  }

  /// Evaluate total variance at $(k, T)$ by linearly interpolating $\theta(T)$.
  /// ATM variance stays flat outside the calibrated maturities.
  /// Negative or non-finite times give NaN for variance and volatility queries.
  pub fn total_variance(&self, k: T, t: T) -> T {
    let (theta, _) = self.theta_and_slope(t);
    self.params.total_variance(k, theta)
  }

  /// Evaluate implied volatility at $(k, T)$.
  pub fn implied_vol(&self, k: T, t: T) -> T {
    let w = self.total_variance(k, t);
    let zero = T::zero();
    if w > zero && t > zero {
      (w / t).sqrt()
    } else {
      T::nan()
    }
  }

  // At knots use the slope from the left, except at the first one where only
  // the right interval is calibrated. Use the same interval for value and slope.
  #[inline]
  fn theta_and_slope(&self, t: T) -> (T, T) {
    let n = self.maturities.len();
    if !t.is_finite() || t < T::zero() || n == 0 || self.thetas.len() != n {
      return (T::nan(), T::nan());
    }
    if n == 1 || t < self.maturities[0] {
      return (self.thetas[0], T::zero());
    }
    if t > self.maturities[n - 1] {
      return (self.thetas[n - 1], T::zero());
    }

    let hi = self.maturities.partition_point(|&m| m < t).clamp(1, n - 1);
    let lo = hi - 1;
    let dt = self.maturities[hi] - self.maturities[lo];
    let alpha = (t - self.maturities[lo]) / dt;
    let theta = self.thetas[lo] * (T::one() - alpha) + self.thetas[hi] * alpha;
    (theta, (self.thetas[hi] - self.thetas[lo]) / dt)
  }

  /// Calendar check on a log-moneyness grid (Gatheral & Jacquier 2014, Thm 4.2): `θ_t`
  /// non-decreasing and `w(k, θ_{n+1}) ≥ w(k, θ_n)` for each adjacent pair at each grid `k`.
  pub fn is_calendar_spread_free(&self, ks: &[T]) -> bool {
    if !self.is_atm_calendar_spread_free()
      || (!self.thetas.is_empty() && !self.params.has_valid_parameters())
    {
      return false;
    }
    for &k in ks {
      if !k.is_finite() {
        return false;
      }
      let mut previous = T::zero();
      for &theta in &self.thetas {
        let w = self.params.total_variance(k, theta);
        if !w.is_finite() || w <= T::zero() || w < previous {
          return false;
        }
        previous = w;
      }
    }
    true
  }

  /// Positive, non-decreasing ATM variances at strictly increasing, positive maturities.
  /// This necessary condition alone does not certify the full smile.
  pub fn is_atm_calendar_spread_free(&self) -> bool {
    self.thetas.len() == self.maturities.len()
      && valid_maturities(&self.maturities)
      && self
        .thetas
        .iter()
        .all(|&theta| theta.is_finite() && theta > T::zero())
      && self.thetas.windows(2).all(|w| w[1] >= w[0])
  }

  /// Dupire local variance `σ²_loc(k, T)` from SSVI's analytic derivatives, in total-variance form:
  ///
  /// $$
  /// \sigma^2_{\mathrm{loc}}(k, T) = \frac{\partial_T w(k, T)}{g(k)}
  /// $$
  ///
  /// with `g(k)` the butterfly density and `∂_T w = θ'(T) ∂_θ w`.
  /// The time derivative is zero on the flat tails. At the first knot use the right
  /// derivative and at each subsequent knot use the left derivative.
  pub fn local_var(&self, k: T, t: T) -> T {
    let zero = T::zero();
    let (theta, theta_prime) = self.theta_and_slope(t);
    let w = self.params.total_variance(k, theta);
    let wp = self.params.w_prime_k(k, theta);
    let wpp = self.params.w_double_prime_k(k, theta);
    let g = crate::vol_surface::arbitrage::butterfly_density_at(k, w, wp, wpp);

    if !g.is_finite() || g <= zero {
      return T::nan();
    }
    // A flat term structure has zero time derivative even if φ′ overflows at tiny θ.
    if theta_prime == zero {
      return zero;
    }
    let dw_dt = theta_prime * self.params.w_prime_theta(k, theta);
    if dw_dt.is_finite() {
      dw_dt / g
    } else {
      T::nan()
    }
  }

  /// Dupire local volatility $\sigma_{\mathrm{loc}}(k, T) = \sqrt{\sigma^2_{\mathrm{loc}}}$.
  pub fn local_vol(&self, k: T, t: T) -> T {
    let lv2 = self.local_var(k, t);
    if lv2 >= T::zero() {
      lv2.sqrt()
    } else {
      T::nan()
    }
  }

  /// Compute local volatility surface on a $(k, T)$ grid.
  ///
  /// Returns an `Array2<T>` with shape `(n_t, n_k)`.
  pub fn local_vol_surface(&self, ks: &[T], ts: &[T]) -> ndarray::Array2<T> {
    let nt = ts.len();
    let nk = ks.len();
    let mut surface = ndarray::Array2::<T>::from_elem((nt, nk), T::nan());

    for (j, &t) in ts.iter().enumerate() {
      for (i, &k) in ks.iter().enumerate() {
        surface[[j, i]] = self.local_vol(k, t);
      }
    }

    surface
  }
}
