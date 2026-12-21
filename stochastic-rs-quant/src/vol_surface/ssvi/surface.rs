use super::params::SsviParams;
use crate::traits::RealExt;
use crate::vol_surface::arbitrage::valid_maturities;

/// Full SSVI volatility surface.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SsviSurface<T: RealExt> {
  /// Global SSVI parameters
  pub params: SsviParams<T>,
  /// ATM total variance $\theta_t$ for each maturity (ascending in time)
  pub thetas: Vec<T>,
  /// Maturities in years (ascending)
  pub maturities: Vec<T>,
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

  /// Evaluate total variance at $(k, T)$ by linearly interpolating $\theta(T)$.
  /// Negative or non-finite times give NaN for variance and volatility queries.
  pub fn total_variance(&self, k: T, t: T) -> T {
    let theta = self.interpolate_theta(t);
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

  /// Linearly interpolate $\theta(T)$ from the calibrated ATM term structure.
  fn interpolate_theta(&self, t: T) -> T {
    let n = self.maturities.len();
    if !t.is_finite() || t < T::zero() || n == 0 || self.thetas.len() != n {
      return T::nan();
    }
    if t <= self.maturities[0] {
      return self.thetas[0];
    }
    if t >= self.maturities[n - 1] {
      return self.thetas[n - 1];
    }

    let idx = self
      .maturities
      .partition_point(|&m| m < t)
      .min(n - 1)
      .max(1);
    let t0 = self.maturities[idx - 1];
    let t1 = self.maturities[idx];
    let one = T::one();
    let alpha = (t - t0) / (t1 - t0);
    self.thetas[idx - 1] * (one - alpha) + self.thetas[idx] * alpha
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
  pub fn local_var(&self, k: T, t: T) -> T {
    let zero = T::zero();
    let theta = self.interpolate_theta(t);
    if !theta.is_finite() {
      return T::nan();
    }
    let theta_prime = self.interpolate_theta_prime(t);

    let dw_dt = theta_prime * self.params.w_prime_theta(k, theta);

    let w = self.params.total_variance(k, theta);
    let wp = self.params.w_prime_k(k, theta);
    let wpp = self.params.w_double_prime_k(k, theta);
    let g = crate::vol_surface::arbitrage::butterfly_density_at(k, w, wp, wpp);

    if g > zero && dw_dt.is_finite() && g.is_finite() {
      dw_dt / g
    } else {
      T::nan()
    }
  }

  /// Dupire local volatility $\sigma_{\mathrm{loc}}(k, T) = \sqrt{\sigma^2_{\mathrm{loc}}}$.
  pub fn local_vol(&self, k: T, t: T) -> T {
    let lv2 = self.local_var(k, t);
    if lv2 > T::zero() {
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

  /// Derivative $\theta\'(T)$ from linear interpolation of the term structure.
  fn interpolate_theta_prime(&self, t: T) -> T {
    let n = self.maturities.len();
    if n < 2 {
      return T::zero();
    }

    if t <= self.maturities[0] {
      return (self.thetas[1] - self.thetas[0]) / (self.maturities[1] - self.maturities[0]);
    }
    if t >= self.maturities[n - 1] {
      return (self.thetas[n - 1] - self.thetas[n - 2])
        / (self.maturities[n - 1] - self.maturities[n - 2]);
    }

    let idx = self
      .maturities
      .partition_point(|&m| m < t)
      .min(n - 1)
      .max(1);
    (self.thetas[idx] - self.thetas[idx - 1]) / (self.maturities[idx] - self.maturities[idx - 1])
  }
}
