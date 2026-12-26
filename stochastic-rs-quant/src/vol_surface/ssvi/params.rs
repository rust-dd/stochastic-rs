use ndarray::Array1;
use ndarray::ArrayView1;

use crate::traits::RealExt;

/// SSVI global parameters: $\\{\rho, \eta, \gamma\\}$.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SsviParams<T: RealExt> {
  /// Correlation ($|\rho| < 1$)
  pub rho: T,
  /// Power-law scale ($\eta > 0$)
  pub eta: T,
  /// Power-law exponent ($\gamma \in \[0, 1\]$)
  pub gamma: T,
}

impl<T: RealExt> SsviParams<T> {
  /// Uses the power-law SSVI parameterization for the smile.
  pub fn new(rho: T, eta: T, gamma: T) -> Self {
    Self { rho, eta, gamma }
  }

  /// Power-law mixing function $\varphi(\theta)$.
  #[inline]
  pub fn phi(&self, theta: T) -> T {
    if theta <= T::zero() {
      return T::infinity();
    }
    let one = T::one();
    self.eta / (theta.powf(self.gamma) * (one + theta).powf(one - self.gamma))
  }

  /// Evaluate total variance $w(k, \theta)$.
  #[inline]
  pub fn total_variance(&self, k: T, theta: T) -> T {
    let half = T::from_f64_fast(0.5);
    let one = T::one();
    let phi = self.phi(theta);
    let u = phi * k + self.rho;
    half * theta * (one + self.rho * phi * k + (u * u + one - self.rho * self.rho).sqrt())
  }

  /// Evaluate implied volatility $\sigma(k, \theta, T)$.
  #[inline]
  pub fn implied_vol(&self, k: T, theta: T, t: T) -> T {
    let w = self.total_variance(k, theta);
    let zero = T::zero();
    if w > zero && t.is_finite() && t > zero {
      (w / t).sqrt()
    } else {
      T::nan()
    }
  }

  /// First derivative $\partial_k w(k, \theta)$.
  #[inline]
  pub fn w_prime_k(&self, k: T, theta: T) -> T {
    let half = T::from_f64_fast(0.5);
    let one = T::one();
    let phi = self.phi(theta);
    let u = phi * k + self.rho;
    let r = (u * u + one - self.rho * self.rho).sqrt();
    half * theta * phi * (self.rho + u / r)
  }

  /// Second derivative $\partial_{kk} w(k, \theta)$.
  #[inline]
  pub fn w_double_prime_k(&self, k: T, theta: T) -> T {
    let half = T::from_f64_fast(0.5);
    let one = T::one();
    let phi = self.phi(theta);
    let u = phi * k + self.rho;
    let one_m_rho2 = one - self.rho * self.rho;
    let r = (u * u + one_m_rho2).sqrt();
    half * theta * phi * phi * one_m_rho2 / (r * r * r)
  }

  /// `φ'(θ) = −φ(θ)(γ/θ + (1 − γ)/(1 + θ))`, the power-law mixing function's derivative.
  #[inline]
  pub fn phi_prime(&self, theta: T) -> T {
    if theta <= T::zero() {
      return T::zero();
    }
    let one = T::one();
    let phi = self.phi(theta);
    -phi * (self.gamma / theta + (one - self.gamma) / (one + theta))
  }

  /// Partial derivative $\partial_\theta w(k, \theta)$.
  ///
  /// $$
  /// \partial_\theta w = \frac{w}{\theta} + \frac{\theta\\,\varphi\'(\theta)\\,k}{2}
  ///     \Bigl(\rho + \frac{\varphi(\theta)\\,k + \rho}{\sqrt{(\varphi(\theta)\\,k+\rho)^2+(1-\rho^2)}}\Bigr)
  /// $$
  #[inline]
  pub fn w_prime_theta(&self, k: T, theta: T) -> T {
    let half = T::from_f64_fast(0.5);
    let one = T::one();
    let phi = self.phi(theta);
    let phi_p = self.phi_prime(theta);
    let u = phi * k + self.rho;
    let r = (u * u + one - self.rho * self.rho).sqrt();
    let w = self.total_variance(k, theta);

    w / theta + half * theta * phi_p * k * (self.rho + u / r)
  }

  pub(super) fn parameters_are_finite(&self) -> bool {
    self.rho.is_finite() && self.eta.is_finite() && self.gamma.is_finite()
  }

  pub(crate) fn has_valid_parameters(&self) -> bool {
    self.parameters_are_finite()
      && self.rho.abs() < T::one()
      && self.eta > T::zero()
      && (T::zero()..=T::one()).contains(&self.gamma)
  }

  /// Sufficient butterfly bound at every positive ATM variance for the modified power law
  /// (Gatheral & Jacquier, Theorem 4.2 and Remark 4.4). For γ > 1/2, θφ² is unbounded
  /// as θ approaches zero, so the η cap alone cannot certify all maturities.
  pub fn satisfies_no_butterfly_condition(&self) -> bool {
    self.has_valid_parameters()
      && self.gamma <= T::from_f64_fast(0.5)
      && self.eta * (T::one() + self.rho.abs()) <= T::from_f64_fast(2.0)
  }

  /// Project finite inputs onto the parameter box and the cap `η(1 + |ρ|) ≤ 2`.
  /// This preserves γ in [0, 1]. See [`Self::satisfies_no_butterfly_condition`] for the
  /// narrower range that certifies every maturity. Non-finite coordinates become NaN.
  pub fn project(&mut self) {
    if !self.parameters_are_finite() {
      for value in [&mut self.rho, &mut self.eta, &mut self.gamma] {
        if !value.is_finite() {
          *value = T::nan();
        }
      }
      return;
    }
    let zero = T::zero();
    let one = T::one();
    let two = T::from_f64_fast(2.0);
    let bound = T::from_f64_fast(0.9999);
    let eps = T::from_f64_fast(1e-8);

    self.rho = self.rho.max(-bound).min(bound);
    self.eta = self.eta.max(eps);
    self.gamma = self.gamma.max(zero).min(one);

    let max_eta = two / (one + self.rho.abs());
    self.eta = self.eta.min(max_eta);
  }

  /// [`Self::project`] plus the power-law calendar condition up to `theta_max` (2014, eq. 4.4):
  ///
  /// $$
  /// \frac{1}{4} \\, \eta\\, \theta_{max}^{-\gamma} \\, (1 + |\rho|) \leq 1
  /// $$
  ///
  /// so `∂_θ w ≥ 0` for every `k`; `theta_max` is the surface's largest θ, or a bound on it.
  pub fn project_with_theta_range(&mut self, theta_max: T) {
    self.project();
    if !self.parameters_are_finite() || theta_max <= T::zero() || !theta_max.is_finite() {
      return;
    }
    let one = T::one();
    let four = T::from_f64_fast(4.0);
    let calendar_bound =
      four * <T as num_traits::Float>::powf(theta_max, self.gamma) / (one + self.rho.abs());
    if self.eta > calendar_bound {
      self.eta = calendar_bound;
    }
  }

  pub(super) fn as_f64(self) -> SsviParams<f64> {
    SsviParams {
      rho: self.rho.to_f64().unwrap_or(0.0),
      eta: self.eta.to_f64().unwrap_or(0.0),
      gamma: self.gamma.to_f64().unwrap_or(0.0),
    }
  }
}

impl SsviParams<f64> {
  pub(super) fn into_dvector(self) -> Array1<f64> {
    Array1::from_vec(vec![self.rho, self.eta, self.gamma])
  }

  pub(super) fn from_dvector(v: ArrayView1<f64>) -> Self {
    SsviParams {
      rho: v[0],
      eta: v[1],
      gamma: v[2],
    }
  }
}

/// A single SSVI maturity slice with its ATM total variance.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SsviSlice<T: RealExt> {
  /// Log-forward moneyness values $k_i$
  pub log_moneyness: Vec<T>,
  /// Observed total variance $w_i$
  pub total_variance: Vec<T>,
  /// ATM total variance $\theta_t$ for this slice
  pub theta: T,
}

impl<T: RealExt> SsviSlice<T> {
  /// The two vectors pair log-moneyness with total variance in quote order.
  pub const fn new(log_moneyness: Vec<T>, total_variance: Vec<T>, theta: T) -> Self {
    Self {
      log_moneyness,
      total_variance,
      theta,
    }
  }
}
