//! Riemann–Liouville processes and lifted Heston on a finite set of mean-reverting factors.
//!
//! $$
//! X_t = X_0 + \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} f(X_s)\\,ds
//!          + \frac{1}{\Gamma(H+1/2)}\int_0^t (t-s)^{H-1/2} g(X_s)\\,dW_s
//! $$
//!
//! The Gaussian lifts use Gauss–Laguerre quadrature. [`RlHeston`] averages older cells on a
//! log-rate grid. Both use about $\log N$ factors without storing the full history.
//!
//! $$
//! \Gamma(1/2-H)\\, t^{H-1/2} \approx \sum_{l=1}^{N\'} w_l\\, e^{-x_l t},
//! $$
//!
//! Reference: Bilokon & Wong (2026), J. Appl. Probab., doi:10.1017/jpr.2025.10071
//! Reference: Ma & Wu (2021), Quant. Finance 22(3), 447–462, DOI 10.1080/14697688.2021.1970213
//! Reference: Abi Jaber & El Euch (2018), arXiv:1801.10359

use crate::traits::FloatExt;

// These processes check finite values first. Their sign and range constraints differ.
fn check_hurst_finite<T: FloatExt>(hurst: T) {
  require!(hurst.is_finite(), hurst);
}

fn check_s0_finite<T: FloatExt>(s0: T) {
  require!(s0.is_finite(), s0);
}

fn check_kappa_finite<T: FloatExt>(kappa: T) {
  require!(kappa.is_finite(), kappa);
}

fn check_nu_finite<T: FloatExt>(nu: T) {
  require!(nu.is_finite(), nu);
}

fn check_mu_finite<T: FloatExt>(mu: T) {
  require!(mu.is_finite(), mu);
}

// The four Riemann–Liouville processes use the same grid inputs but different lift builders.
macro_rules! rl_grid_setters {
  () => {
    /// Rebuilds the lift. Panics unless `0 < hurst < 0.5`.
    #[must_use]
    pub fn with_hurst(mut self, hurst: T) -> Self {
      super::check_hurst_finite(hurst);
      self.hurst = hurst;
      self.rebuild_lift();
      self
    }

    /// Rebuilds the lift, recomputing the default degree. Panics unless `n >= 2`.
    #[must_use]
    pub fn with_points(mut self, n: usize) -> Self {
      self.n = n;
      self.rebuild_lift();
      self
    }

    /// Rebuilds the lift. Panics if a supplied horizon is nonpositive or non-finite.
    #[must_use]
    pub fn with_horizon(mut self, t: Option<T>) -> Self {
      self.t = t;
      self.rebuild_lift();
      self
    }

    /// `None` uses the grid's default degree. Panics outside `1..=175` for an explicit degree.
    #[must_use]
    pub fn with_degree(mut self, degree: Option<usize>) -> Self {
      self.degree = degree;
      self.rebuild_lift();
      self
    }

    /// Replaces the stream without rebuilding the lift.
    #[must_use]
    pub fn with_seed(mut self, seed: S) -> Self {
      self.seed = seed;
      self
    }
  };
}

pub mod kernel;
pub mod lifted_heston;
mod markov_lift;
pub mod rl_bs;
pub mod rl_fbm;
pub mod rl_fou;
pub mod rl_heston;

pub use kernel::RlKernel;
pub use lifted_heston::LiftedHeston;
pub use markov_lift::MarkovLift;
pub use rl_bs::RlBlackScholes;
pub use rl_fbm::RlFbm;
pub use rl_fou::RlFou;
pub use rl_heston::RlHeston;

/// [`MarkovLift`] has one path, `rough::MarkovLift`.
///
/// ```compile_fail,E0603
/// use stochastic_rs_stochastic::rough::markov_lift::MarkovLift;
/// ```
///
/// ```compile_fail,E0432
/// use stochastic_rs_stochastic::numerics::MarkovLift;
/// ```
#[cfg(doctest)]
pub struct MarkovLiftHasOnePath;
