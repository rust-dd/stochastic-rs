use super::*;
use crate::params::VarianceBoundary;

/// Volatility and covariance dynamics outside the Heston family.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[doc(hidden)]
pub enum VolatilitySpec<T: FloatExt> {
  /// SABR under an exact log-normal volatility step.
  Sabr {
    beta: T,
    rho: T,
    nu: T,
    half_nu_sq: T,
  },
  /// The Bergomi model, whose variance is a function of the running sum of
  /// its own increments; that sum and the elapsed time travel as state.
  Bergomi {
    r: T,
    nu: T,
    half_nu_sq: T,
    v0_sq: T,
    rho: T,
  },
  /// GARCH(1,1), and at zero persistence ARCH(1).
  Garch { omega: T, alpha: T, beta: T },
  /// GARCH(1,1) with a threshold term on negative returns.
  ThresholdGarch {
    omega: T,
    alpha: T,
    gamma: T,
    beta: T,
  },
  /// EGARCH(1,1), whose variance recursion runs in log space.
  ExponentialGarch {
    omega: T,
    alpha: T,
    gamma: T,
    beta: T,
    e_abs_z: T,
  },
  /// The dynamic SABR, whose three coefficients all travel as curves rather
  /// than parameters.
  DynamicSabr,
  /// One forward-rate / square-root-variance pair of the Wu-Zhang model.
  WuZhang {
    alpha: T,
    beta: T,
    nu: T,
    lambda: T,
    boundary: VarianceBoundary,
  },
  /// A polynomial of a Gaussian Volterra process under the launch's Markov
  /// lift, up to eight coefficients in rising order, the unused ones zero.
  GaussianPolynomialVolatility { coefficients: [T; 8] },
  /// Rough Bergomi under the hybrid scheme: the Volterra driver is the history block's
  /// convolution (first curve) plus an independent residual; the exponent is the second curve.
  RoughBergomiMemory {
    r: T,
    a: T,
    v0sq: T,
    residual_sd: T,
    rho: T,
  },
  /// CGMY under an exactly stepped CIR variance, each term sized in its cell's step against the
  /// variance there. `rate0 = α / (2 C T)` is the arrival bound's rate at unit variance.
  StochasticVolatilityCgmy {
    rate0: T,
    inv_alpha: T,
    lambda_plus: T,
    lambda_minus: T,
    bcoef: T,
    twoc: T,
    ek: T,
    rho: T,
    /// The arrival past which no term is kept; `cnorm` is the scale `C` of the terms' remainder.
    gcut: T,
    cnorm: T,
    /// `Γ(2 − α)`, and `(α − Γ(2 − α)) / (1 − α)`, which is `γ − 1` at `α = 1`.
    gamma2: T,
    kappa1: T,
  },
  /// The two-dimensional Wishart process by its exact step: row-major `m = exp(Δt b)`, the
  /// extended Cholesky factor `θ` of `q / Δt` and its inverse, and whether the noise has rank two.
  WishartTwo {
    m: [T; 4],
    theta: [T; 4],
    theta_inv: [T; 4],
    two: T,
  },
}

impl<T: FloatExt> From<VolatilitySpec<T>> for EulerSpec<T> {
  fn from(spec: VolatilitySpec<T>) -> Self {
    Self::Volatility(spec)
  }
}
