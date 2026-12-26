use super::*;
use crate::params::VarianceBoundary;

/// Heston-family dynamics, with the variance scheme folded into the launch.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[doc(hidden)]
pub enum HestonSpec<T: FloatExt> {
  /// The Heston model's Euler scheme, variance absorbed at zero.
  Heston {
    mu: T,
    kappa: T,
    theta: T,
    sigma: T,
    rho: T,
    pow_v: T,
  },
  /// [`Heston`](Self::Heston) with the variance reflected at zero.
  HestonReflected {
    mu: T,
    kappa: T,
    theta: T,
    sigma: T,
    rho: T,
    pow_v: T,
  },
  /// The Heston model stepped in log-price, variance absorbed.
  LogHeston {
    drift: T,
    kappa: T,
    theta: T,
    xi: T,
    rho: T,
  },
  /// [`LogHeston`](Self::LogHeston) with the variance reflected.
  LogHestonReflected {
    drift: T,
    kappa: T,
    theta: T,
    xi: T,
    rho: T,
  },
  /// Two variance factors driving one spot, both absorbed.
  DoubleHeston {
    mu: T,
    kappa1: T,
    theta1: T,
    sigma1: T,
    rho1: T,
    kappa2: T,
    theta2: T,
    sigma2: T,
    rho2: T,
  },
  /// [`DoubleHeston`](Self::DoubleHeston) with both variances reflected.
  DoubleHestonReflected {
    mu: T,
    kappa1: T,
    theta1: T,
    sigma1: T,
    rho1: T,
    kappa2: T,
    theta2: T,
    sigma2: T,
    rho2: T,
  },
  /// A Heston spot whose correlation to its variance is itself stochastic.
  StochasticCorrelationHeston {
    boundary: VarianceBoundary,
    kappa_r: T,
    mu_r: T,
    sigma_r: T,
    kappa_v: T,
    mu_v: T,
    sigma_v: T,
    r: T,
    rho2: T,
  },
  /// Two Heston assets under one 4x4 Cholesky factor, variances absorbed.
  TwoAssetHeston {
    mu1: T,
    mu2: T,
    kappa1: T,
    theta1: T,
    sigma1: T,
    kappa2: T,
    theta2: T,
    sigma2: T,
    l11: T,
    l21: T,
    l22: T,
    l31: T,
    l32: T,
    l33: T,
    l41: T,
    l42: T,
    l43: T,
    l44: T,
  },
  /// [`TwoAssetHeston`](Self::TwoAssetHeston) with both variances reflected.
  TwoAssetHestonReflected {
    mu1: T,
    mu2: T,
    kappa1: T,
    theta1: T,
    sigma1: T,
    kappa2: T,
    theta2: T,
    sigma2: T,
    l11: T,
    l21: T,
    l22: T,
    l31: T,
    l32: T,
    l33: T,
    l41: T,
    l42: T,
    l43: T,
    l44: T,
  },
  /// The Bates stochastic-volatility jump model, variance absorbed.
  BatesJump {
    drift_c: T,
    alpha: T,
    beta: T,
    sigma: T,
    rho: T,
  },
  /// [`BatesJump`](Self::BatesJump) with the variance reflected.
  BatesJumpReflected {
    drift_c: T,
    alpha: T,
    beta: T,
    sigma: T,
    rho: T,
  },
  /// Andersen's quadratic-exponential Heston step.
  AndersenQe {
    theta: T,
    e_kd: T,
    c1: T,
    c2: T,
    k0: T,
    k1: T,
    k2: T,
    k34: T,
    mu: T,
  },
  /// A Heston variance under a Kou-jumping log-price, variance absorbed.
  KouJumpHeston {
    drift_c: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
  },
  /// [`KouJumpHeston`](Self::KouJumpHeston) with the variance reflected.
  KouJumpHestonReflected {
    drift_c: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
  },
  /// Abi Jaber's lifted Heston. The first curve supplies the deterministic variance input.
  LiftedHeston { mu: T, kappa: T, nu: T, rho: T },
  /// Rough Heston with hybrid history and a joint quadratic-exponential step.
  RiemannLiouvilleHeston {
    mu: T,
    kappa: T,
    theta: T,
    nu: T,
    rho: T,
    cell_mean: T,
    correlation: T,
    bridge: T,
  },
  /// Bates (1996) stepped by Euler in the spot, the jump multiplicative under
  /// a product size law, the variance absorbed at zero.
  Bates1996 {
    drift_c: T,
    alpha: T,
    beta: T,
    sigma: T,
    rho: T,
  },
  /// [`Bates1996`](Self::Bates1996) with the variance reflected.
  Bates1996Reflected {
    drift_c: T,
    alpha: T,
    beta: T,
    sigma: T,
    rho: T,
  },
  /// Rough Heston in the two-term rational approximation of its kernel; the history block keeps
  /// the local factor's memory integral exactly, against the weights in the launch's first curve.
  RoughHestonMemory {
    mu: T,
    theta: T,
    ek: T,
    nu: T,
    c1: T,
    c2: T,
    inv_g: T,
    rho: T,
  },
  /// The fractional Bates model: [`RoughHestonMemory`](Self::RoughHestonMemory) with unit
  /// calibration coefficients, a jump-compensated drift and normal jumps in the log-spot.
  FractionalBatesMemory {
    mu_c: T,
    theta: T,
    ek: T,
    xi: T,
    inv_g: T,
    rho: T,
  },
  /// The Heston stochastic-local volatility model `(s, v)` under the leverage the launch's first
  /// program computes from `(t, s)`, the vol-of-vol already mixed by `η`.
  HestonSlv {
    boundary: VarianceBoundary,
    mu: T,
    kappa: T,
    theta: T,
    sigma: T,
    rho: T,
  },
  /// `Heston` under full truncation, its parameters in the same order.
  HestonFullTruncation([T; 6]),
  /// `LogHeston` under full truncation, its parameters in the same order.
  LogHestonFullTruncation([T; 5]),
  /// `DoubleHeston` under full truncation, its parameters in the same order.
  DoubleHestonFullTruncation([T; 9]),
  /// `TwoAssetHeston` under full truncation, its parameters in the same order.
  TwoAssetHestonFullTruncation([T; 18]),
  /// `BatesJump` under full truncation, its parameters in the same order.
  BatesJumpFullTruncation([T; 5]),
  /// `Bates1996` under full truncation, its parameters in the same order.
  Bates1996FullTruncation([T; 5]),
  /// `KouJumpHeston` under full truncation, its parameters in the same order.
  KouJumpHestonFullTruncation([T; 5]),
  /// Heston on two-factor Hull-White rates by Euler: `l` is the lower Cholesky factor of the
  /// `(x, v, r, u)` correlation, row-major; `theta_r` travels as the first curve.
  HestonHullWhite2F {
    boundary: VarianceBoundary,
    kappa: T,
    theta: T,
    sigma: T,
    a: T,
    b: T,
    sigma1: T,
    sigma2: T,
    l: [T; 10],
    s0: T,
  },
  /// [`HestonHullWhite2F`](Self::HestonHullWhite2F) under the quadratic-exponential variance, its
  /// constants as [`AndersenQe`](Self::AndersenQe)'s; `l` is the `(v, r, u, x)` factor past `v`.
  HestonHullWhite2FQe {
    theta: T,
    e_kd: T,
    c1: T,
    c2: T,
    k0: T,
    k1: T,
    k2: T,
    a: T,
    b: T,
    sigma1: T,
    sigma2: T,
    l: [T; 6],
    s0: T,
  },
}

impl<T: FloatExt> From<HestonSpec<T>> for EulerSpec<T> {
  fn from(spec: HestonSpec<T>) -> Self {
    Self::Heston(spec)
  }
}

impl<T: FloatExt> HestonSpec<T> {
  /// Multifactor paths with at most two factors share the double-Heston kernel.
  pub(crate) fn double_heston(boundary: VarianceBoundary, params: [T; 9]) -> Self {
    let [
      mu,
      kappa1,
      theta1,
      sigma1,
      rho1,
      kappa2,
      theta2,
      sigma2,
      rho2,
    ] = params;
    match boundary {
      VarianceBoundary::FullTruncation => Self::DoubleHestonFullTruncation(params),
      VarianceBoundary::Absorption => Self::DoubleHeston {
        mu,
        kappa1,
        theta1,
        sigma1,
        rho1,
        kappa2,
        theta2,
        sigma2,
        rho2,
      },
      VarianceBoundary::Reflect => Self::DoubleHestonReflected {
        mu,
        kappa1,
        theta1,
        sigma1,
        rho1,
        kappa2,
        theta2,
        sigma2,
        rho2,
      },
    }
  }
}
