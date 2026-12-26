use super::*;

mod encode;
mod heston;
mod volatility;

pub use heston::HestonSpec;
pub use volatility::VolatilitySpec;

/// Launch parameters grouped by dynamics. Each variant encodes to one device family.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[doc(hidden)]
pub enum EulerSpec<T: FloatExt> {
  /// Includes jump, lifted and rate-coupled Heston dynamics.
  Heston(HestonSpec<T>),
  /// Includes covariance matrices and conditional variance recursions.
  Volatility(VolatilitySpec<T>),
  /// `dX = μX dt + σX dW`.
  GeometricBrownian { mu: T, sigma: T },
  /// `dX = θ(μ − X) dt + σ dW`.
  OrnsteinUhlenbeck { theta: T, mu: T, sigma: T },
  /// `dX = κ(θ − X) dt + σ√X dW` with full truncation (Lord, Koekkoek & van Dijk 2010): an
  /// auxiliary process whose positive part enters drift, diffusion and the reported path.
  SquareRoot { kappa: T, theta: T, sigma: T },
  /// `dX = dW`: the increment accumulates. With fractional increments this is
  /// fractional Brownian motion.
  Additive,
  /// `dX = θ(μ − X) dt + σ√|X| dW`, clamped at zero after the step: the fractional CIR
  /// recursion, which truncates the result, not the state it steps on.
  ReflectedSquareRoot { theta: T, mu: T, sigma: T },
  /// The same with the symmetric reflection: the step's absolute value.
  MirroredSquareRoot { theta: T, mu: T, sigma: T },
  /// `dX = (α − βX) dt + σ√(X(1−X)) dW` on the unit interval, absorbing at
  /// both ends.
  Jacobi { alpha: T, beta: T, sigma: T },
  /// `dX = μX dt + σ|X|^γ dW`: constant elasticity of variance.
  ConstantElasticity { mu: T, sigma: T, gamma: T },
  /// `dX = (θ₁ + θ₂X) dt + θ₃|X|^θ₄ dW`: Chan–Karolyi–Longstaff–Sanders.
  Ckls {
    theta1: T,
    theta2: T,
    theta3: T,
    theta4: T,
  },
  /// `dX = X(1 − aX) dt + bX dW`: logistic growth with multiplicative noise.
  Logistic { a: T, b: T },
  /// `dX = κX(μ − X) dt + σ|X|^{3/2} dW`: the 3/2 model.
  ThreeHalf { kappa: T, mu: T, sigma: T },
  /// Geometric Brownian motion stepped in logs, with the log drift per step
  /// already formed on the host.
  LogGeometric { drift_ln: T, sigma: T },
  /// `dX = (κ/X − X) dt + σ dW`: radial Ornstein–Uhlenbeck.
  RadialOrnsteinUhlenbeck { kappa: T, sigma: T },
  /// `dX = (a + bX) dt + cX dW`: the linear scalar SDE.
  LinearSde { a: T, b: T, c: T },
  /// `dX = −κX/√(1+X²) dt + σ dW`.
  Hyperbolic { kappa: T, sigma: T },
  /// `dX = −κX dt + σ√(1+X²) dW`.
  ModifiedSquareRoot { kappa: T, sigma: T },
  /// `dX = X(θ₁ − X·d) dt + θ₃|X|^{3/2} dW`, with `d = θ₃³ − θ₁θ₂` folded on
  /// the host.
  FellerRoot { theta1: T, decay: T, theta3: T },
  /// The Aït-Sahalia short-rate model's eight coefficients.
  AitSahalia {
    am1: T,
    a0: T,
    a1: T,
    a2: T,
    b0: T,
    b1: T,
    b2: T,
    b3: T,
  },
  /// `dX = (a − b·ln X)X dt + σX dW`, floored at `1e-12`.
  Gompertz { a: T, b: T, sigma: T },
  /// `dX = aX(1−X) dt + σ√(X(1−X)) dW` on `[0, 1]`.
  Kimura { a: T, sigma: T },
  /// `dX = (α + βX + γX²) dt + σX dW`.
  Quadratic {
    alpha: T,
    beta: T,
    gamma: T,
    sigma: T,
  },
  /// `dX = κ(μ − X) dt + √|2κ(aX² + bX + c)| dW`, with `2κ` folded on the host.
  Pearson {
    kappa: T,
    mu: T,
    a: T,
    b: T,
    c: T,
    two_kappa: T,
  },
  /// `dX = rX(1 − X/K) dt + σX dW`, unclamped.
  Verhulst { r: T, k: T, sigma: T },
  /// [`Verhulst`](EulerSpec::Verhulst) confined to `[0, K]`.
  VerhulstClamped { r: T, k: T, sigma: T },
  /// `dX = κ(θ − X)X dt + σ√X dW`, absorbed at zero.
  FellerLogistic { kappa: T, theta: T, sigma: T },
  /// [`FellerLogistic`](EulerSpec::FellerLogistic) reflected at zero.
  FellerLogisticReflected { kappa: T, theta: T, sigma: T },
  /// `dX = δ dt + 2√|X| dW`, absorbed at zero.
  SquaredBesselState { delta: T, two: T },
  /// [`SquaredBesselState`](EulerSpec::SquaredBesselState) reflected at zero.
  SquaredBesselStateReflected { delta: T, two: T },
  /// The squared-Bessel recursion reporting `√X`.
  BesselFromSquared { delta: T, two: T },
  /// [`BesselFromSquared`](EulerSpec::BesselFromSquared) reflected at zero.
  BesselFromSquaredReflected { delta: T, two: T },
  /// `dX = ½σ²(β − γ(X−μ)/√(δ² + (X−μ)²)) dt + σ dW`, with `½σ²` folded on the host.
  HyperbolicDiffusion {
    beta: T,
    gamma: T,
    delta: T,
    mu: T,
    sigma: T,
    half_var: T,
  },
  /// The Aït-Sahalia drift with the diffusion left unsquared.
  NonLinear {
    am1: T,
    a0: T,
    a1: T,
    a2: T,
    b0: T,
    b1: T,
    b2: T,
    b3: T,
  },
  /// Geometric Brownian motion on `Y = S + β`, reported as `Y − β`.
  Displaced { mu: T, sigma: T, beta: T },
  /// `dX = κ(μ − tanh X) dt + σ dW` reported as `tanh X`.
  TanhOrnsteinUhlenbeck { kappa: T, mu: T, sigma: T },
  /// `dρ = κ(μ − ρ) dt + σ√(1 − ρ²) dW` confined to `[−0.9999, 0.9999]`.
  BoundedCorrelation { kappa: T, mu: T, sigma: T },
  /// A slow and a fast Ornstein-Uhlenbeck factor on one clock.
  TwoScaleOrnsteinUhlenbeck {
    kappa: T,
    theta: T,
    eps: T,
    alpha: T,
    eps_inv: T,
    sqrt_eps_inv: T,
  },
  /// Hull-White, whose mean-reversion level is the launch's curve.
  HullWhite { alpha: T, sigma: T },
  /// A drift that is entirely the curve, which is Ho-Lee.
  CurveDrift { sigma: T },
  /// The exact Ornstein-Uhlenbeck transition in log space: Black-Karasinski.
  LogMeanReverting { decay: T, pull: T, sigma_eff: T },
  /// A square-root diffusion shifted by a curve: CIR++.
  ShiftedSquareRoot { theta: T, mu: T, sigma: T },
  /// [`ShiftedSquareRoot`](EulerSpec::ShiftedSquareRoot) reflected at zero.
  ShiftedSquareRootMirrored { theta: T, mu: T, sigma: T },
  /// Geometric Brownian motion over a term structure of volatilities.
  TimeVaryingGeometricBrownian { mu: T },
  /// Two Brownian motions correlated by `ρ`.
  CorrelatedBrownian { rho: T },
  /// A Brownian bridge stepped by its exact conditional law.
  BrownianBridge { xt: T, sigma: T },
  /// The two-factor Hull-White model.
  TwoFactorHullWhite {
    a: T,
    b: T,
    sigma1: T,
    sigma2: T,
    rho: T,
  },
  /// Two square-root factors whose shifted sum is the reported rate.
  TwoFactorSquareRoot {
    theta1: T,
    mu1: T,
    sigma1: T,
    theta2: T,
    mu2: T,
    sigma2: T,
    sym1: T,
    sym2: T,
  },
  /// The Duffie-Kan two-factor affine model.
  DuffieKan {
    a1: T,
    b1: T,
    c1: T,
    sigma1: T,
    a2: T,
    b2: T,
    c2: T,
    sigma2: T,
    alpha: T,
    beta: T,
    gamma: T,
    rho: T,
  },
  /// Merton's jump diffusion in log-price.
  MertonJumpLog { drift_ln: T, sigma: T },
  /// A Poisson counting process on the grid.
  CountingProcess,
  /// An inverse-Gaussian subordinator.
  InverseGaussianSubordinator {
    mu_ig: T,
    two_lam: T,
    four_mu_lam: T,
  },
  /// Brownian motion under an inverse-Gaussian clock.
  NormalInverseGaussian {
    theta: T,
    sigma: T,
    mu_ig: T,
    two_lam: T,
    four_mu_lam: T,
  },
  /// A positive-stable subordinator by the Chambers-Mallows-Stuck transform. The scale is passed
  /// as `ln((c·dt)^{1/α})`: the step sums logs, and `(c·dt)^{1/α}` underflows for small `α`.
  StableSubordinator {
    alpha: T,
    inv_alpha: T,
    one_minus_alpha: T,
    tail_exp: T,
    log_scale: T,
    pi: T,
  },
  /// [`DuffieKan`](EulerSpec::DuffieKan) with a compound-Poisson jump.
  DuffieKanJump {
    a1: T,
    b1: T,
    c1: T,
    sigma1: T,
    a2: T,
    b2: T,
    c2: T,
    sigma2: T,
    alpha: T,
    beta: T,
    gamma: T,
    rho: T,
  },
  /// A jump diffusion whose intensity is excited by its own jumps.
  HawkesJumpDiffusion {
    drift_c: T,
    sigma: T,
    alpha: T,
    beta: T,
    mu_lambda: T,
    jump_mu: T,
    jump_sigma: T,
  },
  /// One draw per grid point, with no recursion over them.
  Innovation { mean: T, sd: T },
  /// A correlated pair of innovations.
  CorrelatedInnovation { rho: T },
  /// A first-order autoregression.
  Autoregressive { phi: T, sigma: T },
  /// A first-order moving average.
  MovingAverage { theta: T, sigma: T },
  /// A gamma subordinator.
  GammaSubordinator,
  /// Brownian motion under a gamma clock.
  VarianceGamma { mu: T, sigma: T },
  /// The difference of two gamma processes.
  BilateralGamma,
  /// [`BilateralGamma`](EulerSpec::BilateralGamma) with a Brownian part.
  BilateralGammaMotion { sigma: T },
  /// A tempered-stable subordinator: a deterministic small-jump drift plus
  /// the step's own thinned jumps.
  TemperedStableSubordinator { drift: T },
  /// The Barndorff-Nielsen-Shephard model: a gamma-driven variance and a
  /// log-Euler asset over it.
  BarndorffNielsenShephard { decay: T, mu: T },
  /// A correlated pair of fractional motions: both rows accumulate their own
  /// stream out of one embedding, correlated by `rho` in the step.
  CorrelatedFractionalMotion { rho: T },
  /// The complex fractional Ornstein-Uhlenbeck process, real and imaginary
  /// parts, under one complex mean reversion `lambda - i·omega`.
  ComplexFractionalOu { lambda: T, omega: T, scale: T },
  /// An Ornstein-Uhlenbeck process reported through a bounded map onto
  /// `(-1, 1)`: `tanh` at `arctan = 0`, `(2/pi) arctan(pi x / 2)` at one.
  TransformedOrnsteinUhlenbeck {
    kappa: T,
    mu: T,
    sigma: T,
    arctan: T,
    half_pi: T,
  },
  /// The arrival times of a Poisson process on a fixed count: the running sum
  /// of exponential inter-arrival times.
  PoissonArrivals { lambda: T },
  /// Heath-Jarrow-Morton's three rows, with all six coefficients as curves.
  HeathJarrowMorton,
  /// One factor of the affine-diffusion Gaussian model: a mean reversion
  /// under two curves, reported through a quadratic map of three more.
  AffineDiffusionGaussian { sigma: T },
  /// Up to four correlated geometric Brownian motions under one lower
  /// Cholesky factor `l` (row-major, lower triangle), padded for fewer.
  CorrelatedGeometric4 {
    mu: [T; 4],
    sigma: [T; 4],
    l: [T; 10],
  },
  /// Up to four correlated Gaussian noises under one lower Cholesky factor.
  CorrelatedNoises4 { l: [T; 10] },
  /// A log-normal spot under a Markov chain of up to four volatility regimes: one volatility
  /// per regime and, per transition-matrix row, three cumulative thresholds for the successor.
  RegimeSwitching {
    mu: T,
    sigma: [T; 4],
    thresholds: [[T; 3]; 4],
  },
  /// Riemann-Liouville fractional Brownian motion, or any rough Volterra
  /// kernel, under the Markov lift the launch's `lift_spec()` supplies.
  RiemannLiouville,
  /// A mean-reverting process driven by the increments of Riemann-Liouville
  /// fBm under the launch's Markov lift.
  RiemannLiouvilleOu { kappa: T, mu: T, nu: T },
  /// Black-Scholes under Riemann-Liouville fBm in closed form, the
  /// deterministic exponent tabulated as the curve `ct`.
  RiemannLiouvilleBlackScholes { s0: T, sigma: T },
  /// A diffusion with additive compound-Poisson jumps, the drift handed over
  /// already compensated and multiplied by `dt`.
  AdditiveJumpDiffusion { drift_dt: T, sigma: T },
  /// An event-indexed compound Poisson path (arrival times, cumulative jumps and the jumps),
  /// one arrival per step, the size under a one-per-step law.
  CompoundPoissonEvents { lambda: T },
  /// A fractional Ornstein-Uhlenbeck process with compound-Poisson jumps.
  JumpFractionalOu { theta: T, mu: T, sigma: T },
  /// A square-root Volterra process under the launch's Markov lift.
  VolterraSquareRoot { kappa: T, theta: T, nu: T },
  /// Linear fractional stable motion: a moving average of α-stable draws
  /// under the weights the launch tabulates as its first curve.
  LinearFractionalStable {
    alpha: T,
    inv_alpha: T,
    tail_exp: T,
    b: T,
    scale_s: T,
    pi: T,
    half_pi: T,
  },
  /// A moving-average filter of white noise whose weights — the impulse
  /// response of the host's linear recursion — travel as the first curve.
  MovingAverageFilter { sigma: T },
  /// A tempered-stable process by its shot-noise series. `rate` scales the arrival bound, the
  /// exponential enters as `e_scale E^{e_pow}`, and a side is positive with probability `w_plus`.
  TemperedStableSeries {
    b_t: T,
    rate: T,
    inv_alpha: T,
    e_scale: T,
    e_pow: T,
    w_plus: T,
    lambda_plus: T,
    lambda_minus: T,
    /// The diffusion that stands in for the terms past the last; their drift is in `b_t`.
    rem_sd: T,
  },
  /// A Gaussian Volterra process by the reference quadrature, the kernel on
  /// the grid travelling as the launch's first curve.
  VolterraReference,
  /// A Hawkes process with exponential excitation, one event per step, by the
  /// exact two-uniform recursion.
  HawkesEvents { mu: T, alpha: T, beta: T },
  /// A bivariate Hawkes process, one event per step, by superposing each target's exact excess
  /// clock and the baselines' Poisson clock. `alpha` is row-major, `α_ij` onto `i` from `j`.
  HawkesEvents2 {
    mu: [T; 2],
    alpha: [T; 4],
    beta: [T; 2],
  },
  /// The Cheyette quasi-Gaussian state `(x, y)` under a local volatility the
  /// launch's first program computes from `(t, x)`.
  CheyetteLocalVol { kappa: T },
  /// A stochastic Volterra equation under the Markov lift of its kernel, the
  /// drift and diffusion the launch's two programs compute from `(t, x)`.
  VolterraProgram,
  /// The inverse of an α-stable subordinator by the table block: the subordinator's
  /// Chambers–Mallows–Stuck constants, with the table's extent and resolution from `table_spec()`.
  InverseStableSubordinator {
    alpha: T,
    c: T,
    inv_alpha: T,
    one_minus_alpha: T,
    tail_exp: T,
    pi: T,
  },
  /// Up to four forward LIBOR rates under the spot measure's drift coupling: volatilities,
  /// accruals and the correlation's lower Cholesky factor; the reset index is the first curve.
  LiborMarket4 {
    sigma: [T; 4],
    delta: [T; 4],
    l: [T; 10],
  },
  /// `ShiftedSquareRoot` under full truncation, its parameters in the same order.
  ShiftedSquareRootFullTruncation([T; 3]),
  /// `TwoFactorSquareRoot`'s six parameters, then a scheme per factor: `0` full truncation, `1`
  /// absorption, `2` reflection.
  TwoFactorSquareRootSchemes([T; 8]),
  /// `SquaredBesselState` under full truncation, its parameters in the same order.
  SquaredBesselFullTruncation([T; 2]),
  /// `BesselFromSquared` under full truncation, its parameters in the same order.
  BesselFromSquaredFullTruncation([T; 2]),
}

/// Widens a family's parameter list to the kernels' fixed slot count.
fn pad<T: FloatExt, const N: usize>(values: [T; N]) -> [T; PARAM_SLOTS] {
  let mut slots = [T::zero(); PARAM_SLOTS];
  slots[..N].copy_from_slice(&values);
  slots
}
