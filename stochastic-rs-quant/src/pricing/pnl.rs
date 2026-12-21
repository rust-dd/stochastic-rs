//! Profit and loss of a delta-hedged position, attributed to its Greeks:
//!
//! $$
//! \mathrm{PnL}_t=V_t-V_0-\int_0^t \Delta_u\\,dS_u
//! $$
//!
/// Local changes in option value through second order in spot and first order in volatility.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GreekPnl {
  /// `∂V/∂S`, the coefficient of `ΔS`.
  pub delta: f64,
  /// `∂²V/∂S²`, the coefficient of `½ΔS²`.
  pub gamma: f64,
  /// `∂V/∂σ`, the coefficient of `Δσ`.
  pub vega: f64,
  /// `∂V/∂t`, the coefficient of `Δt`.
  pub theta: f64,
}

impl GreekPnl {
  /// Uses the spot, volatility and time derivatives at a common valuation point.
  pub fn new(delta: f64, gamma: f64, vega: f64, theta: f64) -> Self {
    Self {
      delta,
      gamma,
      vega,
      theta,
    }
  }

  /// First-order/second-order Greek-based P&L decomposition over a small interval.
  /// ΔV ≈ Δ ⋅ ΔS + 0.5 Γ (ΔS)^2 + Vega ⋅ Δσ + Θ ⋅ Δt
  #[must_use]
  pub fn calculate(&self, d_s: f64, d_sigma: f64, dt: f64) -> f64 {
    self.delta * d_s + 0.5 * self.gamma * d_s * d_s + self.vega * d_sigma + self.theta * dt
  }
}

/// Mark-to-market gain on a fixed position relative to its entry price.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DiscretePnL {
  /// Position quantity
  pub quantity: f64,
  /// Initial price
  pub p0: f64,
}

impl DiscretePnL {
  /// Records the signed position and the entry price per unit.
  pub fn new(quantity: f64, p0: f64) -> Self {
    Self { quantity, p0 }
  }

  /// Discrete P&L for a position from time 0 to 1: PnL = q * (p1 - p0)
  #[must_use]
  pub fn calculate(&self, p1: f64) -> f64 {
    self.quantity * (p1 - self.p0)
  }
}

/// Local carry and gamma contribution of a delta-neutral position.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DeltaHedgedPnL {
  /// `∂V/∂t` of the hedged option.
  pub theta: f64,
  /// `∂²V/∂S²` of the hedged option.
  pub gamma: f64,
  /// Volatility the realised moves are assumed to have.
  pub sigma: f64,
  /// Spot price.
  pub s: f64,
}

impl DeltaHedgedPnL {
  /// Uses local time decay and curvature to approximate the hedged return.
  pub fn new(theta: f64, gamma: f64, sigma: f64, s: f64) -> Self {
    Self {
      theta,
      gamma,
      sigma,
      s,
    }
  }

  /// Delta-hedged option P&L approximation over dt (ignoring funding/costs):
  /// dΠ ≈ Θ dt + 0.5 Γ σ^2 S^2 dt
  #[must_use]
  pub fn calculate(&self, dt: f64) -> f64 {
    self.theta * dt + 0.5 * self.gamma * self.sigma * self.sigma * self.s * self.s * dt
  }
}
