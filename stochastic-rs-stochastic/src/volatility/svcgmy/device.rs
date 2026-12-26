//! What a device launch of [`Svcgmy`] takes: family 115's constants and its two-slot state. The
//! kernels cannot read a path's `Γ_J`, so their series stops at one arrival level for every path.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::special::gamma;

use super::Svcgmy;
use super::clock_constant;
use super::remainder::centring;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// How often a path's `Γ_{J+1}` may fall below the device's arrival level, leaving a kept term out.
const MISSED_TERM: f64 = 1e-6;

/// The level `g` with `P(Γ_{J+1} ≤ g) ≤ 10⁻⁶` by the Chernoff bound of a `Gamma(k, 1)`'s lower
/// tail, `exp(−k (u − 1 − ln u))` at `g = k u`, `k = J + 1`: every point before `g` is a kept term.
pub(super) fn arrival_cut(terms: usize) -> f64 {
  let k = (terms + 1) as f64;
  let level = -MISSED_TERM.ln();
  let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
  for _ in 0..80 {
    let u = 0.5 * (lo + hi);
    if k * (u - 1.0 - u.ln()) > level {
      lo = u;
    } else {
      hi = u;
    }
  }
  k * lo
}

/// The longest series a device runs: past it the level that reaches `j` takes more draws than
/// the kernels' 512 cells hold.
pub(super) const DEVICE_TERMS: usize = 402;

/// The fewest draws whose arrival level reaches `terms`, by bisection, as the level grows with the
/// draws: a device then keeps on average as many terms as the host. Capped at the kernels' cells.
pub(super) fn drawn_terms(terms: usize) -> usize {
  let (mut short, mut enough) = (terms, crate::euler::SERIES_SLOTS);
  while short < enough {
    let mid = short + (enough - short) / 2;
    if arrival_cut(mid) >= terms as f64 {
      enough = mid;
    } else {
      short = mid + 1;
    }
  }
  enough
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for Svcgmy<T, S, B>
{
  /// The host's constants folded once: the arrival bound's rate at unit variance, the drift per
  /// unit variance, the CIR step's `2c` and decay, and what the remainder's closed forms read.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let two = T::from_usize_(2);
    let ek = (-self.kappa * self.dt()).exp();
    let c = clock_constant(self.kappa, self.zeta, self.dt());
    let alpha = self.alpha.to_f64().unwrap();
    crate::euler::VolatilitySpec::StochasticVolatilityCgmy {
      rate0: self.unit_rate(),
      inv_alpha: T::one() / self.alpha,
      lambda_plus: self.lambda_plus,
      lambda_minus: self.lambda_minus,
      bcoef: self.compensator(),
      twoc: two * c,
      ek,
      rho: self.rho,
      gcut: T::from_f64_fast(arrival_cut(drawn_terms(self.j))),
      cnorm: self.tempering_constant(),
      gamma2: T::from_f64_fast(gamma(2.0 - alpha)),
      kappa1: T::from_f64_fast(centring(alpha)),
    }
    .into()
  }

  /// The jump part starts at `x0 − ρ v0`, so the reported log-price starts
  /// at `x0`; the variance at `v0`.
  fn initial_state(&self) -> [T; 4] {
    [
      self.x0.unwrap_or(T::zero()) - self.rho * self.v0,
      self.v0,
      T::zero(),
      T::zero(),
    ]
  }

  fn grid_points(&self) -> usize {
    self.n
  }

  fn horizon(&self) -> T {
    self.t_max()
  }

  fn time_step(&self) -> T {
    self.dt()
  }

  /// The central χ²(df − 1) of the exact CIR step, a gamma of shape `(df − 1) / 2` and scale two;
  /// none at exactly one degree of freedom, where the step is the shifted normal's square alone.
  fn gamma_draws(&self) -> Option<crate::euler::GammaDraws<T>> {
    let df = self.degrees_of_freedom();
    (df > T::one()).then(|| crate::euler::GammaDraws {
      first: (
        (df - T::one()) / T::from_usize_(2),
        T::from_usize_(2),
        T::zero(),
      ),
      second: None,
    })
  }

  /// The draws whose level `gcut` reaches `j`; the kernel keeps those before it.
  fn series_terms(&self) -> Option<u32> {
    Some(drawn_terms(self.j) as u32)
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}
