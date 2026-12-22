//! CIR clock coordinates whose first exponential moment lasts through the last quote.
//! Reference: Kim (2021), eqs. (2)–(5), arXiv:2101.11001
//! Reference: Keller-Ressel (2011), Thm. 4.1, arXiv:0802.1823

use ndarray::Array2;
use num_complex::Complex64;

use super::N_PARAMS;
use super::param_bounds;
use super::to_cgmysv_params;
use crate::calibration::stencil::derivative;
use crate::pricing::cgmysv::CgmysvParams;

const KAPPA: usize = 3;
const ZETA: usize = 5;

/// The same relative room used by the logit at a box edge.
pub(super) const INTERIOR: f64 = 1e-6;

/// Last feasible float towards the opposite end. Finite even for an open moment domain.
fn edge(mut inside: f64, mut other: f64, feasible: impl Fn(f64) -> bool) -> f64 {
  if feasible(other) {
    return other;
  }
  loop {
    let mid = 0.5 * (inside + other);
    if mid == inside || mid == other {
      return inside;
    }
    if feasible(mid) {
      inside = mid;
    } else {
      other = mid;
    }
  }
}

pub(super) fn moment_rate(p: &CgmysvParams) -> f64 {
  p.psi_std_cgmy(-Complex64::i()).re
}

/// Map the fraction along one interval to the same fraction along another one.
fn rescale(x: f64, from: (f64, f64), to: (f64, f64)) -> f64 {
  if from == to {
    return x;
  }
  let share = (x - from.0) / (from.1 - from.0);
  (to.0 + share * (to.1 - to.0)).clamp(to.0, to.1)
}

/// On explosion, the lifetime is the integral from ρ to ∞ of 1/(ζ²B²/2 − κB + ψ). It decreases
/// with ζ and increases with κ (for negative ρ pair B < 0 with −B in the derivative).
fn map(mut p: CgmysvParams, tau: f64, inverse: bool) -> CgmysvParams {
  if tau == 0.0 {
    return p;
  }
  let psi = moment_rate(&p);
  let (k, z) = (param_bounds()[KAPPA], param_bounds()[ZETA]);
  let feasible = |kappa, zeta| {
    let at = CgmysvParams { kappa, zeta, ..p };
    tau < at.explosion_time(psi)
  };
  let convert = |x, from, to| {
    if inverse {
      rescale(x, to, from)
    } else {
      rescale(x, from, to)
    }
  };
  // On very long maturities even ζ's floor can explode. Reserve a nonempty interval above it.
  let room = 1.0 - INTERIOR;
  let lower = edge(k.1, k.0, |v| feasible(v, z.0 / (room * room)));
  let kappa = convert(p.kappa, k, (lower, k.1));
  let physical = if inverse {
    p.kappa.clamp(lower, k.1)
  } else {
    kappa
  };
  let max = z.1 / room;
  let boundary = edge(z.0 / room, max, |v| feasible(physical, v));
  let upper = if boundary == max {
    z.1
  } else {
    boundary * room
  };
  p.kappa = kappa;
  p.zeta = convert(p.zeta, z, (z.0, upper));
  p
}

pub(super) fn coordinates(values: &[f64], tau: f64) -> Vec<f64> {
  super::to_vec(&map(to_cgmysv_params(values), tau, true))
}

pub(super) fn values(point: &[f64], tau: f64) -> CgmysvParams {
  map(to_cgmysv_params(point), tau, false)
}

/// The two coupled rows before logistic scaling. No pricing noise enters these differences.
pub(super) fn jacobian(point: &[f64], tau: f64) -> Array2<f64> {
  let mut result = Array2::eye(N_PARAMS);
  let mut moved = point.to_vec();
  for j in [0, 1, 2, KAPPA, ZETA, 6] {
    let h = f64::EPSILON.cbrt() * (1.0 + point[j].abs());
    let slope = derivative(point[j], h, param_bounds()[j], |x| {
      moved[j] = x;
      let p = values(&moved, tau);
      ndarray::array![p.kappa - moved[KAPPA], p.zeta - moved[ZETA]]
    });
    moved[j] = point[j];
    result[(KAPPA, j)] += slope[0];
    result[(ZETA, j)] += slope[1];
  }
  result
}
