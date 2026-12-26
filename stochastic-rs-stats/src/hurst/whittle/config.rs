use std::f64::consts::PI;

use super::Whittle;

impl Whittle {
  /// Sets the intraday observations per day. Panics unless `m >= 1`.
  #[must_use]
  pub fn with_m(mut self, m: usize) -> Self {
    assert_m(m);
    self.m = m;
    self
  }

  /// Sets the time step in years. Panics unless `delta` is finite and positive.
  #[must_use]
  pub fn with_delta(mut self, delta: f64) -> Self {
    assert_delta(delta);
    self.delta = delta;
    self
  }

  /// Sets the near-zero expansion cutoff. Panics unless `0 < psi < π`.
  #[must_use]
  pub fn with_psi(mut self, psi: f64) -> Self {
    assert_psi(psi);
    self.psi = psi;
    self
  }

  /// Sets the number of alias pairs in the spectral sum, with at least one pair used.
  #[must_use]
  pub fn with_k_trunc(mut self, k_trunc: usize) -> Self {
    self.k_trunc = k_trunc;
    self
  }

  /// Sets the Taylor order for the low-frequency correction, capped at 20 in the fit.
  #[must_use]
  pub fn with_j_max(mut self, j_max: usize) -> Self {
    self.j_max = j_max;
    self
  }
}

#[track_caller]
pub(super) fn assert_m(m: usize) {
  assert!(m >= 1, "m must satisfy `m >= 1`, got m = {m:?}");
}

#[track_caller]
pub(super) fn assert_delta(delta: f64) {
  assert!(
    delta.is_finite(),
    "delta must satisfy `delta.is_finite()`, got delta = {delta:?}"
  );
  assert!(
    delta > 0.0,
    "delta must satisfy `delta > 0.0`, got delta = {delta:?}"
  );
}

#[track_caller]
pub(super) fn assert_psi(psi: f64) {
  assert!(
    psi > 0.0 && psi < PI,
    "psi must satisfy `0.0 < psi < {PI:?}`, got psi = {psi:?}"
  );
}
