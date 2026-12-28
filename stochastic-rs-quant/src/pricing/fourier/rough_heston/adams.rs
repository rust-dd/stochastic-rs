//! The fractional Adams scheme for the rough Heston Riccati equation, its corrector solved exactly.
//!
//! $$
//! \hat h_{k+1} = \sum_{0\le j\le k} a_{j,k+1}F(z,\hat h_j) + a_{k+1,k+1}F(z,\hat h_{k+1}),\qquad
//! a_{j,k+1} = \tfrac{\Delta^\alpha}{\Gamma(\alpha+2)}
//! \bigl((k-j+2)^{\alpha+1} + (k-j)^{\alpha+1} - 2(k-j+1)^{\alpha+1}\bigr)
//! $$
//!
//! Reference: El Euch & Rosenbaum (2019), Math. Finance 29, 3–38, (26)–(27), DOI 10.1111/mafi.12173
//! Reference: Diethelm et al. (2002), Nonlinear Dyn. 29, 3–22, DOI 10.1023/A:1016592219341

use ndarray::Array1;
use stochastic_rs_distributions::special::gamma;

use super::LogChf;
use super::Riccati;
use super::RoughHestonParams;
use super::scalar::RiccatiScalar;

/// How (26)'s implicit term is met: `Solved` takes its quadratic's root, stable at any step.
#[derive(Clone, Copy, Debug)]
pub(super) enum Corrector {
  Solved,
  /// The predictor put into (26) once: explicit, so stable only while `ν|A|Δ^α ≲ 1.3`.
  #[cfg(test)]
  Predicted,
}

/// (27)'s weights without `Δ^α/Γ(α+2)`, and the same rule at order `1 − α` for `I^{1−α}h(t_N)`.
#[derive(Clone, Debug)]
pub(super) struct Adams {
  alpha: f64,
  steps: usize,
  /// `a_{0,k+1}`'s factor, by `k`.
  pub(super) first: Array1<f64>,
  /// `a_{j,k+1}`'s factor, by `k − j`.
  pub(super) second_difference: Array1<f64>,
  fractional: Array1<f64>,
}

fn first_weight(k: usize, order: f64) -> f64 {
  let k = k as f64;
  k.powf(order + 1.0) - (k - order) * (k + 1.0).powf(order)
}

fn second_difference(m: usize, order: f64) -> f64 {
  let m = m as f64;
  (m + 2.0).powf(order + 1.0) + m.powf(order + 1.0) - 2.0 * (m + 1.0).powf(order + 1.0)
}

impl Adams {
  /// `alpha` in `(½, 1]`, 1 being the classical equation; `steps ≥ 1`.
  pub(super) fn new(alpha: f64, steps: usize) -> Self {
    let rest = 1.0 - alpha;
    let last = steps - 1;
    let fractional = (0..=steps).map(|j| match j {
      0 => first_weight(last, rest),
      j if j == steps => 1.0,
      j => second_difference(last - j, rest),
    });
    Self {
      alpha,
      steps,
      first: (0..steps).map(|k| first_weight(k, alpha)).collect(),
      second_difference: (0..steps).map(|m| second_difference(m, alpha)).collect(),
      fractional: fractional.collect(),
    }
  }

  /// `ĥ` on the grid `t_k = kt/N`, from `ĥ₀ = 0`.
  pub(super) fn path<S: RiccatiScalar>(
    &self,
    t: f64,
    z: S,
    riccati: &Riccati,
    corrector: Corrector,
  ) -> Vec<S> {
    let dt = t / self.steps as f64;
    let c = dt.powf(self.alpha) / gamma(self.alpha + 2.0);
    let moment = Riccati::moment(z);
    let mut h = Vec::with_capacity(self.steps + 1);
    let mut f = Vec::with_capacity(self.steps + 1);
    h.push(S::ZERO);
    f.push(moment);
    // Each lane accumulates a different future time, in the same order as the scalar history.
    const WIDTH: usize = 8;
    let weights = self
      .second_difference
      .as_slice()
      .expect("contiguous weights");
    for start in (0..self.steps).step_by(WIDTH) {
      let count = (self.steps - start).min(WIDTH);
      let mut sums = [S::ZERO; WIDTH];
      for (i, sum) in sums[..count].iter_mut().enumerate() {
        *sum = f[0] * self.first[start + i];
      }
      if count == WIDTH {
        for (&value, w) in f[1..]
          .iter()
          .zip(weights[..start + WIDTH - 1].windows(WIDTH).rev())
        {
          for i in 0..WIDTH {
            sums[i] = sums[i] + value * w[i];
          }
        }
      } else {
        for (i, sum) in sums[..count].iter_mut().enumerate() {
          for j in 1..=start {
            *sum = *sum + f[j] * weights[start + i - j];
          }
        }
      }
      for (i, &sum) in sums[..count].iter().enumerate() {
        let k = start + i;
        let history = (start + 1..=k).fold(sum, |acc, j| acc + f[j] * weights[k - j]);
        let next = match corrector {
          Corrector::Solved => riccati.implicit(moment, z, c, history * c),
          #[cfg(test)]
          Corrector::Predicted => {
            let rectangle =
              |m: usize| ((m + 1) as f64).powf(self.alpha) - (m as f64).powf(self.alpha);
            let predictor = (0..=k).fold(S::ZERO, |sum, j| sum + f[j] * rectangle(k - j));
            let predicted = predictor * (c * (self.alpha + 1.0));
            (history + riccati.rhs(moment, z, predicted)) * c
          }
        };
        h.push(next);
        f.push(riccati.rhs(moment, z, next));
      }
    }
    h
  }

  /// `(I¹h, I^{1−α}h)` at `t` of a grid function: the trapezoid, and (27)'s rule at `1 − α`.
  pub(super) fn integrals<S: RiccatiScalar>(&self, t: f64, h: &[S]) -> (S, S) {
    let dt = t / self.steps as f64;
    let rest = 1.0 - self.alpha;
    let ends = (h[0] + h[self.steps]) * 0.5;
    let trapezoid = h.iter().fold(-ends, |sum, &value| sum + value) * dt;
    let weighted = h.iter().zip(&self.fractional);
    let fractional = weighted.fold(S::ZERO, |sum, (&value, &weight)| sum + value * weight);
    (trapezoid, fractional * (dt.powf(rest) / gamma(rest + 2.0)))
  }
}

/// El Euch & Rosenbaum's (23) on the scheme's grid: `κθ·I¹h + V₀·I^{1−α}h`.
#[derive(Clone, Debug)]
pub(super) struct AdamsCf {
  pub(super) params: RoughHestonParams,
  pub(super) riccati: Riccati,
  scheme: Adams,
}

impl AdamsCf {
  pub(super) fn new(params: RoughHestonParams, steps: usize) -> Self {
    Self {
      params,
      riccati: Riccati::of(&params),
      scheme: Adams::new(params.alpha(), steps),
    }
  }
}

impl LogChf for AdamsCf {
  fn log_chf<S: RiccatiScalar>(&self, t: f64, z: S) -> S {
    let h = self.scheme.path(t, z, &self.riccati, Corrector::Solved);
    let (whole, fractional) = self.scheme.integrals(t, &h);
    whole * (self.params.kappa * self.params.theta) + fractional * self.params.v0
  }
}
