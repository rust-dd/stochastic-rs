//! Baum–Welch estimation: Rabiner's reestimates, stopped on Aitken's estimate of what EM has left.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;

use super::GaussianHmm;
use super::HmmFit;
use crate::StatsError;
use crate::input::as_slice_or_copy;
use crate::input::reject_constant;
use crate::input::validate;
use crate::optim::certificate::Stop;
use crate::optim::certificate::rounding;
use crate::traits::RealExt;

impl GaussianHmm {
  /// Baum–Welch EM, up to `max_iter` updates, until [`HmmFit::converged`]; panics as `new`; `Err`,
  /// the last full update kept, on fewer than 2, non-finite or constant points, or under/overflow.
  pub fn baum_welch(
    &mut self,
    observations: ArrayView1<f64>,
    max_iter: usize,
    tol: f64,
  ) -> Result<HmmFit, StatsError> {
    self.assert_parameters();
    let k = self.n_states();
    let y = as_slice_or_copy(observations);
    validate(&y, 2)?;
    reject_constant(&y, "constant series")?;
    let n = observations.len();
    let mean = y.iter().sum::<f64>() / n as f64;
    // Rabiner (1989), §V.D, eq. (113b): a reestimated variance is held at a floor δ, here 1e-8 of
    // the observations' sample variance, so that rescaling the data rescales the fit.
    let variance_floor = 1e-8 * y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    if !(variance_floor > 0.0 && variance_floor.is_finite()) {
      return Err(StatsError::Numerical {
        stage: "sample variance",
      });
    }
    let mut recent = [f64::NAN; 3];
    let mut iterations = 0;
    let stop = loop {
      let (gamma, xi_sum, ll) = if self.in_log_space() {
        self.log_expectations(observations)
      } else {
        self.expectations(observations)
      };
      if !ll.is_finite() {
        return Err(StatsError::Numerical {
          stage: "forward pass",
        });
      }
      recent = [recent[1], recent[2], ll];
      let noise = rounding(ll, n);
      if settled(recent, tol, noise) && self.initial_gain(&gamma) <= tol.max(noise) {
        break Stop::Converged;
      }
      if iterations == max_iter {
        break Stop::Capped;
      }
      self.reestimate(observations, &gamma, &xi_sum, variance_floor)?;
      iterations += 1;
    };
    let floor = variance_floor.sqrt();
    let stop = (self.stds.iter().position(|std| *std <= floor)).map_or(stop, Stop::Bound);
    let names = (0..k).map(|s| format!("std[{s}]")).collect::<Vec<_>>();
    let names = names.iter().map(String::as_str).collect::<Vec<_>>();
    Ok(HmmFit {
      iterations,
      log_likelihood: recent[2],
      converged: stop.converged(),
      message: stop.message(&names),
    })
  }

  /// What the best one-state initial distribution gains in log-likelihood, `ln max_s γ_1(s)/π_s`
  /// over the states `π` admits: the likelihood is linear in `π`, whose update stalls near a zero.
  fn initial_gain(&self, gamma: &Array2<f64>) -> f64 {
    let admitted = (0..self.n_states()).filter(|s| self.initial[*s] > 0.0);
    f64::max_or_nan_fold(admitted.map(|s| gamma[[0, s]] / self.initial[s])).ln()
  }

  /// Rabiner's reestimates (40a) to (40c) from `γ` and `Σ_t ξ_t`, a variance held at the floor;
  /// `Err`, the model untouched, on an emission variance that is not finite.
  fn reestimate(
    &mut self,
    observations: ArrayView1<f64>,
    gamma: &Array2<f64>,
    xi_sum: &Array2<f64>,
    variance_floor: f64,
  ) -> Result<(), StatsError> {
    let (n, k) = gamma.dim();
    let totals: Array1<f64> = (0..k)
      .map(|s| (0..n).map(|t| gamma[[t, s]]).sum::<f64>())
      .collect::<Vec<_>>()
      .into();
    let mut emission = Vec::with_capacity(k);
    for s in 0..k {
      if totals[s] > 1e-12 {
        let mu = (0..n).map(|t| gamma[[t, s]] * observations[t]).sum::<f64>() / totals[s];
        let var = (0..n)
          .map(|t| gamma[[t, s]] * (observations[t] - mu).powi(2))
          .sum::<f64>()
          / totals[s];
        if !var.is_finite() {
          return Err(StatsError::Numerical {
            stage: "emission variance",
          });
        }
        emission.push(Some((mu, var)));
      } else {
        emission.push(None);
      }
    }
    for s in 0..k {
      self.initial[s] = gamma[[0, s]];
    }
    // Rabiner's (40b) divides by `Σ_t γ_t(i)`, which (38) makes this row's sum; the row's own sum
    // keeps it a probability vector (43b) to rounding even where the state's mass is subnormal.
    for i in 0..k {
      let row = (0..k).map(|j| xi_sum[[i, j]]).sum::<f64>();
      if row > 0.0 {
        for j in 0..k {
          self.transitions[[i, j]] = xi_sum[[i, j]] / row;
        }
      }
    }
    for (s, update) in emission.into_iter().enumerate() {
      if let Some((mu, var)) = update {
        self.means[s] = mu;
        self.stds[s] = var.max(variance_floor).sqrt();
      }
    }
    Ok(())
  }
}

/// Whether EM had `tol` or the sum's rounding at most left to gain before the last of three
/// log-likelihoods: Aitken's `Δ / (1 − a)` at the rate `a` of the two gains, a rate in `[0, 1)`.
fn settled(recent: [f64; 3], tol: f64, rounding: f64) -> bool {
  let (before, last) = (recent[1] - recent[0], recent[2] - recent[1]);
  if before.is_nan() {
    return false;
  }
  if last.abs() <= rounding {
    return true;
  }
  let rate = last / before;
  (0.0..1.0).contains(&rate) && last / (1.0 - rate) <= tol.max(rounding)
}

#[cfg(test)]
mod tests;
