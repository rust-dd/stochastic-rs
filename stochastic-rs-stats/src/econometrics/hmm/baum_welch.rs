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
      // At the cap the last update's log-likelihood is all that is left to read.
      let (expectations, ll) = if iterations == max_iter {
        (None, self.log_likelihood(observations))
      } else if self.in_log_space() {
        let (gamma, xi_sum, ll) = self.log_expectations(observations);
        (Some((gamma, xi_sum)), ll)
      } else {
        let (gamma, xi_sum, ll) = self.expectations(observations);
        (Some((gamma, xi_sum)), ll)
      };
      if !ll.is_finite() {
        return Err(StatsError::Numerical {
          stage: "forward pass",
        });
      }
      recent = [recent[1], recent[2], ll];
      if settled(recent, tol, rounding(ll, n)) {
        break Stop::Converged;
      }
      let Some((gamma, xi_sum)) = expectations else {
        break Stop::Capped;
      };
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

/// Whether EM has `tol` or the sum's rounding at most left to gain after the last of three
/// log-likelihoods: Aitken's `Δ a / (1 − a)` at the rate `a` of the two gains, a rate in `[0, 1)`.
fn settled(recent: [f64; 3], tol: f64, rounding: f64) -> bool {
  let (before, last) = (recent[1] - recent[0], recent[2] - recent[1]);
  if before.is_nan() {
    return false;
  }
  if last.abs() <= rounding {
    return true;
  }
  let rate = last / before;
  (0.0..1.0).contains(&rate) && last * rate / (1.0 - rate) <= tol.max(rounding)
}

#[cfg(test)]
mod tests;
