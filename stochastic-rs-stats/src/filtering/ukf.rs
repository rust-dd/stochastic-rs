//! Unscented Kalman filter, one forward step.
//!
//! With additive noise, the measurement uses fresh sigma points from the predicted covariance.
//!
//! Reference: Särkkä (2013), Bayesian Filtering and Smoothing, Alg. 5.14, DOI 10.1017/CBO9781139344203
//! Reference: Julier & Uhlmann (2004), Proc. IEEE 92(3), 401-422, DOI: 10.1109/JPROC.2003.823141
//! Reference: Wan & van der Merwe (2000), IEEE AS-SPCC, 153-158, DOI: 10.1109/ASSPCC.2000.882463

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;
use stochastic_rs_distributions::linalg::inverse;
use stochastic_rs_distributions::linalg::spd_cholesky_lower;
use stochastic_rs_distributions::linalg::symmetric_eigen;

use crate::StatsError;

/// State estimate (mean + covariance) on entry to / exit from a UKF step.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct UkfState {
  /// State posterior mean.
  pub mean: Array1<f64>,
  /// State posterior covariance.
  pub covariance: Array2<f64>,
}

impl UkfState {
  /// Both covariance axes follow the order of the mean vector.
  pub const fn new(mean: Array1<f64>, covariance: Array2<f64>) -> Self {
    Self { mean, covariance }
  }
}

/// Sigma-point parameters of [`unscented_kalman_step`] (Wan & van der Merwe 2000); all finite,
/// `alpha > 0`, `n + kappa > 0` (`n` the state dimension) and `n + lambda` finite and positive.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct UkfTuning {
  /// Spread of the sigma points; `lambda = alpha^2 (n + kappa) - n` cancels `n + lambda` to 0
  /// below about 1e-8 and overflows it above about 1e154.
  pub alpha: f64,
  /// Prior knowledge of the state's distribution; 2 is optimal for a Gaussian.
  pub beta: f64,
  /// Secondary scaling of the sigma points.
  pub kappa: f64,
}

impl Default for UkfTuning {
  fn default() -> Self {
    Self {
      alpha: 1e-3,
      beta: 2.0,
      kappa: 0.0,
    }
  }
}

impl UkfTuning {
  /// Sets the sigma-point spread. Panics unless `alpha` is finite and positive.
  #[must_use]
  pub fn with_alpha(mut self, alpha: f64) -> Self {
    assert_alpha(alpha);
    self.alpha = alpha;
    self
  }

  /// Sets the prior correction to the covariance weights. Panics unless `beta` is finite.
  #[must_use]
  pub fn with_beta(mut self, beta: f64) -> Self {
    assert_beta(beta);
    self.beta = beta;
    self
  }

  /// Sets the scale offset. Panics unless `kappa` is finite. The step checks `n + kappa > 0`.
  #[must_use]
  pub fn with_kappa(mut self, kappa: f64) -> Self {
    assert_kappa(kappa);
    self.kappa = kappa;
    self
  }
}

/// Additive UKF step. Errors on a non-PD prior, indefinite prediction or singular innovation.
/// Panics unless shapes agree and `tuning` is in range.
pub fn unscented_kalman_step<F, H>(
  prior: &UkfState,
  transition: F,
  measurement: H,
  process_cov: ArrayView2<f64>,
  measurement_cov: ArrayView2<f64>,
  observation: ArrayView1<f64>,
  tuning: UkfTuning,
) -> Result<UkfState, StatsError>
where
  F: Fn(ArrayView1<f64>) -> Array1<f64>,
  H: Fn(ArrayView1<f64>) -> Array1<f64>,
{
  let n = prior.mean.len();
  assert!(
    prior.covariance.dim() == (n, n),
    "prior.covariance must satisfy `prior.covariance.dim() == (n, n)`, got prior.covariance.dim() = {:?}, n = {n}",
    prior.covariance.dim()
  );
  assert!(
    process_cov.dim() == (n, n),
    "process_cov must satisfy `process_cov.dim() == (n, n)`, got process_cov.dim() = {:?}, n = {n}",
    process_cov.dim()
  );
  let m = observation.len();
  assert!(
    measurement_cov.dim() == (m, m),
    "measurement_cov must satisfy `measurement_cov.dim() == (m, m)`, got measurement_cov.dim() = {:?}, m = {m}",
    measurement_cov.dim()
  );

  let transform = UnscentedTransform::new(tuning, n);
  let mut points = Array2::zeros((2 * n + 1, n));
  let prediction = transform.predict(prior, transition, process_cov, &mut points)?;
  let innovation = transform.measure(&prediction, measurement, measurement_cov, &mut points)?;
  correct(prediction, innovation, observation)
}

struct UnscentedTransform {
  scale: f64,
  centre_covariance_weight: f64,
  outer_weight: f64,
}

struct Measurement {
  mean: Array1<f64>,
  covariance: Array2<f64>,
  cross: Array2<f64>,
}

impl UnscentedTransform {
  fn new(tuning: UkfTuning, n: usize) -> Self {
    let UkfTuning { alpha, beta, kappa } = tuning;
    let lambda = alpha * alpha * (n as f64 + kappa) - n as f64;
    assert_tuning(tuning, n, lambda);
    let total = n as f64 + lambda;
    Self {
      scale: total.sqrt(),
      centre_covariance_weight: lambda / total + 1.0 - alpha * alpha + beta,
      outer_weight: 1.0 / (2.0 * total),
    }
  }

  fn sigma_points(&self, points: &mut Array2<f64>, mean: &Array1<f64>, root: &Array2<f64>) {
    let n = mean.len();
    points.row_mut(0).assign(mean);
    for i in 0..n {
      for j in 0..n {
        let offset = self.scale * root[[j, i]];
        points[[1 + i, j]] = mean[j] + offset;
        points[[1 + n + i, j]] = mean[j] - offset;
      }
    }
  }

  fn centre(&self, points: &mut Array2<f64>) -> Array1<f64> {
    // Summing deviations avoids cancellation against a large negative central weight.
    let mut mean = Array1::zeros(points.ncols());
    for row in points.rows().into_iter().skip(1) {
      for j in 0..row.len() {
        mean[j] += self.outer_weight * (row[j] - points[[0, j]]);
      }
    }
    mean += &points.row(0);
    *points -= &mean;
    mean
  }

  fn covariance(&self, x: &Array2<f64>, y: &Array2<f64>, mut out: Array2<f64>) -> Array2<f64> {
    for i in 0..x.nrows() {
      let weight = if i == 0 {
        self.centre_covariance_weight
      } else {
        self.outer_weight
      };
      for r in 0..x.ncols() {
        for c in 0..y.ncols() {
          out[[r, c]] += weight * x[[i, r]] * y[[i, c]];
        }
      }
    }
    out
  }

  fn predict(
    &self,
    prior: &UkfState,
    transition: impl Fn(ArrayView1<f64>) -> Array1<f64>,
    process_cov: ArrayView2<f64>,
    points: &mut Array2<f64>,
  ) -> Result<UkfState, StatsError> {
    let n = prior.mean.len();
    let root = spd_cholesky_lower(prior.covariance.view())
      .ok_or(StatsError::Singular("prior covariance"))?;
    self.sigma_points(points, &prior.mean, &root);
    for mut row in points.rows_mut() {
      let propagated = transition(row.view());
      assert!(
        propagated.len() == n,
        "transition's output must satisfy `output.len() == n`, got output.len() = {}, n = {n}",
        propagated.len()
      );
      row.assign(&propagated);
    }
    let mean = self.centre(points);
    let covariance = self.covariance(points, points, process_cov.to_owned());
    Ok(UkfState::new(mean, covariance))
  }

  fn measure(
    &self,
    prediction: &UkfState,
    measurement: impl Fn(ArrayView1<f64>) -> Array1<f64>,
    measurement_cov: ArrayView2<f64>,
    points: &mut Array2<f64>,
  ) -> Result<Measurement, StatsError> {
    let m = measurement_cov.nrows();
    let root = predicted_root(prediction.covariance.view())
      .ok_or(StatsError::Singular("predicted covariance"))?;
    self.sigma_points(points, &prediction.mean, &root);
    let mut measured = Array2::zeros((points.nrows(), m));
    for (i, row) in points.rows().into_iter().enumerate() {
      let z = measurement(row);
      assert!(
        z.len() == m,
        "measurement's output must satisfy `output.len() == m`, got output.len() = {}, m = {m}",
        z.len()
      );
      measured.row_mut(i).assign(&z);
    }
    let mean = self.centre(&mut measured);
    *points -= &prediction.mean;
    let covariance = self.covariance(&measured, &measured, measurement_cov.to_owned());
    let cross = self.covariance(points, &measured, Array2::zeros((points.ncols(), m)));
    Ok(Measurement {
      mean,
      covariance,
      cross,
    })
  }
}

// A deterministic transition can collapse a direction. Its zero variance needs no jitter.
fn predicted_root(covariance: ArrayView2<f64>) -> Option<Array2<f64>> {
  if let Some(root) = spd_cholesky_lower(covariance) {
    return Some(root);
  }
  let (values, mut vectors) = symmetric_eigen(covariance)?;
  let tolerance = f64::EPSILON * values.len() as f64 * values.last()?.abs();
  for (mut column, &value) in vectors.columns_mut().into_iter().zip(&values) {
    if !value.is_finite() || value < -tolerance {
      return None;
    }
    column *= value.max(0.0).sqrt();
  }
  Some(vectors)
}

fn correct(
  mut prediction: UkfState,
  measured: Measurement,
  observation: ArrayView1<f64>,
) -> Result<UkfState, StatsError> {
  let s_inv =
    inverse(measured.covariance.view()).ok_or(StatsError::Singular("innovation covariance"))?;
  let gain = measured.cross.dot(&s_inv);
  let residual = &observation - &measured.mean;
  prediction.mean += &gain.dot(&residual);
  prediction.covariance -= &gain.dot(&measured.covariance).dot(&gain.t());
  Ok(prediction)
}

#[track_caller]
fn assert_alpha(alpha: f64) {
  assert!(
    alpha.is_finite(),
    "tuning.alpha must satisfy `tuning.alpha.is_finite()`, got tuning.alpha = {alpha:?}"
  );
  assert!(
    alpha > 0.0,
    "tuning.alpha must satisfy `tuning.alpha > 0.0`, got tuning.alpha = {alpha:?}"
  );
}

#[track_caller]
fn assert_beta(beta: f64) {
  assert!(
    beta.is_finite(),
    "tuning.beta must satisfy `tuning.beta.is_finite()`, got tuning.beta = {beta:?}"
  );
}

#[track_caller]
fn assert_kappa(kappa: f64) {
  assert!(
    kappa.is_finite(),
    "tuning.kappa must satisfy `tuning.kappa.is_finite()`, got tuning.kappa = {kappa:?}"
  );
}

#[track_caller]
#[inline(never)]
fn assert_tuning(tuning: UkfTuning, n: usize, lambda: f64) {
  let UkfTuning { alpha, beta, kappa } = tuning;
  assert_alpha(alpha);
  assert_beta(beta);
  assert_kappa(kappa);
  let spread = n as f64 + kappa;
  assert!(
    spread > 0.0,
    "n + tuning.kappa must satisfy `n + tuning.kappa > 0.0`, got n + tuning.kappa = {spread:?}, n = {n}"
  );
  let total = n as f64 + lambda;
  assert!(
    total.is_finite() && total > 0.0,
    "n + lambda must satisfy `(n + lambda).is_finite() && n + lambda > 0.0`, got n + lambda = {total:?}, lambda = {lambda:?}, n = {n}"
  );
}

#[cfg(test)]
mod tests;
