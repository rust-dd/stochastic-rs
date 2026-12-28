//! Cramér–von Mises test of the pseudo-observations' Rosenblatt transform `E_i` against
//! independence; the parametric-bootstrap p-value holds for estimated parameters.
//!
//! $$
//! S_n = \sum_{i=1}^n \bigl(D_n(\mathbf E_i) - E_{i1}E_{i2}\bigr)^2,\qquad
//! \mathbf E_i = \bigl(U_{i2},\ \partial_v C(U_{i1}, U_{i2})\bigr)
//! $$
//!
//! Reference: Genest et al. (2009), eqs. (5), (9), App. D, DOI 10.1016/j.insmatheco.2007.10.005.
//! Reference: Rosenblatt, M. (1952), Ann. Math. Stat. 23(3), 470–472, DOI 10.1214/aoms/1177729394.
//! Reference: Phipson & Smyth (2010), 9(1), Art. 39, DOI 10.2202/1544-6115.1585.

use ndarray::Array2;
use ndarray::ArrayView2;
use ndarray::Axis;
use ndarray::stack;

use crate::empirical::EmpiricalCopula2D;
use crate::error::CopulaError;
use crate::traits::BivariateExt;

mod bootstrap;

pub use bootstrap::gof_cramer_von_mises;
pub use bootstrap::gof_cramer_von_mises_parallel;

/// Rosenblatt transform `(v, ∂_v C(u, v))` of the rows of `x` (Rosenblatt 1952).
/// Uniform only for a continuous conditional, which `MarshallOlkin`'s singular part is not.
pub fn rosenblatt<C: BivariateExt + ?Sized>(
  copula: &C,
  x: ArrayView2<f64>,
) -> Result<Array2<f64>, CopulaError> {
  let conditional = copula.partial_derivative(x)?;
  Ok(stack![Axis(1), x.column(1), conditional.view()])
}

/// Cramér–von Mises distance between the empirical distribution function `D_n` of the rows `E_i` of
/// `r` and the product copula, `Σ_i (D_n(E_i) − E_{i1} E_{i2})²`.
pub fn cramer_von_mises_independence(r: ArrayView2<f64>) -> f64 {
  let n = r.nrows();
  if n == 0 {
    return 0.0;
  }
  let pairs = r.slice(ndarray::s![.., ..2]);
  let data = pairs.as_standard_layout();
  let points = data.as_slice().unwrap().as_chunks::<2>().0;
  let cdf = EmpiricalCopula2D::cdf_pairs(points, pairs);
  points.iter().zip(cdf).fold(0.0, |sum, (p, empirical)| {
    sum + (empirical - p[0] * p[1]).powi(2)
  })
}

fn finite(statistic: f64, what: &str) -> Result<f64, CopulaError> {
  if statistic.is_finite() {
    return Ok(statistic);
  }
  Err(CopulaError::Numerical(format!(
    "the {what} statistic is {statistic:?}: the h-function is not finite on this sample"
  )))
}

/// Settings of the parametric-bootstrap test.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct GofConfig {
  /// Bootstrap replications behind the p-value, which is at least `1/(replications + 1)`: a
  /// rejection at `alpha` needs `replications ≥ ⌊1/alpha⌋`.
  pub replications: usize,
  /// Significance level of the rejection decision.
  pub alpha: f64,
}

impl Default for GofConfig {
  fn default() -> Self {
    Self {
      replications: 200,
      alpha: 0.05,
    }
  }
}

impl GofConfig {
  /// Sets the bootstrap sample count. Panics for zero replications.
  #[must_use]
  pub fn with_replications(mut self, replications: usize) -> Self {
    Self::check_replications(replications);
    self.replications = replications;
    self
  }

  /// Sets the significance level. Panics unless `0 < alpha < 1`.
  #[must_use]
  pub fn with_alpha(mut self, alpha: f64) -> Self {
    Self::check_alpha(alpha);
    self.alpha = alpha;
    self
  }

  fn check_replications(replications: usize) {
    assert!(
      replications > 0,
      "replications must satisfy `replications > 0`, got replications = {replications:?}"
    );
  }

  fn check_alpha(alpha: f64) {
    assert!(
      alpha > 0.0 && alpha < 1.0,
      "alpha must satisfy `0.0 < alpha < 1.0`, got alpha = {alpha:?}"
    );
  }
}

/// Result of the bootstrap goodness-of-fit test.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GofResult {
  /// Statistic on the data.
  pub statistic: f64,
  /// Bootstrap p-value `(1 + #{S* ≥ S})/(N + 1)` (Phipson & Smyth 2010); Appendix D's strict `>`
  /// differs only on exact ties.
  pub p_value: f64,
  /// Number of bootstrap replications.
  pub replications: usize,
  /// Significance level the decision was taken at.
  pub alpha: f64,
  /// `p_value < alpha`.
  pub rejects_null: bool,
}

impl stochastic_rs_distributions::traits::HypothesisTest for GofResult {
  fn statistic(&self) -> f64 {
    self.statistic
  }

  fn null_rejected(&self) -> Option<bool> {
    Some(self.rejects_null)
  }
}

/// Pseudo-observations `rank / (n + 1)` of raw data, a tie group taking the mean of its ranks; a
/// column holding a NaN is all NaN.
pub fn pseudo_observations(data: ArrayView2<f64>) -> Array2<f64> {
  let mut out = Array2::<f64>::zeros(data.raw_dim());
  rank_columns(data, &mut out, &mut Vec::new());
  out
}

// NaNs invalidate the entire column. For the other values, reversing negative bit patterns
// and setting the high bit on positive ones gives numeric order with one key for both zeros.
fn rank_key(x: f64) -> u64 {
  const SIGN: u64 = 1 << 63;
  if x == 0.0 {
    SIGN
  } else if x.is_sign_negative() {
    !x.to_bits()
  } else {
    x.to_bits() | SIGN
  }
}

fn rank_columns(data: ArrayView2<f64>, out: &mut Array2<f64>, order: &mut Vec<(u64, usize)>) {
  let n = data.nrows();
  for (j, column) in data.columns().into_iter().enumerate() {
    if column.iter().any(|x| x.is_nan()) {
      out.column_mut(j).fill(f64::NAN);
      continue;
    }
    order.clear();
    order.extend(column.iter().enumerate().map(|(i, &x)| (rank_key(x), i)));
    order.sort_unstable_by_key(|&(key, _)| key);
    let mut start = 0;
    while start < n {
      let mut end = start + 1;
      while end < n && order[end].0 == order[start].0 {
        end += 1;
      }
      let rank = (start + end + 1) as f64 / 2.0 / (n + 1) as f64;
      for &(_, i) in &order[start..end] {
        out[(i, j)] = rank;
      }
      start = end;
    }
  }
}

#[cfg(test)]
mod tests;
