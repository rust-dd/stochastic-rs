//! Real Laplace transform of the Wishart process, including singular covariances.
//! Reference: Ahdida & Alfonsi (2013), Proposition 4, DOI 10.1214/12-AAP863

use ndarray::Array1;
use ndarray::Array2;

use super::drift_maps;
use crate::linalg::solve_lower;
use crate::traits::FloatExt;

// Diagonal drift gives the integral entry by entry. In particular a zero drift pair
// contributes exactly t, even at a pole where rounding the block exponential matters.
fn transform_maps<T: FloatExt>(a: &Array2<T>, b: &Array2<T>, t: T) -> (Array2<T>, Array2<T>) {
  let independent = Array1::from_shape_fn(b.nrows(), |i| {
    b.row(i)
      .indexed_iter()
      .all(|(j, &x)| i == j || x == T::zero())
  });
  if !independent.iter().any(|&x| x) {
    return drift_maps(a, b, t);
  }
  let (mut m, mut q) = if independent.iter().all(|&x| x) {
    (Array2::eye(b.nrows()), Array2::zeros(b.dim()))
  } else {
    drift_maps(a, b, t)
  };
  let ata = a.t().dot(a);
  for i in 0..b.nrows() {
    if !independent[i] {
      continue;
    }
    m.row_mut(i).fill(T::zero());
    m[(i, i)] = (b[(i, i)] * t).exp();
    for j in 0..b.nrows() {
      if independent[j] {
        let rate = b[(i, i)] + b[(j, j)];
        let weight = if rate == T::zero() {
          t
        } else {
          (rate * t).exp_m1() / rate
        };
        q[(i, j)] = ata[(i, j)] * weight;
      }
    }
  }
  (m, q)
}

// A singular q still admits q = L Lᵀ. A small positive direction cannot be discarded
// because the query can have an arbitrarily large loading along it.
fn covariance_factor<T: FloatExt>(q: &Array2<T>) -> Option<(Array2<f64>, bool)> {
  use stochastic_rs_distributions::linalg::spd_cholesky_lower;
  use stochastic_rs_distributions::linalg::symmetric_eigen;

  let q = q.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
  if !q.iter().all(|x| x.is_finite()) {
    return None;
  }
  if let Some(l) = spd_cholesky_lower(q.view()) {
    return Some((l, true));
  }
  let (values, mut vectors) = symmetric_eigen(q.view())?;
  let tol = T::machine_epsilon().to_f64()? * q.nrows() as f64 * values.last()?.abs();
  if values[0] < -tol {
    return None;
  }
  for (mut col, &value) in vectors.columns_mut().into_iter().zip(&values) {
    col *= value.max(0.0).sqrt();
  }
  Some((vectors, false))
}

pub(super) fn evaluate<T: FloatExt>(
  a: &Array2<T>,
  b: &Array2<T>,
  x0: &Array2<T>,
  alpha: T,
  v: &Array2<T>,
  t: T,
) -> T {
  let d = a.nrows();
  let (m, q) = transform_maps(a, b, t);
  let Some((l, triangular)) = covariance_factor(&q) else {
    return T::nan();
  };
  let v = v.mapv(|x| x.to_f64().unwrap_or(f64::NAN));
  let vl = v.dot(&l);
  // Prop. 4, eq. (9) requires every direction of I − 2 Lᵀ v L to be positive.
  let domain = Array2::<f64>::eye(d) - l.t().dot(&vl) * 2.0;
  if !domain.iter().all(|x| x.is_finite()) {
    return T::nan();
  }
  let Ok((chol, inverse)) = stochastic_rs_distributions::linalg::spd_factors(domain.view()) else {
    return T::infinity();
  };
  let initial = m
    .dot(x0)
    .dot(&m.t())
    .mapv(|x| x.to_f64().unwrap_or(f64::NAN));
  let trace = if triangular {
    // Solve through L for a full-rank covariance. Woodbury alone would subtract
    // two large, almost equal terms for large negative v.
    let rhs = initial.dot(&vl);
    let mut sum = 0.0;
    let mut y = Vec::<f64>::with_capacity(d);
    for (j, column) in rhs.columns().into_iter().enumerate() {
      y.clear();
      y.extend(column.iter().copied());
      solve_lower(l.view(), &mut y);
      sum += inverse
        .row(j)
        .iter()
        .zip(&y)
        .map(|(x, y)| x * y)
        .sum::<f64>();
    }
    sum
  } else {
    // Woodbury retains the contribution from the deterministic directions of q.
    (&v * &initial).sum() + 2.0 * (inverse * vl.t().dot(&initial).dot(&vl)).sum()
  };
  let half_log_det = chol.diag().iter().map(|x| x.ln()).sum::<f64>();
  T::from_f64_fast((trace - alpha.to_f64().unwrap_or(f64::NAN) * half_log_det).exp())
}
