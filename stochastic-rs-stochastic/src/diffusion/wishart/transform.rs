//! Real Laplace transform of the Wishart process, including singular covariances.
//! Reference: Ahdida & Alfonsi (2013), Proposition 4, DOI 10.1214/12-AAP863

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_distributions::special::two_prod;
use stochastic_rs_distributions::special::two_sum;

use super::drift_maps;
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

type Parts = (f64, f64);

// Keep the low part of a·b + c through subsequent updates. A large negative
// loading can cancel the leading part of an entry without cancelling the moment.
fn add_product((a, da): Parts, (b, db): Parts, (c, dc): Parts) -> Parts {
  let (product, dp) = two_prod(a, b);
  let (sum, ds) = two_sum(product, c);
  two_sum(sum, (dp + ds) + (a * db + da * b + dc))
}

fn quotient(numerator: Parts, denominator: Parts) -> Parts {
  let ratio = numerator.0 / denominator.0;
  let remainder = add_product((-ratio, 0.0), denominator, numerator);
  two_sum(ratio, remainder.0 / denominator.0)
}

fn dot(x: ArrayView1<'_, Parts>, y: ArrayView1<'_, Parts>) -> Parts {
  x.iter()
    .zip(y)
    .fold((0.0, 0.0), |sum, (&a, &b)| add_product(a, b, sum))
}

// Take one column c of the remaining covariance. With s = c[k] and u = c/s,
// subtracting s uuᵀ is a pivoted LDLᵀ step. Keep the original entries instead
// of rounding a square root and moving an exact pole.
fn direction(q: &mut Array2<Parts>, k: usize) -> Array1<Parts> {
  let s = q[(k, k)];
  let u = q.column(k).mapv(|x| quotient(x, s));
  for i in 0..q.nrows() {
    let (a, da) = q[(i, k)];
    for j in 0..=i {
      if i != k && j != k {
        let entry = add_product((-a, -da), u[j], q[(i, j)]);
        q[(i, j)] = entry;
        q[(j, i)] = entry;
      }
    }
  }
  q.row_mut(k).fill((0.0, 0.0));
  q.column_mut(k).fill((0.0, 0.0));
  u
}

fn log_ratio((pivot, tail): Parts) -> f64 {
  let log = if pivot > 1.0 {
    pivot.ln() + std::f64::consts::LN_2
  } else {
    (2.0 * pivot).ln()
  };
  log + (tail / pivot).ln_1p()
}

// A rounded division can leave a zero Schur pivot slightly positive. Recheck
// the original ½I − qv by Bareiss elimination, which divides by the previous
// minor only after forming the next one. A small nonzero determinant is valid.
fn at_pole<T: FloatExt>(q: &Array2<T>, v: &Array2<T>) -> bool {
  let d = q.nrows();
  let mut a = Array2::from_shape_fn((d, d), |(i, j)| {
    let diagonal = if i == j { 0.5 } else { 0.0 };
    q.row(i)
      .iter()
      .zip(v.column(j))
      .fold((diagonal, 0.0), |sum, (&x, &y)| {
        add_product(
          (-x.to_f64().unwrap_or(f64::NAN), 0.0),
          (y.to_f64().unwrap_or(f64::NAN), 0.0),
          sum,
        )
      })
  });
  let mut previous = (1.0, 0.0);
  for k in 0..d {
    let Some(row) = (k..d).find(|&i| a[(i, k)].0 != 0.0) else {
      return true;
    };
    if row != k {
      for j in k..d {
        a.swap((k, j), (row, j));
      }
    }
    let pivot = a[(k, k)];
    for i in k + 1..d {
      let (x, dx) = a[(i, k)];
      for j in k + 1..d {
        let product = add_product(pivot, a[(i, j)], (0.0, 0.0));
        let minor = add_product((-x, -dx), a[(k, j)], product);
        a[(i, j)] = quotient(minor, previous);
      }
    }
    previous = pivot;
  }
  false
}

pub(super) fn evaluate<T: FloatExt>(
  a: &Array2<T>,
  b: &Array2<T>,
  x0: &Array2<T>,
  alpha: T,
  v: &Array2<T>,
  t: T,
) -> T {
  let (m, covariance) = transform_maps(a, b, t);
  let parts = |x: T| (x.to_f64().unwrap_or(f64::NAN), 0.0);
  let mut q = covariance.mapv(parts);
  if !q.iter().all(|x| x.0.is_finite()) {
    return T::nan();
  }
  let d = q.nrows();
  let scale = q.diag().iter().map(|x| x.0.abs()).fold(0.0, f64::max);
  let tolerance = T::machine_epsilon().to_f64().unwrap_or(f64::NAN) * d as f64 * scale;
  let mut f = v.mapv(parts);
  let mut log_det = 0.0;
  let mut w = Array1::from_elem(d, (0.0, 0.0));
  for _ in 0..d {
    let k = (0..d)
      .max_by(|&i, &j| q[(i, i)].0.total_cmp(&q[(j, j)].0))
      .unwrap();
    let s = q[(k, k)];
    if s.0 <= 0.0 {
      if q.diag().iter().any(|x| x.0 < -tolerance) {
        return T::nan();
      }
      break;
    }
    let u = direction(&mut q, k);
    for (i, row) in f.rows().into_iter().enumerate() {
      w[i] = dot(row, u.view());
    }
    // Adding s uuᵀ to the accumulated covariance updates F = v(I − 2qv)⁻¹
    // by s(Fu)(Fu)ᵀ / (½ − s uᵀFu). Twice the denominator is the next
    // Schur pivot in Prop. 4, eq. (9). All pivots must be positive.
    let pivot = add_product((-s.0, -s.1), dot(w.view(), u.view()), (0.5, 0.0));
    if !pivot.0.is_finite() {
      return T::nan();
    }
    if pivot.0 <= 0.0 || (pivot.0 < f64::EPSILON && at_pole(&covariance, v)) {
      return T::infinity();
    }
    log_det += log_ratio(pivot);
    for i in 0..d {
      let factor = quotient(add_product(s, w[i], (0.0, 0.0)), pivot);
      for j in 0..=i {
        let entry = add_product(factor, w[j], f[(i, j)]);
        f[(i, j)] = entry;
        f[(j, i)] = entry;
      }
    }
  }
  let initial = m.dot(x0).dot(&m.t());
  let trace = f.indexed_iter().fold((0.0, 0.0), |sum, (ij, &x)| {
    add_product(x, parts(initial[ij]), sum)
  });
  T::from_f64_fast((trace.0 - 0.5 * alpha.to_f64().unwrap_or(f64::NAN) * log_det).exp())
}
