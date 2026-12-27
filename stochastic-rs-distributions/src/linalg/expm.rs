//! Scaling and squaring for small dense matrices with a degree-13 Padé approximant.
//! Reference: Higham (2005), SIAM J. Matrix Anal. Appl. 26(4), Alg. 2.3, DOI 10.1137/04061101X

use ndarray::Array2;

use crate::traits::RealExt;

/// Matrix exponential. Panics on non-square input. A non-finite one-norm or a singular
/// Padé denominator gives `None` so each caller can choose its error channel.
pub fn try_expm<T: RealExt>(a: &Array2<T>) -> Option<Array2<T>> {
  let n = a.nrows();
  assert_eq!(a.ncols(), n, "expm needs a square matrix");
  if n == 0 {
    return Some(a.clone());
  }
  let (s, scale) = scaling(one_norm(a))?;
  if s == 0 {
    return pade13(a);
  }
  let a_scaled = a / scale;
  let mut result = pade13(&a_scaled)?;
  for _ in 0..s {
    result = result.dot(&result);
  }
  Some(result)
}

// Higham (2005), Algorithm 2.3, line 15 and Table 2.3.
fn scaling<T: RealExt>(norm: T) -> Option<(i32, T)> {
  let theta13 = T::from_f64_fast(5.371920351148152);
  if !norm.is_finite() {
    return None;
  }
  if norm <= theta13 {
    return Some((0, T::one()));
  }
  let s = (norm / theta13).log2().ceil().to_i32()?;
  let two = T::from_f64_fast(2.0);
  let scale = two.powi(s);
  // A ratio just above a power of two can round down to it under log2.
  if norm / scale > theta13 {
    Some((s + 1, scale * two))
  } else {
    Some((s, scale))
  }
}

fn one_norm<T: RealExt>(a: &Array2<T>) -> T {
  let mut max_col = T::zero();
  for j in 0..a.ncols() {
    let mut s = T::zero();
    for i in 0..a.nrows() {
      s += a[[i, j]].abs();
    }
    max_col = max_col.max_or_nan(s);
  }
  max_col
}

fn pade13<T: RealExt>(a: &Array2<T>) -> Option<Array2<T>> {
  // Higham (2005), Algorithm 2.3, lines 2–5.
  let b: [T; 14] = [
    T::from_f64_fast(64764752532480000.0),
    T::from_f64_fast(32382376266240000.0),
    T::from_f64_fast(7771770303897600.0),
    T::from_f64_fast(1187353796428800.0),
    T::from_f64_fast(129060195264000.0),
    T::from_f64_fast(10559470521600.0),
    T::from_f64_fast(670442572800.0),
    T::from_f64_fast(33522128640.0),
    T::from_f64_fast(1323241920.0),
    T::from_f64_fast(40840800.0),
    T::from_f64_fast(960960.0),
    T::from_f64_fast(16380.0),
    T::from_f64_fast(182.0),
    T::from_f64_fast(1.0),
  ];

  let n = a.nrows();
  let id = Array2::<T>::eye(n);
  let a2 = a.dot(a);
  let a4 = a2.dot(&a2);
  let a6 = a4.dot(&a2);

  let u_outer = &a6 * b[13] + &a4 * b[11] + &a2 * b[9];
  let u_inner = a6.dot(&u_outer);
  let u_low = &a6 * b[7] + &a4 * b[5] + &a2 * b[3] + &id * b[1];
  let u = a.dot(&(&u_inner + &u_low));

  let v_outer = &a6 * b[12] + &a4 * b[10] + &a2 * b[8];
  let v_inner = a6.dot(&v_outer);
  let v_low = &a6 * b[6] + &a4 * b[4] + &a2 * b[2] + &id * b[0];
  let v = &v_inner + &v_low;

  let numer = &v + &u;
  let denom = &v - &u;
  Some(try_invert_matrix(&denom)?.dot(&numer))
}

/// Gauss–Jordan inverse with partial pivoting for small matrices. Panics on non-square
/// input and returns `None` on a non-finite or numerically zero pivot.
pub fn try_invert_matrix<T: RealExt>(a: &Array2<T>) -> Option<Array2<T>> {
  let n = a.nrows();
  assert_eq!(n, a.ncols(), "matrix must be square for inversion");
  let mut aug = Array2::<T>::zeros((n, 2 * n));
  for i in 0..n {
    for j in 0..n {
      aug[[i, j]] = a[[i, j]];
    }
    aug[[i, n + i]] = T::one();
  }
  for col in 0..n {
    let mut pivot_row = col;
    let mut pivot_val = aug[[col, col]].abs();
    for row in (col + 1)..n {
      let v = aug[[row, col]].abs();
      if v > pivot_val {
        pivot_val = v;
        pivot_row = row;
      }
    }
    if !pivot_val.is_finite() || pivot_val <= T::min_positive_val() {
      return None;
    }
    if pivot_row != col {
      for j in 0..(2 * n) {
        aug.swap([col, j], [pivot_row, j]);
      }
    }
    let inv_pivot = T::one() / aug[[col, col]];
    for j in 0..(2 * n) {
      aug[[col, j]] = aug[[col, j]] * inv_pivot;
    }
    for row in 0..n {
      if row == col {
        continue;
      }
      let factor = aug[[row, col]];
      if factor == T::zero() {
        continue;
      }
      for j in 0..(2 * n) {
        let sub = factor * aug[[col, j]];
        aug[[row, j]] -= sub;
      }
    }
  }
  let mut inv = Array2::<T>::zeros((n, n));
  for i in 0..n {
    for j in 0..n {
      inv[[i, j]] = aug[[i, n + j]];
    }
  }
  Some(inv)
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;

  #[test]
  fn scaling_brings_the_one_norm_below_the_pade_threshold() {
    let theta = 5.371920351148152_f64;
    assert_eq!(scaling(0.0), Some((0, 1.0)));
    assert_eq!(scaling(theta), Some((0, 1.0)));
    assert_eq!(scaling(16.0 * theta), Some((4, 16.0)));
    assert_eq!(scaling((16.0 * theta).next_up()), Some((5, 32.0)));
    assert_eq!(scaling(100.0), Some((5, 32.0)));
  }

  #[test]
  fn a_fast_absorbing_chain_retains_its_tiny_survival_probability() {
    let p = try_expm(&array![[-100.0_f64, 100.0], [0.0, 0.0]]).unwrap();
    assert!((p[[0, 0]] / (-100.0_f64).exp() - 1.0).abs() < 1e-12);
    assert!((p[[0, 1]] - 1.0).abs() < 1e-12);
    assert!(p[[1, 0]].abs() < 1e-12);
    assert!((p[[1, 1]] - 1.0).abs() < 1e-12);
  }

  #[test]
  fn nonfinite_norms_and_singular_pivots_report_failure() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      assert!(try_expm(&array![[0.0, x], [0.0, 0.0]]).is_none());
    }
    assert!(try_expm(&array![[f64::MAX, 0.0], [f64::MAX, 0.0]]).is_none());
    assert!(try_invert_matrix(&array![[1.0, 2.0], [2.0, 4.0]]).is_none());
  }

  #[test]
  fn a_nilpotent_matrix_exponentiates_to_its_linear_polynomial() {
    let a = array![[0.0_f32, 2.0], [0.0, 0.0]];
    let error = try_expm(&a).unwrap() - &a - Array2::<f32>::eye(2);
    assert!(error.iter().all(|e| e.abs() <= 2.0 * f32::EPSILON));
  }
}
