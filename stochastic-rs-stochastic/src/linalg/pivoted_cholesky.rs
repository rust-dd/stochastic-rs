//! Extended Cholesky of a positive semidefinite matrix by symmetric pivoting; `r` is its rank.
//!
//! `P q Pᵀ = c cᵀ`, `c = [[c_r, 0], [k_r, 0]]`, `c_r` an invertible lower-triangular `r × r` block.
//!
//! Reference: Golub & Van Loan, "Matrix Computations", Algorithm 4.2.4
//! Reference: Ahdida & Alfonsi (2013), Lemma 23, DOI 10.1214/12-AAP863

use ndarray::Array2;
use ndarray::ArrayView2;

use crate::traits::RealExt;

/// Diagonal entries at or below this fraction of the largest initial
/// diagonal count as zero, which fixes the numerical rank.
const RELATIVE_TOLERANCE: f64 = 1e-10;

/// Result of [`extended_cholesky`].
#[derive(Clone, Debug)]
pub(crate) struct ExtendedCholesky<T> {
  /// `perm[i]` is the original index that pivoted row/column `i` came from,
  /// so `(P q Pᵀ)[i, j] = q[perm[i], perm[j]]`.
  pub perm: Vec<usize>,
  /// The first `r` rows of the `d × r` factor form the invertible triangular block `c_r`.
  pub factor: Array2<T>,
  /// Numerical rank `r`.
  pub rank: usize,
}

/// Extended Cholesky of a symmetric matrix; panics unless `q` is square and positive semidefinite:
/// once the pivots fall to the tolerance, no remaining diagonal is under its negative.
pub(crate) fn extended_cholesky<T: RealExt>(q: &Array2<T>) -> ExtendedCholesky<T> {
  let d = q.nrows();
  assert_eq!(q.ncols(), d, "matrix must be square");
  let mut a = q.clone();
  let mut perm = vec![0; d];
  let rank = factor_in_place(&mut a, &mut perm);
  a.slice_axis_inplace(ndarray::Axis(1), ndarray::Slice::from(..rank));
  ExtendedCholesky {
    perm,
    factor: a,
    rank,
  }
}

/// Overwrites the lower triangle with the factor. Only the first `rank` columns are valid.
pub(crate) fn factor_in_place<T: RealExt>(a: &mut Array2<T>, perm: &mut [usize]) -> usize {
  let d = a.nrows();
  assert_eq!(a.dim(), (perm.len(), perm.len()));
  for (i, p) in perm.iter_mut().enumerate() {
    *p = i;
  }
  let mut max_diag = T::zero();
  for i in 0..d {
    if a[[i, i]] > max_diag {
      max_diag = a[[i, i]];
    }
  }
  let tol = T::from_f64_fast(RELATIVE_TOLERANCE) * max_diag.max(T::min_positive_val());
  let mut rank = 0;
  for k in 0..d {
    let mut pivot = k;
    let mut pivot_val = a[[k, k]];
    for i in (k + 1)..d {
      if a[[i, i]] > pivot_val {
        pivot_val = a[[i, i]];
        pivot = i;
      }
    }
    if pivot_val <= tol {
      for i in k..d {
        assert!(
          a[[i, i]] >= -tol,
          "matrix is not positive semidefinite (diagonal {i})"
        );
      }
      break;
    }
    if pivot != k {
      swap_symmetric(a, k, pivot);
      perm.swap(k, pivot);
    }
    let s = a[[k, k]].sqrt();
    a[[k, k]] = s;
    for i in (k + 1)..d {
      a[[i, k]] = a[[i, k]] / s;
    }
    for j in (k + 1)..d {
      for i in (k + 1)..d {
        let update = a[[i, k]] * a[[j, k]];
        a[[i, j]] -= update;
      }
    }
    rank += 1;
  }
  for j in 0..rank {
    for i in 0..j {
      a[[i, j]] = T::zero();
    }
  }
  rank
}

/// Swaps rows `i ↔ j` and columns `i ↔ j` of a square matrix.
pub(crate) fn swap_symmetric<T: RealExt>(a: &mut Array2<T>, i: usize, j: usize) {
  let d = a.nrows();
  for c in 0..d {
    let tmp = a[[i, c]];
    a[[i, c]] = a[[j, c]];
    a[[j, c]] = tmp;
  }
  for r in 0..d {
    let tmp = a[[r, i]];
    a[[r, i]] = a[[r, j]];
    a[[r, j]] = tmp;
  }
}

/// Solves `L y = rhs` for a lower-triangular `L` by forward substitution.
pub(crate) fn solve_lower<T: RealExt>(l: ArrayView2<'_, T>, y: &mut [T]) {
  let n = y.len();
  assert_eq!(
    l.dim(),
    (n, n),
    "triangular system must be square and match the right-hand side"
  );
  for i in 0..n {
    let mut acc = y[i];
    for j in 0..i {
      acc -= l[[i, j]] * y[j];
    }
    y[i] = acc / l[[i, i]];
  }
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;

  fn reconstruction_error(q: &Array2<f64>, ec: &ExtendedCholesky<f64>) -> f64 {
    let d = q.nrows();
    let recon = ec.factor.dot(&ec.factor.t());
    let mut err = 0.0_f64;
    for i in 0..d {
      for j in 0..d {
        err = err.max((recon[[i, j]] - q[[ec.perm[i], ec.perm[j]]]).abs());
      }
    }
    err
  }

  #[test]
  fn rank_deficient_matrix_is_reconstructed_up_to_the_permutation() {
    // Rank-2 PSD matrix in four dimensions: v vᵀ + w wᵀ.
    let v = array![1.0_f64, 2.0, 0.0, -1.0];
    let w = array![0.5_f64, 0.0, 3.0, 1.0];
    let q = &v
      .clone()
      .insert_axis(ndarray::Axis(1))
      .dot(&v.clone().insert_axis(ndarray::Axis(0)))
      + &w
        .clone()
        .insert_axis(ndarray::Axis(1))
        .dot(&w.clone().insert_axis(ndarray::Axis(0)));
    let ec = extended_cholesky(&q);
    assert_eq!(ec.rank, 2);
    assert_eq!(ec.factor.dim(), (4, 2));
    assert!(reconstruction_error(&q, &ec) < 1e-12);
    assert!(ec.factor[[0, 0]] > 0.0 && ec.factor[[1, 1]] > 0.0 && ec.factor[[0, 1]] == 0.0);
    // Rows `rank..d` of the factor are `k_r`.
    assert_eq!(ec.factor.slice(ndarray::s![ec.rank.., ..]).dim(), (2, 2));
    // The first pivot is the largest diagonal entry (index 2, value 9).
    assert_eq!(ec.perm[0], 2);
  }

  #[test]
  fn full_rank_matrix_has_full_rank_and_reconstructs() {
    let q = array![[4.0_f64, 2.0, 0.6], [2.0, 5.0, 1.5], [0.6, 1.5, 3.0]];
    let ec = extended_cholesky(&q);
    assert_eq!(ec.rank, 3);
    assert!(reconstruction_error(&q, &ec) < 1e-12);
  }

  #[test]
  fn a_reused_factor_resets_the_permutation_and_rank() {
    let mut perm = [0; 3];
    let mut a = array![[0.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]];
    assert_eq!(factor_in_place(&mut a, &mut perm), 2);
    assert_eq!(perm, [2, 1, 0]);
    a.fill(0.0);
    assert_eq!(factor_in_place(&mut a, &mut perm), 0);
    assert_eq!(perm, [0, 1, 2]);
    a.assign(&Array2::eye(3));
    assert_eq!(factor_in_place(&mut a, &mut perm), 3);
    assert_eq!(a, Array2::<f64>::eye(3));
  }

  #[test]
  fn zero_matrix_has_rank_zero() {
    let ec = extended_cholesky(&Array2::<f64>::zeros((3, 3)));
    assert_eq!(ec.rank, 0);
    assert_eq!(ec.factor.dim(), (3, 0));
    assert_eq!(ec.perm, vec![0, 1, 2]);
  }

  #[test]
  #[should_panic(expected = "not positive semidefinite")]
  fn indefinite_matrix_is_rejected() {
    let _ = extended_cholesky(&array![[1.0_f64, 2.0], [2.0, 1.0]]);
  }

  #[test]
  fn forward_substitution_solves_the_lower_system() {
    let l = array![[2.0_f64, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, -1.0, 4.0]];
    let mut y = [4.0, 11.0, 6.0];
    solve_lower(l.view(), &mut y);
    let back = l.dot(&ndarray::ArrayView1::from(&y));
    assert!(
      (back[0] - 4.0).abs() < 1e-14
        && (back[1] - 11.0).abs() < 1e-14
        && (back[2] - 6.0).abs() < 1e-14
    );
    assert!((y[0] - 2.0).abs() < 1e-14 && (y[1] - 3.0).abs() < 1e-14);
  }
}
