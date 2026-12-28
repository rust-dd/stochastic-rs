//! `ndarray`-view linear algebra on faer for the sibling crates; outside the stability promise.
//! SPD and eigenvalue functions read the lower triangle; symmetry and finiteness are the caller's.

mod expm;
#[cfg(all(feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
pub mod sme;
pub(crate) mod triangular;

pub use expm::try_expm;
pub use expm::try_invert_matrix;
use faer::Side;
use faer::linalg::solvers::ColPivQr;
use faer::linalg::solvers::DenseSolveCore;
use faer::linalg::solvers::Llt;
use faer::linalg::solvers::LltError;
use faer::linalg::solvers::PartialPivLu;
use faer::linalg::solvers::SelfAdjointEigen;
use faer::linalg::solvers::Solve;
use faer::linalg::solvers::SolveLstsqCore;
use faer_ext::IntoFaer;
use faer_ext::IntoNdarray;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;

/// Column-pivoted QR with a reusable right-hand side for fits on the same design.
pub struct LeastSquares {
  qr: ColPivQr<f64>,
  rhs: faer::Mat<f64>,
}

impl LeastSquares {
  /// Factor a design for which the observations outnumber or equal the columns.
  pub fn new(a: ArrayView2<f64>) -> Self {
    Self {
      qr: ColPivQr::new(a.into_faer()),
      rhs: faer::Mat::zeros(a.nrows(), 1),
    }
  }

  /// Coefficients until the next solve. Panics if the response length differs from the row count.
  pub fn solve(&mut self, y: ArrayView1<f64>) -> ArrayView1<'_, f64> {
    assert_eq!(y.len(), self.rhs.nrows(), "one response per design row");
    for (i, &v) in y.iter().enumerate() {
      self.rhs[(i, 0)] = v;
    }
    // Multiple right-hand sides can change faer's reduction order.
    self
      .qr
      .solve_lstsq_in_place_with_conj(faer::Conj::No, self.rhs.as_mut());
    self
      .rhs
      .as_ref()
      .into_ndarray()
      .slice_move(ndarray::s![..self.qr.R().ncols(), 0])
  }
}

/// Least-squares solution of `a x = y` through a column-pivoted QR; panics unless
/// `a.nrows() >= a.ncols()` and `y.len() == a.nrows()`.
pub fn lstsq(a: ArrayView2<f64>, y: ArrayView1<f64>) -> Array1<f64> {
  LeastSquares::new(a).solve(y).to_owned()
}

/// LU solve of `a x = b`; `None` for a non-finite solution, a pivoted LU's singularity signal;
/// panics unless `a` is square and `b.len() == a.nrows()`.
pub fn solve(a: ArrayView2<f64>, b: ArrayView1<f64>) -> Option<Array1<f64>> {
  let lu = PartialPivLu::new(a.into_faer());
  let rhs = faer::Mat::from_fn(b.len(), 1, |i, _| b[i]);
  let x = lu.solve(rhs.as_ref());
  let out = Array1::from_iter((0..b.len()).map(|i| x[(i, 0)]));
  out.iter().all(|v| v.is_finite()).then_some(out)
}

/// LU inverse; `None` when it is not finite, a pivoted LU's singularity signal; panics if `a` is
/// not square.
pub fn inverse(a: ArrayView2<f64>) -> Option<Array2<f64>> {
  let lu = PartialPivLu::new(a.into_faer());
  let inv = lu.inverse();
  let out = inv.as_ref().into_ndarray().to_owned();
  out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Lower Cholesky factor, strict upper triangle zeroed; `None` when `a` is not positive definite;
/// panics if `a` is not square.
pub fn spd_cholesky_lower(a: ArrayView2<f64>) -> Option<Array2<f64>> {
  let llt = Llt::new(a.into_faer(), Side::Lower).ok()?;
  // Llt already clears the strict upper triangle before exposing L.
  Some(llt.L().into_ndarray().to_owned())
}

/// Lower Cholesky factor (strict upper triangle zeroed) and inverse from one factorization, or the
/// index of the first non-positive pivot; panics if `a` is not square.
pub fn spd_factors(a: ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), usize> {
  let llt =
    Llt::new(a.into_faer(), Side::Lower).map_err(|LltError::NonPositivePivot { index }| index)?;
  let l = llt.L().into_ndarray().to_owned();
  let inverse = llt.inverse().as_ref().into_ndarray().to_owned();
  Ok((l, inverse))
}

/// Positive-definiteness probe: does the Cholesky factorization succeed?
pub fn is_spd(a: ArrayView2<f64>) -> bool {
  a.nrows() == a.ncols() && Llt::new(a.into_faer(), Side::Lower).is_ok()
}

/// Eigenvalues of a symmetric matrix in nondecreasing order, the lower triangle read; `None` where
/// `a` is not square or the solver does not converge.
pub fn symmetric_eigenvalues(a: ArrayView2<f64>) -> Option<Array1<f64>> {
  if a.nrows() != a.ncols() {
    return None;
  }
  a.into_faer()
    .self_adjoint_eigenvalues(Side::Lower)
    .ok()
    .map(Array1::from)
}

/// Eigenvalues of a symmetric matrix in nondecreasing order and their orthonormal eigenvectors as
/// columns; `None` where the solver does not converge; panics if `a` is not square.
pub fn symmetric_eigen(a: ArrayView2<f64>) -> Option<(Array1<f64>, Array2<f64>)> {
  let evd = SelfAdjointEigen::new(a.into_faer(), Side::Lower).ok()?;
  let s = evd.S();
  let values = Array1::from_iter((0..a.nrows()).map(|i| s[i]));
  let vectors = evd.U().into_ndarray().to_owned();
  Some((values, vectors))
}

#[cfg(test)]
mod tests {
  use ndarray::array;
  use ndarray::s;

  use super::*;

  #[test]
  fn cholesky_uses_only_the_lower_triangle_on_strided_inputs() {
    for n in [1usize, 3, 8, 17, 64, 65] {
      let a = Array2::from_shape_fn((n, n), |(i, j)| match i.cmp(&j) {
        std::cmp::Ordering::Less => f64::NAN,
        std::cmp::Ordering::Equal => 4.0 + i as f64,
        std::cmp::Ordering::Greater => 0.125,
      });
      let mut transposed = Array2::zeros((n, n));
      transposed.view_mut().reversed_axes().assign(&a);
      let mut padded = Array2::from_elem((2 * n, 3 * n), f64::NAN);
      padded.slice_mut(s![..;-2, ..;3]).assign(&a);
      let (expected, inverse) = spd_factors(a.view()).unwrap();
      for input in [a.view(), transposed.t(), padded.slice(s![..;-2, ..;3])] {
        let l = spd_cholesky_lower(input).unwrap();
        let (joint, inv) = spd_factors(input).unwrap();
        assert_eq!(l, expected);
        assert_eq!(joint, expected);
        assert_eq!(inv, inverse);
        for ((i, j), &x) in l.indexed_iter() {
          if i < j {
            assert_eq!(x.to_bits(), 0);
            assert_eq!(joint[[i, j]].to_bits(), 0);
          }
        }
      }
    }
  }

  #[test]
  fn lstsq_recovers_exact_coefficients() {
    let a = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
    let y = array![1.0, 3.0, 5.0, 7.0];
    let beta = lstsq(a.view(), y.view());
    assert!((beta[0] - 1.0).abs() < 1e-12 && (beta[1] - 2.0).abs() < 1e-12);
  }

  #[test]
  fn solve_answers_a_regular_system_and_flags_a_singular_one() {
    let a = array![[2.0, 1.0], [1.0, 3.0]];
    let b = array![5.0, 10.0];
    let x = solve(a.view(), b.view()).expect("nonsingular");
    assert_eq!(x.len(), 2);
    for (got, want) in a.dot(&x).iter().zip(b.iter()) {
      assert!((got - want).abs() < 1e-12);
    }
    let sing = array![[1.0, 2.0], [2.0, 4.0]];
    assert!(solve(sing.view(), b.view()).is_none());
  }

  #[test]
  fn inverse_inverts_a_regular_matrix_and_flags_a_singular_one() {
    let a = array![[4.0, 7.0], [2.0, 6.0]];
    let id = a.dot(&inverse(a.view()).expect("nonsingular"));
    for i in 0..2 {
      for j in 0..2 {
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((id[[i, j]] - want).abs() < 1e-12, "A A^-1 != I");
      }
    }
    assert!(inverse(array![[1.0, 2.0], [2.0, 4.0]].view()).is_none());
  }

  #[test]
  fn the_factors_reconstruct_and_invert_the_matrix() {
    let a = array![[4.0, 2.0], [2.0, 3.0]];
    let (l, inv) = spd_factors(a.view()).expect("SPD");
    let back = l.dot(&l.t());
    let id = a.dot(&inv);
    for i in 0..2 {
      for j in 0..2 {
        assert!((back[[i, j]] - a[[i, j]]).abs() < 1e-12, "L L^T mismatch");
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((id[[i, j]] - want).abs() < 1e-12, "A A^-1 != I");
      }
    }
    assert_eq!(l[[0, 1]], 0.0, "strict upper triangle must be zeroed");
    assert_eq!(spd_cholesky_lower(a.view()).expect("SPD"), l);
  }

  #[test]
  fn an_indefinite_matrix_is_rejected_at_its_first_non_positive_pivot() {
    let a = array![[1.0, 2.0], [2.0, 1.0]];
    assert_eq!(spd_factors(a.view()).unwrap_err(), 1);
    assert_eq!(
      spd_factors(array![[-1.0, 0.0], [0.0, 1.0]].view()).unwrap_err(),
      0
    );
    assert!(!is_spd(a.view()));
    assert!(spd_cholesky_lower(a.view()).is_none());
  }

  #[test]
  fn equicorrelation_eigenvalues_match_the_closed_form() {
    let equi = |rho: f64| Array2::from_shape_fn((3, 3), |(i, j)| if i == j { 1.0 } else { rho });
    for (rho, want) in [(0.5, [0.5, 0.5, 2.0]), (-0.25, [0.5, 1.25, 1.25])] {
      let got = symmetric_eigenvalues(equi(rho).view()).expect("symmetric");
      assert_eq!(got.len(), 3);
      for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "rho = {rho}: {g} vs {w}");
      }
    }
    assert!(symmetric_eigenvalues(array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].view()).is_none());
  }

  #[test]
  fn symmetric_eigen_reconstructs_the_matrix() {
    let a = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 1.0]];
    let (values, vectors) = symmetric_eigen(a.view()).expect("evd");
    assert!(values[0] <= values[1] && values[1] <= values[2], "{values}");
    let mut recon = Array2::<f64>::zeros((3, 3));
    for k in 0..3 {
      for i in 0..3 {
        for j in 0..3 {
          recon[[i, j]] += values[k] * vectors[[i, k]] * vectors[[j, k]];
        }
      }
    }
    for i in 0..3 {
      for j in 0..3 {
        assert!((recon[[i, j]] - a[[i, j]]).abs() < 1e-12);
      }
    }
    let gram = vectors.t().dot(&vectors);
    for i in 0..3 {
      for j in 0..3 {
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((gram[[i, j]] - want).abs() < 1e-12);
      }
    }
  }

  #[test]
  fn repeated_qr_solves_match_single_responses_on_strided_inputs() {
    let a = Array2::from_shape_fn((6, 73), |(j, i)| ((i * i + i * j + j) as f64).cos());
    let ys = Array2::from_shape_fn((73, 7), |(i, j)| ((i + j * j) as f64).sin());
    let mut qr = LeastSquares::new(a.t());
    for y in ys.columns() {
      let single = ColPivQr::new(a.t().into_faer());
      let mut rhs = faer::Mat::from_fn(y.len(), 1, |i, _| y[i]);
      single.solve_lstsq_in_place_with_conj(faer::Conj::No, rhs.as_mut());
      for (j, &v) in qr.solve(y).iter().enumerate() {
        assert_eq!(v.to_bits(), rhs[(j, 0)].to_bits());
      }
    }
  }
}
