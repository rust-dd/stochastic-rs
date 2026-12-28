//! Accelerate fallback for square factors that do not fill a native tile.

use ndarray::Array2;

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

pub(super) trait Blas: Sized {
  fn gram(l: &Array2<Self>, a: &Array2<Self>) -> Array2<Self>;
}

macro_rules! kernels {
  ($t:ty, $gemm:ident) => {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
      fn $gemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: $t,
        a: *const $t,
        lda: i32,
        b: *const $t,
        ldb: i32,
        beta: $t,
        c: *mut $t,
        ldc: i32,
      );
    }

    impl Blas for $t {
      fn gram(l: &Array2<Self>, a: &Array2<Self>) -> Array2<Self> {
        let p = l.nrows();
        assert!(p > 0 && l.ncols() == p && a.dim() == (p, p));
        assert!(l.t().is_standard_layout() && a.is_standard_layout());
        let n = i32::try_from(p).expect("BLAS dimension fits C int");
        let mut m = Array2::zeros((p, p));
        let mut x = Array2::zeros((p, p));
        // SAFETY: Lᵀ, A, M and X are row-major p × p matrices with disjoint outputs.
        unsafe {
          $gemm(
            ROW_MAJOR,
            TRANS,
            NO_TRANS,
            n,
            n,
            n,
            1.0,
            l.as_ptr(),
            n,
            a.as_ptr(),
            n,
            0.0,
            m.as_mut_ptr(),
            n,
          );
          $gemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            n,
            n,
            n,
            1.0,
            m.as_ptr(),
            n,
            m.as_ptr(),
            n,
            0.0,
            x.as_mut_ptr(),
            n,
          );
        }
        x
      }
    }
  };
}

kernels!(f32, cblas_sgemm);
kernels!(f64, cblas_dgemm);
