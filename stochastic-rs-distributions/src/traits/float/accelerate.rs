//! Apple vForce transforms and BLAS products for bulk samplers.

use std::mem::MaybeUninit;

use ndarray::Array2;

use super::SimdFloatExt;
use super::sealed::Sealed;

// A multiple of the normal and exponential batch sizes keeps their scalar tails unchanged.
const BLOCK: usize = 256;

#[inline]
pub(crate) fn fill_blocks<T: SimdFloatExt>(
  out: &mut [MaybeUninit<T>],
  mut fill: impl FnMut(&mut [T; BLOCK]),
) -> &mut [MaybeUninit<T>] {
  let (blocks, tail) = out.as_chunks_mut::<BLOCK>();
  if !blocks.is_empty() {
    let mut tmp = [T::zero(); BLOCK];
    for block in blocks {
      fill(&mut tmp);
      *block = tmp.map(MaybeUninit::new);
    }
  }
  tail
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

macro_rules! kernels {
  ($t:ty, $exp:ident, $pow:ident, $gemm:ident) => {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
      fn $exp(out: *mut $t, x: *const $t, n: *const i32);

      fn $pow(out: *mut $t, exponent: *const $t, x: *const $t, n: *const i32);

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

    impl Sealed for $t {
      fn exp_in_place(values: &mut [Self]) {
        let n = i32::try_from(values.len()).expect("vForce block fits C int");
        let ptr = values.as_mut_ptr();
        // SAFETY: vForce supports identical input and output buffers of n elements.
        unsafe { $exp(ptr, ptr, &n) };
      }

      fn pow_in_place(values: &mut [Self], exponent: Self) {
        let n = i32::try_from(values.len()).expect("vForce block fits C int");
        let ptr = values.as_mut_ptr();
        // SAFETY: vvpows reads one scalar exponent and overwrites the n bases in place.
        unsafe { $pow(ptr, &exponent, ptr, &n) };
      }

      fn bartlett_product(l: &Array2<Self>, a: &Array2<Self>) -> Array2<Self> {
        let p = l.nrows();
        assert!(p > 0 && l.ncols() == p && a.dim() == (p, p));
        assert!(l.is_standard_layout() && a.is_standard_layout());
        let n = i32::try_from(p).expect("BLAS dimension fits C int");
        let mut m = Array2::zeros((p, p));
        let mut x = Array2::zeros((p, p));
        // SAFETY: all four matrices are contiguous row-major p × p, with disjoint outputs.
        unsafe {
          $gemm(
            ROW_MAJOR,
            NO_TRANS,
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

kernels!(f32, vvexpf, vvpowsf, cblas_sgemm);
kernels!(f64, vvexp, vvpows, cblas_dgemm);
