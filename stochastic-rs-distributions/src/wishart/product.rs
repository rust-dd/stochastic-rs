//! Block products for Bartlett's decomposition, with the Cholesky factor stored by column.
//! Reference: Bartlett (1933), Proc. R. Soc. Edinb. 53, 260–283, DOI 10.1017/S0370164600015637.

use ndarray::Array2;

use super::backend::BartlettProduct;
use crate::traits::SimdFloatExt;

#[cfg(all(feature = "accelerate", target_os = "macos", target_arch = "aarch64"))]
#[path = "sme.rs"]
mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod arch;

// Each kernel writes one full R × C tile of Aᵀ B, with a common leading dimension.
type Tile<T> = unsafe fn(*const T, *const T, *mut T, usize, usize);

/// The kernel must match R and C and be available on this CPU and thread.
unsafe fn product<T: SimdFloatExt, const R: usize, const C: usize>(
  l: &Array2<T>,
  a: &Array2<T>,
  tile: Tile<T>,
) -> Array2<T> {
  let n = l.nrows();
  assert!(n > 0 && n.is_multiple_of(R) && n.is_multiple_of(C));
  assert!(l.ncols() == n && a.dim() == (n, n));
  assert!(l.t().is_standard_layout() && a.is_standard_layout());
  let mut mt = Array2::<T>::zeros((n, n));
  let mut x = Array2::<T>::zeros((n, n));

  // Mᵀ = Aᵀ Lᵀ. The two triangular factors overlap only on i..j+C.
  for j in (0..n).step_by(C) {
    for i in (0..j + C).step_by(R) {
      // SAFETY: i and j start full tiles. Both inputs have j+C-i rows available from row i.
      unsafe {
        tile(
          a.as_ptr().add(i * n + i),
          l.as_ptr().add(i * n + j),
          mt.as_mut_ptr().add(i * n + j),
          n,
          j + C - i,
        );
      }
    }
  }

  // X = M Mᵀ. Both inputs are the same upper-triangular buffer, already in kernel order.
  for j in (0..n).step_by(C) {
    for i in (0..n).step_by(R) {
      // SAFETY: the two panels span at most n rows, and x is a separate full-tile output.
      unsafe {
        tile(
          mt.as_ptr().add(i),
          mt.as_ptr().add(j),
          x.as_mut_ptr().add(i * n + j),
          n,
          (i + R).min(j + C),
        );
      }
    }
  }
  x
}
