//! Bartlett's two square products use the same streaming tiles as rectangular correlations.

use ndarray::Array2;

use super::BartlettProduct;
use super::product;
use crate::linalg::sme;
use crate::traits::SimdFloatExt;

unsafe fn square<T: SimdFloatExt>(a: *const T, b: *const T, c: *mut T, n: usize, k: usize) {
  // SAFETY: product supplies three full tiles with the same leading dimension.
  unsafe { sme::tile(a, b, c, [n; 3], k) }
}

macro_rules! bartlett {
  ($t:ty) => {
    impl BartlettProduct for $t {
      fn tiled_product(l: &Array2<Self>, a: &Array2<Self>) -> Option<Array2<Self>> {
        const BLOCK: usize = sme::block::<$t>();
        if !l.nrows().is_multiple_of(BLOCK) || !sme::available::<$t>() {
          return None;
        }
        // SAFETY: the CPU supports this FMOPA precision and each row spans two streaming vectors.
        Some(unsafe { product::<_, BLOCK, BLOCK>(l, a, square) })
      }
    }
  };
}

bartlett!(f32);
bartlett!(f64);
