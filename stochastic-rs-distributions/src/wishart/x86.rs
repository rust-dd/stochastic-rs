//! Full-precision outer products for the triangular factors in a Wishart draw.

use std::arch::x86_64::*;

use ndarray::Array2;

use super::BartlettProduct;
use super::product;

macro_rules! tile {
  ($name:ident, $feature:literal, $t:ty, $rows:literal, $lanes:literal,
   $zero:ident, $load:ident, $splat:ident, $fma:ident, $store:ident) => {
    #[target_feature(enable = $feature)]
    unsafe fn $name(a: *const $t, b: *const $t, c: *mut $t, n: usize, k: usize) {
      let mut lo = [$zero(); $rows];
      let mut hi = [$zero(); $rows];
      // SAFETY: product supplies k rows of both inputs and a full output tile, all at stride n.
      unsafe {
        for h in 0..k {
          let left = $load(b.add(h * n));
          let right = $load(b.add(h * n + $lanes));
          for r in 0..$rows {
            let v = $splat(*a.add(h * n + r));
            lo[r] = $fma(v, left, lo[r]);
            hi[r] = $fma(v, right, hi[r]);
          }
        }
        for r in 0..$rows {
          $store(c.add(r * n), lo[r]);
          $store(c.add(r * n + $lanes), hi[r]);
        }
      }
    }
  };
}

tile!(
  wide_ps,
  "avx512f",
  f32,
  8,
  16,
  _mm512_setzero_ps,
  _mm512_loadu_ps,
  _mm512_set1_ps,
  _mm512_fmadd_ps,
  _mm512_storeu_ps
);
tile!(
  wide_pd,
  "avx512f",
  f64,
  8,
  8,
  _mm512_setzero_pd,
  _mm512_loadu_pd,
  _mm512_set1_pd,
  _mm512_fmadd_pd,
  _mm512_storeu_pd
);
tile!(
  narrow_ps,
  "avx2,fma",
  f32,
  4,
  8,
  _mm256_setzero_ps,
  _mm256_loadu_ps,
  _mm256_set1_ps,
  _mm256_fmadd_ps,
  _mm256_storeu_ps
);
tile!(
  narrow_pd,
  "avx2,fma",
  f64,
  4,
  4,
  _mm256_setzero_pd,
  _mm256_loadu_pd,
  _mm256_set1_pd,
  _mm256_fmadd_pd,
  _mm256_storeu_pd
);

macro_rules! dispatch {
  ($t:ty, $wide:ident, $narrow:ident, $cols:literal) => {
    impl BartlettProduct for $t {
      fn tiled_product(l: &Array2<Self>, a: &Array2<Self>) -> Option<Array2<Self>> {
        let n = l.nrows();
        if n.is_multiple_of($cols) && is_x86_feature_detected!("avx512f") {
          // SAFETY: AVX-512F is available and the tile covers eight rows and two vectors.
          return Some(unsafe { product::<_, 8, $cols>(l, a, $wide) });
        }
        if n.is_multiple_of($cols / 2)
          && is_x86_feature_detected!("avx2")
          && is_x86_feature_detected!("fma")
        {
          // SAFETY: AVX2 and FMA are available and the tile covers four rows and two vectors.
          return Some(unsafe { product::<_, 4, { $cols / 2 }>(l, a, $narrow) });
        }
        None
      }
    }
  };
}

dispatch!(f32, wide_ps, narrow_ps, 32);
dispatch!(f64, wide_pd, narrow_pd, 16);
