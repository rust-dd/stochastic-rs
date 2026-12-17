//! Gram matrix of the product of two lower-triangular factors.
//! Keep architecture selection here so the scalar traits need no matrix or distribution bounds.

use std::any::Any;

use ndarray::Array2;

use crate::traits::SimdFloatExt;

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod accelerate;

#[cfg(any(
  target_arch = "x86_64",
  all(feature = "accelerate", target_os = "macos", target_arch = "aarch64")
))]
mod product;

pub(crate) const TILED_MIN_DIM: usize = 64;

/// Keep Lᵀ contiguous for the outer products without caching a second copy of L.
pub(crate) fn prepare<T: SimdFloatExt>(l: Array2<T>) -> Array2<T> {
  #[cfg(any(
    target_arch = "x86_64",
    all(feature = "accelerate", target_os = "macos")
  ))]
  if l.nrows() >= TILED_MIN_DIM {
    return l.t().as_standard_layout().into_owned().reversed_axes();
  }
  l
}

trait Tiled: Sized {
  fn tiled_product(l: &Array2<Self>, a: &Array2<Self>) -> Option<Array2<Self>>;
}

#[cfg(not(any(
  target_arch = "x86_64",
  all(feature = "accelerate", target_os = "macos", target_arch = "aarch64")
)))]
impl<T> Tiled for T {
  fn tiled_product(_: &Array2<T>, _: &Array2<T>) -> Option<Array2<T>> {
    None
  }
}

// Select the typed functions once per matrix. Only the function table is downcast,
// so the factors and the output never need a cast or a second allocation.
struct Kernels<T> {
  tiled: fn(&Array2<T>, &Array2<T>) -> Option<Array2<T>>,
  #[cfg(all(feature = "accelerate", target_os = "macos"))]
  blas: fn(&Array2<T>, &Array2<T>) -> Array2<T>,
}

impl<T: SimdFloatExt> Kernels<T> {
  fn get() -> &'static Self {
    static SINGLE: Kernels<f32> = Kernels {
      tiled: f32::tiled_product,
      #[cfg(all(feature = "accelerate", target_os = "macos"))]
      blas: <f32 as accelerate::Blas>::gram,
    };
    static DOUBLE: Kernels<f64> = Kernels {
      tiled: f64::tiled_product,
      #[cfg(all(feature = "accelerate", target_os = "macos"))]
      blas: <f64 as accelerate::Blas>::gram,
    };
    (&SINGLE as &dyn Any)
      .downcast_ref()
      .or_else(|| (&DOUBLE as &dyn Any).downcast_ref())
      .expect("simulation scalar is f32 or f64")
  }
}

/// Return (L A)(L A)ᵀ. The left input comes from `prepare`, the right one is row-major.
pub(crate) fn gram<T: SimdFloatExt>(l: &Array2<T>, a: &Array2<T>) -> Array2<T> {
  if l.nrows() >= TILED_MIN_DIM {
    let kernels = Kernels::<T>::get();
    if let Some(x) = (kernels.tiled)(l, a) {
      return x;
    }
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    return (kernels.blas)(l, a);
  }
  let m = l.dot(a);
  m.dot(&m.t())
}

#[cfg(test)]
pub(crate) fn tiled_product<T: SimdFloatExt>(l: &Array2<T>, a: &Array2<T>) -> Option<Array2<T>> {
  (Kernels::<T>::get().tiled)(l, a)
}
