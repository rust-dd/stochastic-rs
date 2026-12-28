//! Four ZA tiles accumulate the outer products at a 512-bit streaming vector length.

use std::arch::asm;
use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_void;
use std::sync::OnceLock;

use ndarray::Array2;
use ndarray::ArrayViewMut2;

use crate::traits::SimdFloatExt;

fn feature(name: &CStr) -> bool {
  unsafe extern "C" {
    fn sysctlbyname(
      name: *const c_char,
      old: *mut c_void,
      len: *mut usize,
      new: *mut c_void,
      size: usize,
    ) -> i32;
  }
  let mut value = 0i32;
  let mut len = size_of::<i32>();
  // SAFETY: name is terminated and len describes the writable integer buffer.
  let rc = unsafe {
    sysctlbyname(
      name.as_ptr(),
      (&raw mut value).cast(),
      &mut len,
      std::ptr::null_mut(),
      0,
    )
  };
  rc == 0 && len == size_of::<i32>() && value == 1
}

fn supported_on_thread(precision: &CStr, supported: &OnceLock<bool>) -> bool {
  if !*supported.get_or_init(|| feature(c"hw.optional.arm.FEAT_SME") && feature(precision)) {
    return false;
  }
  let (bytes, state): (usize, usize);
  // SAFETY: FEAT_SME permits both reads outside streaming mode. Leave any caller's ZA intact.
  unsafe {
    asm!(
      ".arch_extension sme",
      "rdsvl {bytes}, #1",
      "mrs {state}, SVCR",
      bytes = out(reg) bytes, state = out(reg) state,
      options(nostack, nomem, preserves_flags),
    );
  }
  bytes == 64 && state == 0
}

/// The sealed simulation scalars have two full vectors per tile row.
pub(crate) const fn block<T: SimdFloatExt>() -> usize {
  128 / size_of::<T>()
}

pub(crate) fn available<T: SimdFloatExt>() -> bool {
  static F32: OnceLock<bool> = OnceLock::new();
  static F64: OnceLock<bool> = OnceLock::new();
  if size_of::<T>() == 4 {
    supported_on_thread(c"hw.optional.arm.SME_F32F32", &F32)
  } else {
    supported_on_thread(c"hw.optional.arm.FEAT_SME_F64F64", &F64)
  }
}

/// Both inputs must span k positive rows of two vectors, the output a full tile. The caller
/// checks the current thread's streaming state and precision before entering the tile loop.
#[inline]
pub(crate) unsafe fn tile<T: SimdFloatExt>(
  a: *const T,
  b: *const T,
  c: *mut T,
  strides: [usize; 3],
  k: usize,
) {
  let [left, right, stride] = strides.map(|s| s * size_of::<T>());
  macro_rules! kernel {
    ($lanes:literal, $kind:literal, $load:literal, $store:literal) => {
      // SAFETY: the caller supplies full tiles. SMSTART and SMSTOP clobber all vector registers.
      unsafe {
        asm!(
          ".arch_extension sme",
          ".arch_extension sme-f64f64",
          "smstart",
          concat!("ptrue p0.", $kind),
          "zero {{za}}",
          "2:",
          concat!($load, " {{z0.", $kind, "}}, p0/z, [{a}]"),
          concat!($load, " {{z1.", $kind, "}}, p0/z, [{a}, #1, mul vl]"),
          concat!($load, " {{z2.", $kind, "}}, p0/z, [{b}]"),
          concat!($load, " {{z3.", $kind, "}}, p0/z, [{b}, #1, mul vl]"),
          concat!("fmopa za0.", $kind, ", p0/m, p0/m, z0.", $kind, ", z2.", $kind),
          concat!("fmopa za1.", $kind, ", p0/m, p0/m, z0.", $kind, ", z3.", $kind),
          concat!("fmopa za2.", $kind, ", p0/m, p0/m, z1.", $kind, ", z2.", $kind),
          concat!("fmopa za3.", $kind, ", p0/m, p0/m, z1.", $kind, ", z3.", $kind),
          "add {a}, {a}, {left}",
          "add {b}, {b}, {right}",
          "subs {k}, {k}, #1",
          "b.ne 2b",
          "mov w12, #0",
          "add {r}, {c}, #64",
          "add {d}, {c}, {half}",
          "add {s}, {d}, #64",
          "3:",
          concat!($store, " {{za0h.", $kind, "[w12, 0]}}, p0, [{c}]"),
          concat!($store, " {{za1h.", $kind, "[w12, 0]}}, p0, [{r}]"),
          concat!($store, " {{za2h.", $kind, "[w12, 0]}}, p0, [{d}]"),
          concat!($store, " {{za3h.", $kind, "[w12, 0]}}, p0, [{s}]"),
          "add {c}, {c}, {stride}",
          "add {r}, {r}, {stride}",
          "add {d}, {d}, {stride}",
          "add {s}, {s}, {stride}",
          "add w12, w12, #1",
          "cmp w12, {lanes}",
          "b.ne 3b",
          "smstop",
          a = inout(reg) a => _, b = inout(reg) b => _, c = inout(reg) c => _,
          k = inout(reg) k => _, left = in(reg) left, right = in(reg) right,
          stride = in(reg) stride, half = in(reg) stride * $lanes,
          r = out(reg) _, d = out(reg) _, s = out(reg) _, lanes = const $lanes,
          out("x12") _,
          out("p0") _, out("p1") _, out("p2") _, out("p3") _,
          out("p4") _, out("p5") _, out("p6") _, out("p7") _,
          out("p8") _, out("p9") _, out("p10") _, out("p11") _,
          out("p12") _, out("p13") _, out("p14") _, out("p15") _,
          out("v0") _, out("v1") _, out("v2") _, out("v3") _,
          out("v4") _, out("v5") _, out("v6") _, out("v7") _,
          out("v8") _, out("v9") _, out("v10") _, out("v11") _,
          out("v12") _, out("v13") _, out("v14") _, out("v15") _,
          out("v16") _, out("v17") _, out("v18") _, out("v19") _,
          out("v20") _, out("v21") _, out("v22") _, out("v23") _,
          out("v24") _, out("v25") _, out("v26") _, out("v27") _,
          out("v28") _, out("v29") _, out("v30") _, out("v31") _,
          options(nostack),
        );
      }
    };
  }
  if size_of::<T>() == 4 {
    kernel!(16, "s", "ld1w", "st1w");
  } else {
    kernel!(8, "d", "ld1d", "st1d");
  }
}

/// Keep the reduction in a single 256-element panel, as in the portable NEON product.
pub fn supports<T: SimdFloatExt>(rows: usize, columns: usize) -> bool {
  (1..=256).contains(&rows)
    && columns > 0
    && rows.is_multiple_of(block::<T>())
    && columns.is_multiple_of(block::<T>())
    && available::<T>()
}

/// Multiplies a column-major square factor by row-major innovations. On a miss, leaves out intact.
pub fn try_product<T: SimdFloatExt>(
  factor: &Array2<T>,
  innovations: &Array2<T>,
  mut out: ArrayViewMut2<'_, T>,
) -> bool {
  let (m, n) = innovations.dim();
  if factor.dim() != (m, m)
    || out.dim() != (m, n)
    || !factor.t().is_standard_layout()
    || !innovations.is_standard_layout()
    || out.strides()[1] != 1
    || out.strides()[0] < n as isize
    || !supports::<T>(m, n)
  {
    return false;
  }
  let stride = out.strides()[0] as usize;
  for i in (0..m).step_by(block::<T>()) {
    for j in (0..n).step_by(block::<T>()) {
      // SAFETY: the checked layouts span m rows of each input and the complete output tile.
      unsafe {
        tile(
          factor.as_ptr().add(i),
          innovations.as_ptr().add(j),
          out.as_mut_ptr().add(i * stride + j),
          [m, n, stride],
          m,
        );
      }
    }
  }
  true
}

#[cfg(test)]
mod tests {
  use ndarray::ShapeBuilder;
  use ndarray::linalg::general_mat_mul;
  use ndarray::s;

  use super::*;

  fn compare<T: SimdFloatExt + ndarray::LinalgScalar>() {
    let f = T::from_f64_fast;
    let width = block::<T>();
    let n = 64;
    let supported = available::<T>();
    for m in (64..=256).step_by(width) {
      let a = Array2::from_shape_fn((m, m), |(i, j)| f(((i * 13 + j) % 79) as f64 / 39. - 1.));
      let packed = a.t().as_standard_layout().into_owned().reversed_axes();
      let b = Array2::from_shape_fn((m, n), |(i, j)| f(((i + j * 7) % 31) as f64 / 15. - 1.));
      let mut out = Array2::from_elem((m, n + 2), T::one());
      let mut expected = out.clone();
      let hit = try_product(&packed, &b, out.slice_mut(s![.., 1..=n]));
      assert_eq!(hit, supported);
      if hit {
        general_mat_mul(
          T::one(),
          &a,
          &b,
          T::zero(),
          &mut expected.slice_mut(s![.., 1..=n]),
        );
      }
      for (&x, &y) in out.iter().zip(&expected) {
        assert_eq!(x.to_f64().unwrap().to_bits(), y.to_f64().unwrap().to_bits());
      }
    }

    for (m, n) in [(256 + width, 64), (128, 65), (127, 64), (128, 0), (0, 64)] {
      let a = Array2::<T>::zeros((m, m).f());
      let b = Array2::zeros((m, n));
      let mut out = Array2::ones((m, n));
      assert!(!try_product(&a, &b, out.view_mut()));
      assert!(out.iter().all(|&x| x == T::one()));
    }

    let a = Array2::<T>::zeros((128, 128).f());
    let b = Array2::zeros((128, n));
    let mut out = Array2::ones((128, n).f());
    assert!(!try_product(&a, &b, out.view_mut()));
    assert!(out.iter().all(|&x| x == T::one()));
  }

  #[test]
  fn rectangular_products_preserve_padding_and_match_ndarray_bits() {
    compare::<f32>();
    compare::<f64>();
  }
}
