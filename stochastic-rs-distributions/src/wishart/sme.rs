//! Four ZA tiles accumulate the outer products at a 512-bit streaming vector length.

use std::arch::asm;
use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_void;
use std::sync::OnceLock;

use ndarray::Array2;

use super::BartlettProduct;
use super::product;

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

fn available(precision: &CStr, supported: &OnceLock<bool>) -> bool {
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

macro_rules! kernel {
  ($t:ty, $precision:expr, $lanes:literal, $kind:literal, $load:literal, $store:literal) => {
    impl BartlettProduct for $t {
      fn tiled_product(l: &Array2<Self>, a: &Array2<Self>) -> Option<Array2<Self>> {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        const BLOCK: usize = 2 * $lanes;
        if !l.nrows().is_multiple_of(BLOCK) || !available($precision, &SUPPORTED) {
          return None;
        }

        unsafe fn tile(a: *const $t, b: *const $t, c: *mut $t, n: usize, k: usize) {
          let stride = n * size_of::<$t>();
          // SAFETY: k > 0, each row holds two full vectors, and product supplies a BLOCK² output.
          // SMSTART and SMSTOP clobber all vector and predicate registers.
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
              "add {a}, {a}, {stride}",
              "add {b}, {b}, {stride}",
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
              k = inout(reg) k => _, stride = in(reg) stride, half = in(reg) stride * $lanes,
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
        }
        // SAFETY: the CPU supports this FMOPA precision and each row spans two streaming vectors.
        Some(unsafe { product::<_, BLOCK, BLOCK>(l, a, tile) })
      }
    }
  };
}

kernel!(f32, c"hw.optional.arm.SME_F32F32", 16, "s", "ld1w", "st1w");
kernel!(
  f64,
  c"hw.optional.arm.FEAT_SME_F64F64",
  8,
  "d",
  "ld1d",
  "st1d"
);
