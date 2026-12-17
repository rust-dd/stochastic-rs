//! Apple vForce transforms for bulk samplers.

use std::mem::MaybeUninit;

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

macro_rules! kernels {
  ($t:ty, $exp:ident, $pow:ident) => {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
      fn $exp(out: *mut $t, x: *const $t, n: *const i32);

      fn $pow(out: *mut $t, exponent: *const $t, x: *const $t, n: *const i32);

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
    }
  };
}

kernels!(f32, vvexpf, vvpowsf);
kernels!(f64, vvexp, vvpows);
