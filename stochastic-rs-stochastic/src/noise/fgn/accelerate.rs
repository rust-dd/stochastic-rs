//! fGN on Apple's vDSP FFT, with the setup and split-complex scratch cached per thread by `log2n`.
//! Seed consumption ignores the thread count, but `vDSP_fft_zip` is not bit-stable call to call.
use std::any::TypeId;
use std::cell::RefCell;
use std::ffi::c_void;

use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;

use super::Fgn;
use crate::buffer::array1_from_fill;
use crate::device::DeviceError;
use crate::traits::FloatExt;

type Result<T> = std::result::Result<T, DeviceError>;

#[repr(C)]
struct DSPSplitComplex {
  realp: *mut f32,
  imagp: *mut f32,
}

const FFT_FORWARD: i32 = 1;
const FFT_RADIX2: i32 = 0;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
  fn vDSP_create_fftsetup(log2n: u64, radix: i32) -> *mut c_void;
  fn vDSP_destroy_fftsetup(setup: *mut c_void);
  fn vDSP_fft_zip(
    setup: *mut c_void,
    c: *mut DSPSplitComplex,
    stride: i64,
    log2n: u64,
    direction: i32,
  );
}

/// A vDSP FFT setup owned by the thread that created it; freed when it exits or releases it.
struct FftSetup {
  log2n: u64,
  ptr: *mut c_void,
}

impl Drop for FftSetup {
  fn drop(&mut self) {
    unsafe { vDSP_destroy_fftsetup(self.ptr) };
  }
}

/// Split-complex scratch and the f32 eigenvalues when a wider caller needs conversion.
struct Scratch {
  real: Vec<f32>,
  imag: Vec<f32>,
  eig: Vec<f32>,
}

impl Scratch {
  const EMPTY: Self = Self {
    real: Vec::new(),
    imag: Vec::new(),
    eig: Vec::new(),
  };
}

thread_local! {
  static SETUPS: RefCell<Vec<FftSetup>> = const { RefCell::new(Vec::new()) };
  static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch::EMPTY) };
}

/// The vDSP setup for `log2n`, created once per thread; the pointer stays valid while the caller
/// holds the thread's scratch, because a release skips a held scratch and its setups.
fn cached_setup(log2n: u64) -> Result<*mut c_void> {
  SETUPS.with(|cell| {
    let mut setups = cell.borrow_mut();
    if let Some(s) = setups.iter().find(|s| s.log2n == log2n) {
      return Ok(s.ptr);
    }
    let ptr = unsafe { vDSP_create_fftsetup(log2n, FFT_RADIX2) };
    if ptr.is_null() {
      return Err(DeviceError::Launch(format!(
        "vDSP_create_fftsetup failed for log2n={log2n}"
      )));
    }
    setups.push(FftSetup { log2n, ptr });
    Ok(ptr)
  })
}

/// Destroys the calling thread's vDSP setups and drops its split-complex scratch, unless a
/// transform on this thread holds them.
pub(crate) fn release_accelerate_scratch() {
  SCRATCH.with(|scratch| {
    if let Ok(mut scratch) = scratch.try_borrow_mut() {
      *scratch = Scratch::EMPTY;
      SETUPS.with_borrow_mut(Vec::clear);
    }
  });
}

fn sample_f32<T: FloatExt, S: SeedExt>(
  eig_t: &[T],
  n: usize,
  m: usize,
  offset: usize,
  hurst: f64,
  t: f64,
  seed: &S,
) -> Result<Array2<T>> {
  let traj_size = 2 * n;
  let out_size = n - offset;
  let scale = (out_size.max(1) as f32).powf(-(hurst as f32)) * (t as f32).powf(hurst as f32);
  let total = m * traj_size;
  let log2n = traj_size.trailing_zeros() as u64;
  let is_f32 = TypeId::of::<T>() == TypeId::of::<f32>();

  SCRATCH.with(|cell| {
    let Scratch { real, imag, eig } = &mut *cell.borrow_mut();
    let setup = cached_setup(log2n)?;

    // f32 eigenvalues: zero-copy when `T == f32`, else convert once into the
    // cached `eig` buffer (no per-call allocation either way).
    let eig_f32: &[f32] = if is_f32 {
      // SAFETY: `T == f32`, checked above, and the eigenvalue slice is contiguous.
      unsafe { std::slice::from_raw_parts(eig_t.as_ptr() as *const f32, eig_t.len()) }
    } else {
      eig.clear();
      eig.extend(eig_t.iter().map(|x| x.to_f32().unwrap()));
      eig.as_slice()
    };

    real.resize(total, 0.0);
    imag.resize(total, 0.0);
    let mut normal =
      stochastic_rs_distributions::normal::SimdNormal::<f32>::new(0.0, 1.0).seeded(seed);
    normal.fill_slice(real.as_mut_slice());
    normal.fill_slice(imag.as_mut_slice());

    // Scale by the tiled eigenvalues (no per-element modulo).
    for b in 0..m {
      let base = b * traj_size;
      for j in 0..traj_size {
        let e = eig_f32[j];
        real[base + j] *= e;
        imag[base + j] *= e;
      }
    }

    // In-place forward FFT per trajectory, sharing the cached setup.
    for b in 0..m {
      let base = b * traj_size;
      let mut sc = DSPSplitComplex {
        realp: real[base..].as_mut_ptr(),
        imagp: imag[base..].as_mut_ptr(),
      };
      unsafe { vDSP_fft_zip(setup, &mut sc, 1, log2n, FFT_FORWARD) };
    }

    // Scale in vDSP's precision before widening. Release the scratch before any user callback.
    let values = array1_from_fill(m * out_size, |dst| {
      for (row, src) in dst
        .chunks_exact_mut(out_size)
        .zip(real.chunks_exact(traj_size))
      {
        for (x, &value) in row.iter_mut().zip(&src[1..]) {
          *x = T::from_f32_fast(value * scale);
        }
      }
    });
    Ok(
      values
        .into_shape_with_order((m, out_size))
        .expect("vDSP output shape"),
    )
  })
}

impl<T: FloatExt, S: SeedExt, B> Fgn<T, S, B> {
  /// `m` paths in one vDSP batch from an external `seed`, not `self.seed`, so that
  /// `FgnBackend::generate_batch` runs chunks whose stream does not depend on the thread count.
  pub(crate) fn sample_accelerate_impl<S2: SeedExt>(
    &self,
    m: usize,
    seed: &S2,
  ) -> Result<Array2<T>> {
    let n = self.padded_n;
    let offset = self.offset;
    let hurst = self.hurst().to_f64().unwrap();
    let t = self.t().unwrap_or(T::one()).to_f64().unwrap();
    let eig_t = self.sqrt_eigenvalues();
    sample_f32::<T, S2>(eig_t, n, m, offset, hurst, t, seed)
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  fn repeated_rows<T: FloatExt>() {
    use crate::device::Accelerate;
    use crate::traits::ProcessExt;

    let make =
      || Fgn::new(T::from_f64_fast(0.7), 37, None, Deterministic::new(43)).on::<Accelerate>();
    let (a, b) = (make(), make());
    for m in [0, 1, 64, 65, 129, 65] {
      let owned = a.sample_par(m);
      let borrowed = b.sample_map_view(m, |row| row.to_owned());
      assert_eq!(a.seed().current(), b.seed().current());
      assert_eq!((owned.len(), borrowed.len()), (m, m));
      for (x, y) in owned.iter().flatten().zip(borrowed.iter().flatten()) {
        // Both result types come from the same single-precision vDSP transform.
        assert!((*x - *y).abs() <= T::from_f32_fast(64.0 * f32::EPSILON));
      }
    }
  }

  #[test]
  fn borrowed_and_owned_batches_advance_the_same_chunk_seeds() {
    rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        repeated_rows::<f32>();
        repeated_rows::<f64>();
      });
  }

  /// `f64` also exercises the eigenvalue conversion buffer.
  #[test]
  fn a_released_thread_holds_no_setup_or_scratch() {
    let fgn = Fgn::<f64, _>::new(0.7, 1024, Some(1.0), Deterministic::new(3));
    let before = fgn
      .sample_accelerate_impl(4, &Deterministic::new(5))
      .unwrap();
    assert!(SETUPS.with_borrow(|setups| !setups.is_empty()));
    assert!(SCRATCH.with_borrow(|s| s.eig.capacity() > 0));
    release_accelerate_scratch();
    assert!(SETUPS.with_borrow(Vec::is_empty));
    assert!(
      SCRATCH.with_borrow(|s| { s.real.capacity() + s.imag.capacity() + s.eig.capacity() == 0 })
    );
    let after = fgn
      .sample_accelerate_impl(4, &Deterministic::new(5))
      .unwrap();
    assert_eq!(before.dim(), after.dim());
  }

  /// A release that runs while a transform holds the scratch skips it and the setup it reads.
  #[test]
  fn a_release_inside_a_transform_keeps_its_scratch_and_setups() {
    let fgn = Fgn::<f32, _>::new(0.7, 1024, Some(1.0), Deterministic::new(3));
    fgn
      .sample_accelerate_impl(4, &Deterministic::new(5))
      .unwrap();
    SCRATCH.with_borrow(|_| release_accelerate_scratch());
    assert!(SETUPS.with_borrow(|setups| !setups.is_empty()));
    assert!(SCRATCH.with_borrow(|s| s.real.capacity() > 0));
  }
}
