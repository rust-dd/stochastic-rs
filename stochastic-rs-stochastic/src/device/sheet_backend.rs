use ndarray::Array2;
#[cfg(device_backend)]
use rayon::prelude::*;
use stochastic_rs_core::simd_rng::SeedExt;

use super::Backend;
use super::error::DeviceError;
#[cfg(accelerate_backend)]
use super::handles::Accelerate;
use super::handles::Cpu;
#[cfg(feature = "cuda")]
use super::handles::Cuda;
#[cfg(metal_backend)]
use super::handles::Metal;
use crate::sheet::fbs::Fbs;
use crate::traits::FloatExt;

/// The 2-D circulant embedding behind [`Fbs`]. Output dimensions one above powers of two
/// use radix-two FFTs even when padded. Other grids stay on the host.
pub trait SheetBackend<T: FloatExt>: Backend {
  /// One sheet, or why the device could not produce it.
  fn try_sheet<S: SeedExt>(&self, fbs: &Fbs<T, S, Self>) -> Result<Array2<T>, DeviceError>;

  /// `m` sheets in one batched call, or why the device could not produce
  /// them.
  fn try_sheets<S: SeedExt>(
    &self,
    fbs: &Fbs<T, S, Self>,
    m: usize,
  ) -> Result<Vec<Array2<T>>, DeviceError>;

  /// Maps one chunk at a time in input order. A later device failure can follow callbacks
  /// for an earlier chunk.
  fn try_sheets_map<S: SeedExt, R: Send>(
    &self,
    fbs: &Fbs<T, S, Self>,
    m: usize,
    f: impl Fn(&Array2<T>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError>;
}

/// The host devices sample a sheet through the process's own sampler, chunked as `ProcessExt`
/// chunks, so a `Cpu` build and a device build that falls back to the host agree to the bit.
macro_rules! host_sheet_backend {
  ($marker:ty) => {
    impl<T: FloatExt> SheetBackend<T> for $marker {
      fn try_sheet<S: SeedExt>(&self, fbs: &Fbs<T, S, Self>) -> Result<Array2<T>, DeviceError> {
        Ok(fbs.host_sheet())
      }

      fn try_sheets<S: SeedExt>(
        &self,
        fbs: &Fbs<T, S, Self>,
        m: usize,
      ) -> Result<Vec<Array2<T>>, DeviceError> {
        Ok(crate::traits::process::sample_par_chunked(fbs, m))
      }

      fn try_sheets_map<S: SeedExt, R: Send>(
        &self,
        fbs: &Fbs<T, S, Self>,
        m: usize,
        f: impl Fn(&Array2<T>) -> R + Sync,
      ) -> Result<Vec<R>, DeviceError> {
        Ok(crate::traits::process::sample_map_chunked(fbs, m, f))
      }
    }
  };
}

host_sheet_backend!(Cpu);
#[cfg(accelerate_backend)]
host_sheet_backend!(Accelerate);

/// A [`SheetBackend`] impl for a GPU marker whose `$sampler` returns the batch's sheets, gated on
/// the backend's cfg, for the scalars its kernels compute in.
macro_rules! gpu_sheet_backend {
  ($cfg:meta, $marker:ident => $sampler:ident, $collect:ident, $($scalar:ty),+) => {
    $(
      #[cfg($cfg)]
      impl SheetBackend<$scalar> for $marker {
        fn try_sheet<S: SeedExt>(
          &self,
          fbs: &Fbs<$scalar, S, Self>,
        ) -> Result<Array2<$scalar>, DeviceError> {
          Ok(
            fbs
              .$sampler(1, self)?
              .pop()
              .expect("one sheet was asked for"),
          )
        }

        fn try_sheets<S: SeedExt>(
          &self,
          fbs: &Fbs<$scalar, S, Self>,
          m: usize,
        ) -> Result<Vec<Array2<$scalar>>, DeviceError> {
          fbs.$sampler(m, self)
        }

        fn try_sheets_map<S: SeedExt, R: Send>(
          &self,
          fbs: &Fbs<$scalar, S, Self>,
          m: usize,
          f: impl Fn(&Array2<$scalar>) -> R + Sync,
        ) -> Result<Vec<R>, DeviceError> {
          fbs.$collect(m, self, |out, chunk| {
            out.par_extend(chunk.par_iter().map(&f));
          })
        }
      }
    )+
  };
}

gpu_sheet_backend!(feature = "cuda", Cuda => sample_cuda_sheets, collect_cuda_sheets, f32, f64);
gpu_sheet_backend!(metal_backend, Metal => sample_metal_sheets, collect_metal_sheets, f32);
