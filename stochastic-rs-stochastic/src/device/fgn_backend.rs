use ndarray::Array1;
use ndarray::parallel::prelude::*;
#[cfg(feature = "cuda")]
use rayon::iter::ParallelExtend;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::Backend;
use super::chunks::device_panic;
use super::error::DeviceError;
#[cfg(accelerate_backend)]
use super::handles::Accelerate;
use super::handles::Cpu;
#[cfg(feature = "cuda")]
use super::handles::Cuda;
#[cfg(metal_backend)]
use super::handles::Metal;
use crate::buffer::array1_from_fill;
#[cfg(accelerate_backend)]
use crate::buffer::try_collect_chunks;
use crate::noise::fgn::Fgn;
use crate::traits::FloatExt;
#[cfg(accelerate_backend)]
use crate::traits::process::chunk_count;
#[cfg(accelerate_backend)]
use crate::traits::process::chunk_lens;

/// Circulant-embedding fGN from the caller's `seed`, not `fgn.seed`; bit-identical on [`Cpu`] only.
/// See <https://stochastic.rust-dd.com/docs/concepts/backends#reproducibility-per-backend>.
pub trait FgnBackend<T: FloatExt>: Backend {
  /// One fGN increment vector, or why the device could not produce it.
  fn try_generate<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<Array1<T>, DeviceError>;

  /// `m` fGN paths in one batched call. The CPU devices derive one seed per path or chunk from
  /// `seed`; a GPU draws one launch seed from it per call, so a chunked batch equals one launch.
  fn try_generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Result<Vec<Array1<T>>, DeviceError>;

  /// `f` over `m` fGN paths. The default owns each row first; a device overrides it to hand `f`
  /// the rows of its `m × n` block, saving a copy per path. The CPU devices' paths are owned.
  fn try_generate_map<S: SeedExt, S2: SeedExt, R: Send>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError> {
    Ok(
      self
        .try_generate_batch(fgn, m, seed)?
        .iter()
        .map(|path| f(path.view()))
        .collect(),
    )
  }

  /// [`try_generate_map`](Self::try_generate_map), panicking with the
  /// device's error.
  fn generate_map<S: SeedExt, S2: SeedExt, R: Send>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Vec<R> {
    self
      .try_generate_map(fgn, m, seed, f)
      .unwrap_or_else(device_panic)
  }

  /// [`try_generate`](Self::try_generate), panicking with the device's error.
  fn generate<S: SeedExt, S2: SeedExt>(&self, fgn: &Fgn<T, S, Self>, seed: &S2) -> Array1<T> {
    self.try_generate(fgn, seed).unwrap_or_else(device_panic)
  }

  /// [`try_generate_batch`](Self::try_generate_batch), panicking with the
  /// device's error.
  fn generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Vec<Array1<T>> {
    self
      .try_generate_batch(fgn, m, seed)
      .unwrap_or_else(device_panic)
  }

  /// Two paths from one batched call, the device's error instead of its
  /// panic.
  fn try_generate_pair<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<(Array1<T>, Array1<T>), DeviceError> {
    let mut paths = self.try_generate_batch(fgn, 2, seed)?;
    let second = paths.pop().expect("generate_batch(2) yields two paths");
    let first = paths.pop().expect("generate_batch(2) yields two paths");
    Ok((first, second))
  }

  /// The CPU writes the two components of one FFT directly into the caller's rows.
  #[doc(hidden)]
  fn try_fill_pair<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
    real: &mut [T],
    imag: &mut [T],
  ) -> Result<(), DeviceError> {
    let (a, b) = self.try_generate_pair(fgn, seed)?;
    real.copy_from_slice(a.as_slice().expect("contiguous fGn row"));
    imag.copy_from_slice(b.as_slice().expect("contiguous fGn row"));
    Ok(())
  }

  /// Two paths from one batched call.
  fn generate_pair<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> (Array1<T>, Array1<T>) {
    self
      .try_generate_pair(fgn, seed)
      .unwrap_or_else(device_panic)
  }
}

/// Bit-identical for one seed and one `m`, on any machine and under any rayon thread-pool size.
impl<T: FloatExt> FgnBackend<T> for Cpu {
  fn try_generate<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<Array1<T>, DeviceError> {
    Ok(fgn.sample_cpu_impl(seed))
  }

  /// One basis per path, derived before rayon, so no thread count changes a path's basis. Not
  /// chunked: the FFT nests a rayon region, and chunking doubled the wall time at `m = 1000`.
  fn try_generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Result<Vec<Array1<T>>, DeviceError> {
    let paths = (0..m)
      .map(|_| seed.derive())
      .collect::<Vec<_>>()
      .into_par_iter()
      .map(|path_seed| {
        let mut normal = SimdNormal::<T>::new(T::zero(), T::one()).seeded(&path_seed);
        array1_from_fill(fgn.n(), |out| fgn.fill_cpu(&mut normal, out))
      })
      // An indexed parallel iterator collects in index order whatever the completion order.
      .collect();
    Ok(paths)
  }

  fn try_generate_pair<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<(Array1<T>, Array1<T>), DeviceError> {
    Ok(fgn.sample_pair_cpu_impl(seed))
  }

  fn try_fill_pair<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
    real: &mut [T],
    imag: &mut [T],
  ) -> Result<(), DeviceError> {
    fgn.fill_pair_cpu(seed, real, imag);
    Ok(())
  }
}

#[cfg(feature = "cuda")]
impl<T: crate::noise::fgn::cuda::sampler::Precision> FgnBackend<T> for Cuda {
  fn try_generate<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<Array1<T>, DeviceError> {
    Ok(
      fgn
        .sample_cuda_impl(1, seed, self)?
        .index_axis_move(ndarray::Axis(0), 0),
    )
  }

  fn try_generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Result<Vec<Array1<T>>, DeviceError> {
    self.try_generate_map(fgn, m, seed, |row| row.to_owned())
  }

  fn try_generate_map<S: SeedExt, S2: SeedExt, R: Send>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError> {
    let mut output = Vec::with_capacity(m);
    fgn.visit_cuda_chunks(m, seed, self, |chunk| {
      output.par_extend(chunk.outer_iter().into_par_iter().map(&f));
    })?;
    Ok(output)
  }
}

/// Owned rows copy from shared Metal storage; map callbacks borrow it. Best effort, as on `Cuda`:
/// one seed gives one batch, but identical bits across drivers, devices or runs are not promised.
#[cfg(metal_backend)]
impl FgnBackend<f32> for Metal {
  fn try_generate<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<f32, S, Self>,
    seed: &S2,
  ) -> Result<Array1<f32>, DeviceError> {
    Ok(
      fgn
        .sample_metal_impl(1, seed, self)?
        .pop()
        .expect("one requested row"),
    )
  }

  fn try_generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<f32, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Result<Vec<Array1<f32>>, DeviceError> {
    fgn.sample_metal_impl(m, seed, self)
  }

  fn try_generate_map<S: SeedExt, S2: SeedExt, R: Send>(
    &self,
    fgn: &Fgn<f32, S, Self>,
    m: usize,
    seed: &S2,
    f: impl Fn(ndarray::ArrayView1<f32>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError> {
    fgn.map_metal_impl(m, seed, self, f)
  }
}

/// Seed consumption ignores the thread count (one basis per `chunk_count(m)` chunk), but vDSP is
/// not bit-stable: under full load 21 of 400 `(n, m)` sweeps diverged, worst `2.08e-3` (M4 Max).
#[cfg(accelerate_backend)]
impl<T: FloatExt> FgnBackend<T> for Accelerate {
  fn try_generate<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    seed: &S2,
  ) -> Result<Array1<T>, DeviceError> {
    Ok(
      fgn
        .sample_accelerate_impl(1, seed)?
        .index_axis_move(ndarray::Axis(0), 0),
    )
  }

  fn try_generate_batch<S: SeedExt, S2: SeedExt>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
  ) -> Result<Vec<Array1<T>>, DeviceError> {
    if m == chunk_count(m) {
      let chunks = (0..m).map(|_| (seed.derive(), 1)).collect();
      return try_collect_chunks(chunks, m, |chunk_seed| {
        move || self.try_generate(fgn, &chunk_seed)
      });
    }
    self.try_generate_map(fgn, m, seed, |row| row.to_owned())
  }

  /// vDSP fills a chunk as one block, so the rows are read where they lie, not owned first.
  /// Chunks, per-chunk seeds and order are the batch form's: the same paths from the same streams.
  fn try_generate_map<S: SeedExt, S2: SeedExt, R: Send>(
    &self,
    fgn: &Fgn<T, S, Self>,
    m: usize,
    seed: &S2,
    f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync,
  ) -> Result<Vec<R>, DeviceError> {
    let chunks = chunk_lens(m, chunk_count(m))
      .map(|len| ((len, seed.derive()), len))
      .collect();
    let f = &f;
    try_collect_chunks(chunks, m, |(len, chunk_seed)| {
      let block = fgn.sample_accelerate_impl(len, &chunk_seed);
      let mut i = 0;
      move || {
        let row = block.as_ref().map_err(Clone::clone)?.row(i);
        i += 1;
        Ok(f(row))
      }
    })
  }
}
