//! Stein's (2002) intrinsic embedding for the isotropic fractional Brownian field.
//! The Gaussian correction follows eq. (16). If the compact embedding would distort
//! the target increments, the FFT runs on an extended grid and the output is cropped.
//!
//! $$
//! \operatorname{Cov}(X_s, X_t)=\\|s\\|^{\alpha}+\\|t\\|^{\alpha}-\\|s-t\\|^{\alpha},\qquad \alpha=2H,
//! \qquad \mathbb E\[(X_s-X_t)^2\]=2\\|s-t\\|^{\alpha}\ \text{for}\ \\|s-t\\|\le 1\ \text{on}\ (0,r\]^2
//! $$
//!
//! $$
//! \operatorname{Cov}(Y_s,Y_t)=\rho(s-t),\quad \rho(h)=\begin{cases}
//! c_0+c_2\\|h\\|^2-\\|h\\|^{\alpha},&\\|h\\|\le 1\\\\ \beta\\,(r-\\|h\\|)^3/\\|h\\|,&1<\\|h\\|\le r
//! \end{cases}\quad(\beta=0,\ \alpha\le 1.5),\qquad
//! X_t=Y_t-Y_{t_1}+\sqrt{2c_2}\\,t^\top Z,\quad Z\sim\mathcal N(0,I_2)
//! $$
//!
//! Reference: Stein (2002), J. Comput. Graph. Statist. 11(3), 587–599, DOI 10.1198/106186002466
//! Reference: Kroese & Botev (2015), Spatial process simulation, §4.4, eq. (16), arXiv:1308.0399
//!

use std::sync::Arc;

use ndarray::Array1;
use ndarray::Array2;
use ndrustfft::FftHandler;
use ndrustfft::ndfft_inplace;
use num_complex::Complex;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use self::embedding::Embedding;
use crate::device::Cpu;
#[cfg(any(test, device_backend))]
use crate::device::DeviceError;
use crate::device::SheetBackend;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
mod embedding;
#[cfg(metal_backend)]
pub(crate) mod metal;

struct Grid<T> {
  rows: FftHandler<T>,
  cols: FftHandler<T>,
  tx: Array1<T>,
  ty: Array1<T>,
}

impl<T> std::fmt::Debug for Grid<T> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Grid")
      .field("rows", &self.ty.len())
      .field("cols", &self.tx.len())
      .finish_non_exhaustive()
  }
}

/// Isotropic fractional Brownian field constructed by circulant embedding.
///
/// For `0 < hurst <= 0.75` the cutoff must be finite and positive. For
/// `0.75 < hurst < 1` the outer branch divides by `3r(r² − 1)`, so `r > 1` and
/// that denominator must be finite. Kroese and Botev (§4.4, Table 1) use
/// `r = 1` and `r = 2`, respectively.
///
/// The sampler expands the FFT grid if the compact spectrum has negative
/// eigenvalues or loses the first increment to rounding. This uses more memory
/// and changes seeded samples for those grids. Output coordinates stay fixed.
/// At extreme grid scales the linear correction can overflow.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Fbs<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  hurst: T,
  rows: usize,
  cols: usize,
  r: T,
  seed: S,
  backend: B,
  embedding: Arc<Embedding<T>>,
  grid: Arc<Grid<T>>,
}

impl<T: FloatExt, S: SeedExt> Fbs<T, S> {
  /// Panics unless both dimensions are at least two, `0 < hurst < 1` and
  /// the finite, positive cutoff `r` meets the [embedding conditions](Fbs).
  pub fn new(hurst: T, rows: usize, cols: usize, r: T, seed: S) -> Self {
    Self::build(hurst, rows, cols, r, seed, Cpu)
  }
}

impl<T: FloatExt, S: SeedExt, B> Fbs<T, S, B> {
  parameter_getters! {
    /// Hurst exponent for both coordinates. The covariance uses `α = 2H`.
    hurst: T,

    /// Grid points along the sheet's second axis (rows of the output).
    rows: usize,

    /// Grid points along the sheet's first axis (columns of the output).
    cols: usize,

    /// Extent of the output grid `(0, r]²`. The internal FFT grid can be larger.
    r: T,

    /// Seed source at its current stream position.
    seed: &S,
  }

  fn build(hurst: T, rows: usize, cols: usize, r: T, seed: S, backend: B) -> Self {
    require!(hurst.is_finite(), hurst);
    require!(hurst > T::zero() && hurst < T::one(), hurst);
    require!(r.is_finite() && r > T::zero(), r);
    require!(rows >= 2, rows);
    require!(cols >= 2, cols);
    let embedding = Arc::new(Embedding::new(hurst, rows, cols, r));
    let span = embedding.span;
    let grid = Arc::new(Grid {
      rows: FftHandler::new(embedding.roots.nrows()),
      cols: FftHandler::new(embedding.roots.ncols()),
      tx: Array1::linspace(span / T::from_usize_(cols), span, cols),
      ty: Array1::linspace(span / T::from_usize_(rows), span, rows),
    });
    Self {
      grid,
      backend,
      hurst,
      rows,
      cols,
      r,
      seed,
      embedding,
    }
  }

  /// Rebuild for `0 < hurst < 1`. Before raising `hurst` above `0.75`, use
  /// [`with_r`](Self::with_r) to set `r > 1` or the new pair will panic.
  #[must_use]
  pub fn with_hurst(self, hurst: T) -> Self {
    Self::build(hurst, self.rows, self.cols, self.r, self.seed, self.backend)
  }

  /// Rebuild the embedding for at least two rows.
  #[must_use]
  pub fn with_rows(self, rows: usize) -> Self {
    Self::build(self.hurst, rows, self.cols, self.r, self.seed, self.backend)
  }

  /// Rebuild the embedding for at least two columns.
  #[must_use]
  pub fn with_cols(self, cols: usize) -> Self {
    Self::build(self.hurst, self.rows, cols, self.r, self.seed, self.backend)
  }

  /// Rebuild for a finite, positive cutoff satisfying the [embedding conditions](Fbs).
  /// Before reducing `r` to one or less, lower [`hurst`](Self::with_hurst) to at most `0.75`.
  #[must_use]
  pub fn with_r(self, r: T) -> Self {
    Self::build(self.hurst, self.rows, self.cols, r, self.seed, self.backend)
  }

  /// Replace the stream without recomputing the embedding.
  #[must_use]
  pub fn with_seed(self, seed: S) -> Self {
    Self { seed, ..self }
  }
}

impl<T: FloatExt, S: SeedExt, B: SheetBackend<T>> Fbs<T, S, B> {
  /// One sheet from this process's own sampler, the seed advanced as [`ProcessExt::sample`]
  /// advances it: the host devices' output, and a device build's off the powers of two.
  pub(crate) fn host_sheet(&self) -> Array2<T> {
    crate::traits::process::sample_host(self)
  }
}

backend_switch!([T: FloatExt, S: SeedExt] Fbs<T, S> { hurst, rows, cols, r, seed, embedding, grid } via sheet);

impl<T: FloatExt, S: SeedExt, B: SheetBackend<T>> crate::traits::Sealed for Fbs<T, S, B> {}

impl<T: FloatExt, S: SeedExt, B: SheetBackend<T>> ProcessExt<T> for Fbs<T, S, B> {
  type Output = Array2<T>;
  type Sampler<'s>
    = FbsSampler<T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> FbsSampler<T, S> {
    FbsSampler {
      embedding: Arc::clone(&self.embedding),
      grid: Arc::clone(&self.grid),
      work: None,
      seed: self.seed.derive(),
    }
  }

  routed_sampling!(sheet);

  /// When each output dimension minus one is a power of two, an extended embedding
  /// also uses radix-two sizes. Other output grids keep their host dispatch.
  fn device_fallback(&self) -> Option<&'static str> {
    (!embedding::device_grid(self.embedding.output))
      .then_some("an output dimension minus one that is not a power of two")
  }
}

/// Reusable [`Fbs`] sampling state: owns the seed source and shares the process's embedding. The
/// matrix draw, then the two normals of the linear correction come from the derived seed.
#[doc(hidden)]
#[derive(Debug)]
pub struct FbsSampler<T: FloatExt, S: SeedExt> {
  embedding: Arc<Embedding<T>>,
  grid: Arc<Grid<T>>,
  work: Option<Workspace<T>>,
  seed: S,
}

#[derive(Debug)]
struct Workspace<T> {
  values: Array2<Complex<T>>,
  column: Array1<Complex<T>>,
}

impl<T: FloatExt, S: SeedExt> FbsSampler<T, S> {
  fn fill(&mut self, field: &mut Array2<T>) {
    // All chunks are constructed before Rayon runs. Allocate a grid only for active chunks.
    let Workspace { values, column } = self.work.get_or_insert_with(|| Workspace {
      values: Array2::zeros(self.embedding.roots.dim()),
      column: Array1::zeros(self.embedding.roots.nrows()),
    });
    let mut normal = SimdNormal::<T>::new(T::zero(), T::one()).seeded(&self.seed);
    for (z, &lambda) in values.iter_mut().zip(self.embedding.roots.iter()) {
      *z = Complex::new(lambda, T::zero()) * Complex::new(normal.sample(), normal.sample());
    }
    for mut lane in values.columns_mut() {
      column.assign(&lane);
      ndfft_inplace(column, &self.grid.rows, 0);
      lane.assign(column);
    }
    ndfft_inplace(values, &self.grid.cols, 1);

    let shift = values[[0, 0]].re;
    let mut correction = SimdNormal::<T>::new(T::zero(), T::one()).seeded(&self.seed);
    let mut z = [T::zero(); 2];
    correction.fill_slice(&mut z);
    for ((i, j), x) in field.indexed_iter_mut() {
      *x = (values[[i, j]].re - shift)
        + self.embedding.correction * (self.grid.ty[i] * z[0] + self.grid.tx[j] * z[1]);
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for FbsSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for FbsSampler<T, S> {
  type Output = Array2<T>;

  fn sample_into(&mut self, out: &mut Array2<T>) {
    let shape = (self.grid.ty.len(), self.grid.tx.len());
    if out.dim() != shape {
      *out = Array2::zeros(shape);
    }
    self.fill(out);
  }

  fn sample(&mut self) -> Array2<T> {
    let mut out = Array2::zeros((self.grid.ty.len(), self.grid.tx.len()));
    self.fill(&mut out);
    out
  }
}

// Finishing the device read before calling user code lets a callback sample again on this thread.
#[cfg(any(test, device_backend))]
fn collect_sheet_chunks<T: FloatExt, R>(
  sheets: usize,
  rows: usize,
  mut launch: impl FnMut(usize, usize) -> Result<Vec<Array2<T>>, DeviceError>,
  mut consume: impl FnMut(&mut Vec<R>, Vec<Array2<T>>),
) -> Result<Vec<R>, DeviceError> {
  let mut out = Vec::with_capacity(sheets);
  crate::device::over_chunks(sheets, rows, |first, len| {
    let chunk = launch(first, len)?;
    consume(&mut out, chunk);
    Ok(())
  })?;
  Ok(out)
}

/// The FFT plans and cached roots depend on both the field and the periodic grid.
#[cfg(device_backend)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct SheetKey {
  hurst: u64,
  extent: u64,
  fft: (usize, usize),
}

#[cfg(device_backend)]
struct SheetLaunch<'a, F> {
  lam: &'a [F],
  m: usize,
  n: usize,
  r: F,
  corr: F,
  key: SheetKey,
}

#[cfg(device_backend)]
impl<T: FloatExt, S: SeedExt, B> Fbs<T, S, B> {
  fn launch<'a, F: FloatExt>(&self, lam: &'a [F]) -> SheetLaunch<'a, F> {
    SheetLaunch {
      lam,
      m: self.rows,
      n: self.cols,
      r: F::from_f64_fast(self.embedding.span.to_f64().unwrap()),
      corr: F::from_f64_fast(self.embedding.correction.to_f64().unwrap()),
      key: SheetKey {
        hurst: self.hurst.to_f64().unwrap().to_bits(),
        extent: self.r.to_f64().unwrap().to_bits(),
        fft: self.embedding.roots.dim(),
      },
    }
  }

  /// A batch's flat `sheets · rows · cols` values as one array per sheet.
  pub(crate) fn sheets_from_flat<F: Copy + Into<f64>>(&self, flat: &[F]) -> Vec<Array2<T>> {
    let (m, n) = (self.rows, self.cols);
    flat
      .chunks_exact(m * n)
      .map(|sheet| {
        Array2::from_shape_fn((m, n), |(i, j)| T::from_f64_fast(sheet[i * n + j].into()))
      })
      .collect()
  }
}

py_process_2d!(PyFbs, Fbs, "Fbs",
  sig: (hurst, rows, cols, r, seed=None, dtype=None),
  params: (hurst: f64, rows: usize, cols: usize, r: f64),
  device
);

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  fn repeated<T: FloatExt>() {
    for (m, n) in [(2, 2), (9, 5), (10, 12)] {
      let make = || {
        Fbs::new(
          T::from_f64_fast(0.7),
          m,
          n,
          T::one(),
          Deterministic::new(311),
        )
      };
      let process = make();
      let mut sampler = process.sampler();
      let reference = make();
      let mut fresh = reference.sampler();
      let mut field = Array2::<T>::zeros((n, m)).reversed_axes();
      let ptr = field.as_ptr();
      for _ in 0..3 {
        field.fill(T::nan());
        sampler.sample_into(&mut field);
        assert_eq!(field, fresh.sample());
        assert_eq!(field.as_ptr(), ptr);
        assert!(Arc::ptr_eq(&process.grid, &sampler.grid));
      }
    }
  }

  #[test]
  fn sheet_chunks_are_consumed_in_order_before_retrying_or_launching_more() {
    use std::cell::Cell;

    for sheets in [0, 1, 7, 101] {
      let mapped = Cell::new(0);
      let mut launches = Vec::new();
      let values = collect_sheet_chunks(
        sheets,
        3,
        |first, len| {
          assert_eq!(first, mapped.get());
          assert!(len <= 3);
          launches.push((first, len));
          if first == 3 && len == 3 {
            return Err(DeviceError::OutOfMemory("retry".into()));
          }
          Ok(
            (first..first + len)
              .map(|i| Array2::from_elem((2, 2), i as f32))
              .collect(),
          )
        },
        |out, chunk| {
          mapped.set(mapped.get() + chunk.len());
          out.extend(chunk.iter().map(|a| a[[0, 0]] as usize));
        },
      )
      .unwrap();
      assert!(values.into_iter().eq(0..sheets));
      if sheets >= 7 {
        assert_eq!(&launches[..3], &[(0, 3), (3, 3), (3, 1)]);
      }
    }
  }

  #[cfg(device_backend)]
  fn check_mapped_sheets<T: FloatExt, B: SheetBackend<T> + Default>(device: B) {
    let make = |device| {
      Fbs::<T, _>::new(
        T::from_f64_fast(0.7),
        9,
        5,
        T::one(),
        Deterministic::new(319),
      )
      .with_backend(device)
    };
    let full = make(B::default());
    let mapped = make(device);
    let stream = mapped.seed().clone();
    for count in [0, 1, 7, 5] {
      let expected = full.try_sample_par(count).unwrap();
      let values = mapped.try_sample_map(count, |sheet| sheet[[8, 4]]).unwrap();
      assert!(values.into_iter().eq(expected.iter().map(|a| a[[8, 4]])));
      stream.next_seed();
      assert_eq!(stream.current(), mapped.seed().current());
    }
    assert_eq!(full.sample(), mapped.sample());
  }

  #[cfg(feature = "cuda")]
  #[test]
  fn mapped_cuda_sheets_keep_the_order_and_seed_of_a_full_batch() {
    let device = crate::device::Cuda::default().with_batch_budget(1);
    check_mapped_sheets::<f32, _>(device.clone());
    check_mapped_sheets::<f64, _>(device);
  }

  #[cfg(metal_backend)]
  #[test]
  fn mapped_metal_sheets_keep_the_order_and_seed_of_a_full_batch() {
    check_mapped_sheets::<f32, _>(crate::device::Metal::default().with_batch_budget(1));
  }

  #[cfg(metal_backend)]
  #[test]
  fn a_metal_map_callback_can_sample_another_sheet_on_the_same_thread() {
    use crate::device::Metal;

    rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .unwrap()
      .install(|| {
        let outer = Fbs::<f32, _>::new(0.7, 9, 5, 1.0, Deterministic::new(329))
          .with_backend(Metal::default().with_batch_budget(1));
        let inner = Fbs::<f32, _>::new(0.7, 5, 5, 1.0, Deterministic::new(331)).on::<Metal>();
        let sums = outer
          .try_sample_map(3, |a| a[[8, 4]] + inner.sample()[[4, 4]])
          .unwrap();
        assert_eq!(sums.len(), 3);
        assert!(sums.iter().all(|x| x.is_finite()));
      });
  }

  #[test]
  fn repeated_fields_overwrite_strided_outputs_in_seed_order() {
    repeated::<f32>();
    repeated::<f64>();
  }

  #[test]
  fn the_grid_setters_rebuild_the_embedding() {
    let resized = Fbs::<f64, _>::new(0.7, 9, 5, 1.0, Deterministic::new(3))
      .with_rows(17)
      .with_cols(9);
    let fresh = Fbs::<f64, _>::new(0.7, 17, 9, 1.0, Deterministic::new(3));
    assert_eq!((resized.rows, resized.cols), (17, 9));
    assert_eq!(resized.sample(), fresh.sample());
  }
}
