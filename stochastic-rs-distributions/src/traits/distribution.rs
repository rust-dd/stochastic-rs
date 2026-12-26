//! Characteristic-function / pdf / cdf / moments interface and the sealed sampling traits.

use std::fmt::Debug;
use std::mem::MaybeUninit;

use ndarray::Array1;
use ndarray::Array2;
use num_complex::Complex64;
use num_traits::Zero;
use rand::Rng;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_core::simd_rng::SimdRngExt;
use stochastic_rs_core::simd_rng::as_uninit_mut;

use crate::seeded::Seeded;
use crate::seeded::worker_count;

/// A law's closed forms: `None` without one, never a silent 0; `Some(NaN)` for a quantity that does
/// not exist or an argument outside its domain; a divergent mgf is `Some(+∞)`; excess kurtosis.
pub trait DistributionExt {
  /// Fourier transform of the law, when the implementation provides it.
  fn characteristic_function(&self, _t: f64) -> Option<Complex64> {
    None
  }

  /// Density at the query point, or mass for a discrete law.
  fn pdf(&self, _x: f64) -> Option<f64> {
    None
  }

  /// Probability of a draw at or below the query point.
  fn cdf(&self, _x: f64) -> Option<f64> {
    None
  }

  /// Generalized inverse of the cumulative distribution for probability p.
  fn quantile(&self, _p: f64) -> Option<f64> {
    None
  }

  /// First raw moment when provided by the law.
  fn mean(&self) -> Option<f64> {
    None
  }

  /// Central quantile corresponding to probability one half.
  fn median(&self) -> Option<f64> {
    None
  }

  /// A maximizer of the density or mass function, when available.
  fn mode(&self) -> Option<f64> {
    None
  }

  /// Second central moment when provided by the law.
  fn variance(&self) -> Option<f64> {
    None
  }

  /// Third standardized central moment.
  fn skewness(&self) -> Option<f64> {
    None
  }

  /// Fourth-moment measure in the convention of the implementing law.
  fn kurtosis(&self) -> Option<f64> {
    None
  }

  /// Entropy in natural logarithm units when available.
  fn entropy(&self) -> Option<f64> {
    None
  }

  /// Expected exponential of the argument times a draw, where defined.
  fn moment_generating_function(&self, _t: f64) -> Option<f64> {
    None
  }
}

mod sealed {
  pub trait Sealed {}
}

pub(crate) use sealed::Sealed;

/// A law whose parameters are plain data and whose stream state lives in [`Seeded`]; sealed to this
/// crate.
pub trait SimdDistribution: Sealed + Clone + Send + Sync + 'static {
  #[doc(hidden)]
  type State<R: SimdRngExt>: Send + Sync + Clone + Debug;

  /// Draws the sub-streams in the law's fixed order; returns the fork basis.
  #[doc(hidden)]
  fn init<R: SimdRngExt, S: SeedExt>(&self, seed: &S) -> (Self::State<R>, u64);

  /// Binds the law to one seeded [`SimdRng`] stream.
  fn seeded<S: SeedExt>(self, seed: &S) -> Seeded<Self, SimdRng> {
    Seeded::new(self, seed)
  }
}

/// A law with a bulk SIMD kernel and a buffered single draw; sealed, the kernels are the crate's
/// own.
pub trait SimdKernel: SimdDistribution {
  /// One draw: the scalar of a univariate law, `Complex<T>` for `ComplexDistribution`.
  type Item: Copy + Zero + Send + Sync + 'static;

  /// Writes every element of `out` exactly once and reads none, so the callers may `assume_init`.
  #[doc(hidden)]
  fn fill<R: SimdRngExt>(&self, state: &mut Self::State<R>, out: &mut [MaybeUninit<Self::Item>]);

  #[doc(hidden)]
  fn next<R: SimdRngExt>(&self, state: &mut Self::State<R>) -> Self::Item;

  /// Bulk SIMD fill driven by any rng: one `u64` from `rng` seeds a private stream.
  fn fill_with<G: Rng + ?Sized>(&self, rng: &mut G, out: &mut [Self::Item]) {
    let (mut state, _) = self.init::<SimdRng, _>(&Deterministic::new(rng.next_u64()));
    // SAFETY: by `fill`'s contract it writes every element of `out`.
    self.fill(&mut state, unsafe { as_uninit_mut(out) });
  }
}

/// Bulk sampling API of a [`Seeded`] stream; sealed, only `Seeded` implements it.
pub trait DistributionSampler<T: Copy + Zero + Send>: Sealed {
  /// Fills `out` from the stream's engine in bulk, past the single-draw buffer that `sample` pops.
  #[inline]
  fn fill_slice(&mut self, out: &mut [T]) {
    // SAFETY: by `fill_uninit`'s contract it writes every element of `out`.
    self.fill_uninit(unsafe { as_uninit_mut(out) });
  }

  /// `fill_slice` into uninitialised storage; writes every element and reads none, so a caller may
  /// `assume_init`.
  #[doc(hidden)]
  fn fill_uninit(&mut self, out: &mut [MaybeUninit<T>]);

  /// An independent child stream for worker `stream_idx`; advances this stream's fork basis.
  fn fork(&mut self, stream_idx: u64) -> Self
  where
    Self: Sized;

  /// `n` draws in a new array: the values `fill_slice` gives an `n`-slice.
  fn sample_n(&mut self, n: usize) -> Array1<T> {
    let mut out = Array1::<T>::uninit(n);
    self.fill_uninit(out.as_slice_mut().expect("sample_n output is contiguous"));
    // SAFETY: by `fill_uninit`'s contract it wrote every element.
    unsafe { out.assume_init() }
  }

  /// Fills an `m × n` matrix, in parallel above 16Ki values over streams forked on this thread:
  /// the output depends on the seed, `(m, n)` and the call count alone, never on the pool size.
  fn sample_matrix(&mut self, m: usize, n: usize) -> Array2<T>
  where
    Self: Sized + Send,
  {
    if m == 0 || n == 0 {
      return Array2::<T>::zeros((m, n));
    }
    let workers = worker_count(m.saturating_mul(n));
    let mut out = Array2::<T>::uninit((m, n));
    let flat = out
      .as_slice_mut()
      .expect("sample_matrix output is contiguous");
    if workers == 1 {
      self.fill_uninit(flat);
    } else {
      let chunk_len = flat.len().div_ceil(workers);
      let forked = (0..workers)
        .map(|idx| self.fork(idx as u64))
        .collect::<Vec<_>>();
      rayon::scope(move |scope| {
        for (mut worker, chunk) in forked.into_iter().zip(flat.chunks_mut(chunk_len)) {
          scope.spawn(move |_| worker.fill_uninit(chunk));
        }
      });
    }
    // SAFETY: by `fill_uninit`'s contract every chunk is written, and the chunks partition `out`.
    unsafe { out.assume_init() }
  }
}
