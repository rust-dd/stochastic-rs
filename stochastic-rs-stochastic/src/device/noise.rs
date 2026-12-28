//! Shared noise inputs and Philox counters for device samplers.

// The packaged Metal kernels include this exact source path in their build inputs.
#[path = "../euler/philox.rs"]
pub mod philox;

#[cfg(any(feature = "cuda", test))]
mod language;

#[cfg(any(feature = "cuda", test))]
mod draws;

#[cfg(any(feature = "cuda", test))]
pub(crate) use draws::philox_prelude;
#[cfg(any(feature = "cuda", test))]
pub(crate) use language::Language;
#[cfg(any(feature = "cuda", test))]
pub(crate) use language::cuda_language;
#[cfg(any(feature = "cuda", test))]
pub(crate) use language::substitute;

/// What a device needs to run the fGN pipeline for a process with fractional increments: the
/// precomputed circulant eigenvalues and the grid they were built for.
#[doc(hidden)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FgnSpec<'a, T> {
  /// Square roots of the circulant embedding's eigenvalues.
  pub sqrt_eigenvalues: &'a [T],
  /// The padded grid the eigenvalues belong to.
  pub n: usize,
  /// How many leading samples the pipeline drops.
  pub offset: usize,
  /// The Hurst exponent.
  pub hurst: f64,
  /// The horizon the increments are scaled to.
  pub t: f64,
  /// How many independent fGN streams the noise components read: one feeds `noise[0]`, a second
  /// `noise[1]`. A correlated pair shares one embedding, drawn as `streams * m` paths in one call.
  pub streams: usize,
}
