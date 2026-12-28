//! `PathSampler` — reusable per-thread sampling state.

use stochastic_rs_distributions::traits::FloatExt;

use crate::device::DeviceError;

/// Mutable sampling state behind `ProcessExt::sample*`: the streams, scales and scratch one path
/// draws from; `sample_into` refills a caller buffer.
#[doc(hidden)]
pub trait PathSampler<T: FloatExt>: Send + crate::traits::Sealed {
  type Output: Send;

  /// Overwrites `out` with a fresh realisation.
  fn sample_into(&mut self, out: &mut Self::Output);

  /// Fallible refill. Samplers that draw on a device override both fallible operations.
  fn try_sample_into(&mut self, out: &mut Self::Output) -> Result<(), DeviceError> {
    self.sample_into(out);
    Ok(())
  }

  /// One-shot sample: allocates the output and fills it.
  fn sample(&mut self) -> Self::Output;

  /// [`sample`](Self::sample) that returns a device failure as a [`DeviceError`]; a sampler that
  /// never reaches a device keeps this default, which cannot fail.
  fn try_sample(&mut self) -> Result<Self::Output, DeviceError> {
    Ok(self.sample())
  }
}
