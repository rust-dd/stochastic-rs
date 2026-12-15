//! Bennedsen, Lunde & Pakkanen, Hybrid scheme for Brownian semistationary processes
//! (arXiv:1507.03004). Zero-padded causal convolution for fractional histories.

use std::fmt;

use ndarray::Array1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft_inplace;
use ndrustfft::ndifft_inplace;
use num_complex::Complex;

use crate::traits::FloatExt;

pub(crate) enum History<T: FloatExt> {
  Direct(Array1<T>),
  Fft {
    plan: FftHandler<T>,
    spectrum: Array1<Complex<T>>,
  },
}

impl<T: FloatExt> fmt::Debug for History<T> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Direct(weights) => f.debug_tuple("Direct").field(&weights.len()).finish(),
      Self::Fft { spectrum, .. } => f.debug_tuple("Fft").field(&spectrum.len()).finish(),
    }
  }
}

impl<T: FloatExt> History<T> {
  pub(crate) fn new(weights: Array1<T>, fft: bool) -> Self {
    if !fft || weights.is_empty() {
      return Self::Direct(weights);
    }
    // Pad both length-m inputs to avoid circular wraparound.
    let m = weights.len();
    let size = (2 * m - 1).next_power_of_two();
    let plan = FftHandler::new(size);
    let mut spectrum = Array1::<Complex<T>>::zeros(size);
    for (out, &weight) in spectrum.iter_mut().zip(weights.iter()) {
      out.re = weight;
    }
    ndfft_inplace(&mut spectrum, &plan, 0);
    Self::Fft { plan, spectrum }
  }

  /// Add the causal prefix of `weights * z` to an equally long output.
  pub(crate) fn add(&self, driver: &mut [T], z: &[T], work: &mut Option<Array1<Complex<T>>>) {
    debug_assert_eq!(driver.len(), z.len());
    match self {
      Self::Direct(weights) => {
        // Vectorise across dates while preserving the original lag order within each sum.
        for (lag, &weight) in weights.iter().take(driver.len()).enumerate() {
          for (x, &dz) in driver[lag..].iter_mut().zip(z) {
            *x += weight * dz;
          }
        }
      }
      Self::Fft { plan, spectrum } => {
        let signal = work.get_or_insert_with(|| Array1::zeros(spectrum.len()));
        let (input, pad) = signal.as_slice_mut().unwrap().split_at_mut(driver.len());
        for (out, &dz) in input.iter_mut().zip(z) {
          *out = Complex::new(dz, T::zero());
        }
        pad.fill(Complex::default());
        ndfft_inplace(signal, plan, 0);
        for (value, &weight) in signal.iter_mut().zip(spectrum) {
          *value = *value * weight;
        }
        ndifft_inplace(signal, plan, 0);
        for (x, value) in driver.iter_mut().zip(signal.iter()) {
          *x += value.re;
        }
      }
    }
  }
}
