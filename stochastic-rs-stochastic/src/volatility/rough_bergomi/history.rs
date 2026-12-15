//! Bennedsen, Lunde & Pakkanen, Hybrid scheme for Brownian semistationary processes
//! (arXiv:1507.03004). The history beyond the exact last interval is a linear convolution.

use std::fmt;

use ndarray::Array1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft_inplace;
use ndrustfft::ndifft_inplace;
use num_complex::Complex;

use crate::traits::FloatExt;

pub(super) enum History<T: FloatExt> {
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
  pub(super) fn new(weights: Array1<T>, fft: bool) -> Self {
    if !fft || weights.len() <= 2 {
      return Self::Direct(weights);
    }
    // Lag two is coefficient zero. Pad both length-m inputs to avoid circular wraparound.
    let m = weights.len() - 2;
    let size = (2 * m - 1).next_power_of_two();
    let plan = FftHandler::new(size);
    let mut spectrum = Array1::<Complex<T>>::zeros(size);
    for (out, &weight) in spectrum.iter_mut().zip(weights.iter().skip(2)) {
      out.re = weight;
    }
    ndfft_inplace(&mut spectrum, &plan, 0);
    Self::Fft { plan, spectrum }
  }

  /// Each entry of `driver[1..]` already holds its exact last-interval integral.
  pub(super) fn add(&self, driver: &mut [T], z: &[T], work: &mut Option<Array1<Complex<T>>>) {
    match self {
      Self::Direct(weights) => {
        // Vectorise across dates while preserving the original lag order within each sum.
        for (lag, &weight) in weights.iter().enumerate().skip(2) {
          for (x, &dz) in driver[lag..].iter_mut().zip(z) {
            *x += weight * dz;
          }
        }
      }
      Self::Fft { plan, spectrum } => {
        let signal = work.get_or_insert_with(|| Array1::zeros(spectrum.len()));
        let history = &mut driver[2..];
        let (input, pad) = signal.as_slice_mut().unwrap().split_at_mut(history.len());
        for (out, &dz) in input.iter_mut().zip(z) {
          *out = Complex::new(dz, T::zero());
        }
        pad.fill(Complex::default());
        ndfft_inplace(signal, plan, 0);
        for (value, &weight) in signal.iter_mut().zip(spectrum) {
          *value = *value * weight;
        }
        ndifft_inplace(signal, plan, 0);
        for (x, value) in history.iter_mut().zip(signal.iter()) {
          *x += value.re;
        }
      }
    }
  }
}
