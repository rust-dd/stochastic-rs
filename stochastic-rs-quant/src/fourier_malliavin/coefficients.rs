//! Core Fourier coefficient computation for the Fourier-Malliavin volatility method.
//!
//! Reference: Sanfelici & Toscano (2024), arXiv:2402.00172, §2

use ndarray::Array1;
use ndarray::ArrayView1;
use ndrustfft::FftHandler;
use ndrustfft::ndfft;
use num_complex::Complex;

use crate::traits::RealExt;

/// Discrete Fourier coefficients of the price increments on an irregular grid, frequency `k` at
/// index `k + max_freq` of the `2·max_freq + 1` returned:
///
/// $$c_k(dx_n) = \frac{1}{T}\sum_{l=0}^{n-1} e^{-i\frac{2\pi}{T}k\\,t_l}\\,\delta_l(x)$$
pub fn fourier_coefficients_dx<T: RealExt>(
  prices: &[T],
  times: &[T],
  period: T,
  max_freq: usize,
) -> Array1<Complex<T>> {
  assert_eq!(
    prices.len(),
    times.len(),
    "prices and times must have the same length"
  );
  assert!(prices.len() >= 2, "need at least 2 price observations");
  let n = prices.len() - 1;
  assert!(max_freq < n, "max_freq must be smaller than n");

  let const_ = T::from_f64_fast(std::f64::consts::TAU) / period;
  let inv_t = T::one() / period;

  let r = Array1::<T>::from_iter((0..n).map(|l| prices[l + 1] - prices[l]));
  let neg_phases = Array1::<T>::from_iter((0..n).map(|l| -const_ * times[l]));
  let mut c_pos = Array1::<Complex<T>>::zeros(max_freq);
  for k in 1..=max_freq {
    let k_t = T::from_usize_(k);
    let mut re = T::zero();
    let mut im = T::zero();
    for l in 0..n {
      let phase = k_t * neg_phases[l];
      re += phase.cos() * r[l];
      im += phase.sin() * r[l];
    }
    c_pos[k - 1] = Complex::new(re, im);
  }

  let c_0 = r.sum();
  let total = 2 * max_freq + 1;
  let mut coeffs = Array1::<Complex<T>>::zeros(total);

  for k in 1..=max_freq {
    coeffs[max_freq - k] = c_pos[k - 1].conj() * inv_t;
    coeffs[max_freq + k] = c_pos[k - 1] * inv_t;
  }
  coeffs[max_freq] = Complex::new(c_0 * inv_t, T::zero());

  coeffs
}

/// FFT-accelerated Fourier coefficients for **uniformly spaced** observations.
///
/// Assumes `t_l = l · T / n`. Runs in O(n log n) instead of O(n · max_freq).
pub fn fourier_coefficients_dx_uniform<T: RealExt>(
  prices: &[T],
  period: T,
  max_freq: usize,
) -> Array1<Complex<T>> {
  assert!(prices.len() >= 2, "need at least 2 price observations");
  let n = prices.len() - 1;
  assert!(max_freq < n, "max_freq must be smaller than n");

  let inv_t = T::one() / period;

  let mut input = Array1::<Complex<T>>::zeros(n);
  for l in 0..n {
    input[l] = Complex::new(prices[l + 1] - prices[l], T::zero());
  }

  let mut fft_out = Array1::<Complex<T>>::zeros(n);
  let handler = FftHandler::<T>::new(n);
  ndfft(&input, &mut fft_out, &handler, 0);

  let total = 2 * max_freq + 1;
  let mut coeffs = Array1::<Complex<T>>::zeros(total);

  coeffs[max_freq] = fft_out[0] * inv_t;

  for k in 1..=max_freq {
    coeffs[max_freq + k] = fft_out[k] * inv_t;
    coeffs[max_freq - k] = fft_out[k].conj() * inv_t;
  }

  coeffs
}

/// Volatility or covariance coefficients for `k = −m_freq..=m_freq` by convolution (the same array
/// twice for a variance); `dx_a` needs `max_freq ≥ n_freq`, `dx_b` `max_freq ≥ n_freq + m_freq`:
///
/// $$c\_k(\Sigma^{ij}\_{n,N})=\frac{T}{2N+1}\sum\_{|s|\le N}c\_s(dx^i)\\,c\_{k-s}(dx^j)$$
pub fn convolution_coefficients<T: RealExt>(
  dx_a: ArrayView1<Complex<T>>,
  dx_b: ArrayView1<Complex<T>>,
  period: T,
  n_freq: usize,
  m_freq: usize,
) -> Array1<Complex<T>> {
  assert!(!dx_a.is_empty(), "dx_a must not be empty");
  assert!(!dx_b.is_empty(), "dx_b must not be empty");
  assert!(dx_a.len() % 2 == 1, "dx_a must have odd length");
  assert!(dx_b.len() % 2 == 1, "dx_b must have odd length");
  let required = n_freq
    .checked_add(m_freq)
    .expect("n_freq + m_freq must not overflow");
  let center_a = (dx_a.len() - 1) / 2;
  let center_b = (dx_b.len() - 1) / 2;
  assert!(
    center_a >= n_freq,
    "dx_a must store frequencies through n_freq"
  );
  assert!(
    center_b >= required,
    "dx_b must store frequencies through n_freq + m_freq"
  );

  let total_out = 2 * m_freq + 1;
  let mut result = Array1::<Complex<T>>::zeros(total_out);
  let scale = period / T::from_usize_(2 * n_freq + 1);

  let a = dx_a.slice(ndarray::s![center_a - n_freq..=center_a + n_freq]);
  let b = dx_b.slice(ndarray::s![center_b - required..=center_b + required]);
  if let (Some(a), Some(b)) = (a.as_slice(), b.as_slice()) {
    for (out, window) in result.iter_mut().zip(b.windows(a.len())) {
      let mut sum = Complex::<T>::new(T::zero(), T::zero());
      for (&x, &y) in a.iter().zip(window.iter().rev()) {
        sum = sum + x * y;
      }
      *out = sum * scale;
    }
  } else {
    for (j, out) in result.iter_mut().enumerate() {
      let mut sum = Complex::<T>::new(T::zero(), T::zero());
      for (i, &x) in a.iter().enumerate() {
        sum = sum + x * b[j + 2 * n_freq - i];
      }
      *out = sum * scale;
    }
  }

  result
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn irregular_cross_covariance_matches_a_padded_fft_and_strided_views() {
    use ndarray::s;
    use ndrustfft::ndfft_inplace;
    use ndrustfft::ndifft_inplace;

    let a = fourier_coefficients_dx(&[1., 2., 4., 3., 1.], &[0., 0.1, 0.3, 0.7, 1.], 1., 2);
    let b = fourier_coefficients_dx(
      &[3., 1., 2., 0., 5., 4.],
      &[0., 0.2, 0.4, 0.5, 0.8, 1.],
      1.,
      4,
    );
    let direct = convolution_coefficients(a.view(), b.view(), 1., 2, 2);
    let mut strided = Array1::zeros(2 * b.len());
    strided.slice_mut(s![..;2]).assign(&b);
    assert_eq!(
      direct,
      convolution_coefficients(a.view(), strided.slice(s![..;2]), 1., 2, 2)
    );

    let len = (a.len() + b.len() - 1).next_power_of_two();
    let plan = FftHandler::<f64>::new(len);
    let transform = |input: &Array1<Complex<f64>>| {
      let mut padded = Array1::zeros(len);
      padded.slice_mut(s![..input.len()]).assign(input);
      ndfft_inplace(&mut padded, &plan, 0);
      padded
    };
    let mut product = transform(&a) * transform(&b);
    ndifft_inplace(&mut product, &plan, 0);
    for (i, &value) in direct.iter().enumerate() {
      assert!((value - product[i + 4] / 5.0).norm() < 1e-12);
      assert!((value - direct[4 - i].conj()).norm() < 1e-12);
    }
  }

  #[test]
  #[should_panic(expected = "need at least 2 price observations")]
  fn irregular_coefficients_reject_empty_input_before_subtracting_lengths() {
    let _ = fourier_coefficients_dx::<f64>(&[], &[], 1.0, 0);
  }

  #[test]
  #[should_panic(expected = "need at least 2 price observations")]
  fn uniform_coefficients_reject_empty_input_before_subtracting_lengths() {
    let _ = fourier_coefficients_dx_uniform::<f64>(&[], 1.0, 0);
  }

  #[test]
  #[should_panic(expected = "dx_a must not be empty")]
  fn convolution_rejects_empty_input_before_computing_centers() {
    let empty = Array1::<Complex<f64>>::zeros(0);
    let _ = convolution_coefficients(empty.view(), empty.view(), 1.0, 1, 1);
  }
}
