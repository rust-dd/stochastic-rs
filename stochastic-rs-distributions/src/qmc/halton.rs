//! Halton sequence: van der Corput sequences in successive prime bases.
//!
//! $$
//! x_n^{(j)} = \sum_{k=0}^{\infty} d_k(n)\\,p_j^{-(k+1)},\quad
//! n = \sum_{k=0}^{\infty} d_k(n)\\,p_j^k
//! $$
//!
//! Reference: Halton (1964), DOI: 10.1007/BF01386213

use ndarray::Array2;

use crate::traits::FloatExt;

const PRIMES: [usize; 40] = [
  2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
];

/// Van der Corput radical-inverse function in the given base.
fn van_der_corput(mut index: usize, base: usize) -> f64 {
  let mut result = 0.0;
  let mut f = 1.0 / base as f64;
  while index > 0 {
    result += (index % base) as f64 * f;
    index /= base;
    f /= base as f64;
  }
  result
}

/// Halton low-discrepancy sequence generator.
#[derive(Debug, Clone)]
pub struct HaltonSeq {
  n_dims: usize,
}

impl HaltonSeq {
  /// Halton generator for `n_dims` dimensions; panics unless `0 < n_dims <= 40`.
  pub fn new(n_dims: usize) -> Self {
    assert!(
      n_dims > 0 && n_dims <= PRIMES.len(),
      "n_dims must satisfy `0 < n_dims <= {}`, got n_dims = {n_dims}",
      PRIMES.len()
    );
    Self { n_dims }
  }

  /// `n_points` Halton points in `[0, 1)^d` as an `(n_points, n_dims)` array, from index 1 (the
  /// origin skipped).
  pub fn sample<T: FloatExt>(&self, n_points: usize) -> Array2<T> {
    let mut out = Array2::<T>::zeros((n_points, self.n_dims));
    self.fill_from(0, out.as_slice_mut().expect("contiguous output"));
    out
  }

  /// Fill whole row-major points after skipping `offset` points of [`Self::sample`].
  /// Panics on partial rows or index overflow. Offset zero starts at index one.
  pub fn fill_from<T: FloatExt>(&self, offset: usize, out: &mut [T]) {
    super::check_block(offset, out.len(), self.n_dims);
    for (i, row) in out.chunks_exact_mut(self.n_dims).enumerate() {
      let index = offset + i + 1;
      // Bit reversal is exact through 53 digits. Beyond that, preserve digit-by-digit rounding.
      row[0] = super::half_open(T::from_f64_fast(if (index as u64) <= 1u64 << 53 {
        (index as u64).reverse_bits() as f64 * 2.0f64.powi(-64)
      } else {
        van_der_corput(index, 2)
      }));
      for (value, &base) in row[1..].iter_mut().zip(&PRIMES[1..]) {
        *value = super::half_open(T::from_f64_fast(van_der_corput(index, base)));
      }
    }
  }

  /// Number of coordinates returned for each point of the sequence.
  pub fn n_dims(&self) -> usize {
    self.n_dims
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn halton_dim1_is_van_der_corput_base2() {
    let seq = HaltonSeq::new(1);
    let pts: Array2<f64> = seq.sample(4);
    let expected = [0.5, 0.25, 0.75, 0.125];
    for (i, &e) in expected.iter().enumerate() {
      assert!(
        (pts[[i, 0]] - e).abs() < 1e-12,
        "point {i}: got {}, expected {e}",
        pts[[i, 0]]
      );
    }
  }

  #[test]
  fn halton_points_in_unit_cube() {
    let seq = HaltonSeq::new(5);
    let pts: Array2<f64> = seq.sample(1000);
    for i in 0..1000 {
      for j in 0..5 {
        assert!(pts[[i, j]] > 0.0 && pts[[i, j]] < 1.0);
      }
    }
  }

  #[test]
  fn accepts_the_whole_primes_table() {
    let pts = HaltonSeq::new(40).sample::<f64>(1);
    assert_eq!(pts.dim(), (1, 40));
    assert_eq!(pts[[0, 39]], 1.0 / 173.0);
  }

  /// Golden bits of the last column: the prime table and the radical inverse are part of the
  /// replayable stream.
  #[test]
  fn the_base_173_column_is_pinned_bit_for_bit() {
    let pts = HaltonSeq::new(40).sample::<f64>(3);
    let got = (0..3)
      .map(|i| format!("{:016x}", pts[[i, 39]].to_bits()))
      .collect::<Vec<_>>();
    assert_eq!(
      got,
      ["3f77ad2208e0ecc3", "3f87ad2208e0ecc3", "3f91c1d986a8b192"]
    );
  }

  #[test]
  #[should_panic(expected = "n_dims must satisfy `0 < n_dims <= 40`, got n_dims = 41")]
  fn rejects_dimensions_beyond_the_primes_table() {
    let _ = HaltonSeq::new(41);
  }

  #[test]
  #[should_panic(expected = "n_dims must satisfy `0 < n_dims <= 40`, got n_dims = 0")]
  fn rejects_zero_dimensions() {
    let _ = HaltonSeq::new(0);
  }
}
