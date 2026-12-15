//! Contiguous operations used by path samplers and Monte Carlo estimators.

use crate::traits::FloatExt;

/// Updating a whole time series at once lets LLVM vectorise across independent draws.
#[inline]
pub(crate) fn axpy<T: FloatExt>(a: T, x: &[T], y: &mut [T]) {
  assert_eq!(x.len(), y.len());
  for (yi, &xi) in y.iter_mut().zip(x) {
    *yi += a * xi;
  }
}

/// Reduce the eight accumulators in the same order as ndarray's contiguous sum.
#[inline]
fn finish<T: FloatExt>(lanes: T::Simd, tail: impl Iterator<Item = T>) -> T {
  let v = T::simd_to_array(lanes);
  let mut total = T::zero();
  for i in 0..4 {
    total += v[i] + v[i + 4];
  }
  tail.fold(total, |s, x| s + x)
}

#[inline]
pub(crate) fn sum<T: FloatExt>(x: &[T]) -> T {
  let (chunks, tail) = x.as_chunks::<8>();
  let mut acc = T::splat(T::zero());
  for &chunk in chunks {
    acc = acc + T::simd_from_array(chunk);
  }
  finish::<T>(acc, tail.iter().copied())
}

#[inline]
pub(crate) fn dot<T: FloatExt>(x: &[T], y: &[T]) -> T {
  assert_eq!(x.len(), y.len());
  let (xs, xt) = x.as_chunks::<8>();
  let (ys, yt) = y.as_chunks::<8>();
  let mut acc = T::splat(T::zero());
  for (&a, &b) in xs.iter().zip(ys) {
    acc = acc + T::simd_from_array(a) * T::simd_from_array(b);
  }
  finish::<T>(acc, xt.iter().zip(yt).map(|(&a, &b)| a * b))
}

#[inline]
pub(crate) fn sum_sq<T: FloatExt>(x: &[T]) -> T {
  dot(x, x)
}

/// Return the dot product of the shifted draw with its shift, keeping the lane order of `dot`.
#[inline]
pub(crate) fn shift_dot<T: FloatExt>(values: &mut [T], shift: &[T]) -> T {
  assert_eq!(values.len(), shift.len());
  let (xs, xt) = values.as_chunks_mut::<8>();
  let (ys, yt) = shift.as_chunks::<8>();
  let mut acc = T::splat(T::zero());
  for (x, &y) in xs.iter_mut().zip(ys) {
    let delta = T::simd_from_array(y);
    let shifted = T::simd_from_array(*x) + delta;
    *x = T::simd_to_array(shifted);
    acc = acc + shifted * delta;
  }
  finish::<T>(
    acc,
    xt.iter_mut().zip(yt).map(|(x, &y)| {
      *x += y;
      *x * y
    }),
  )
}

#[cfg(test)]
mod tests {
  use ndarray::ArrayView1;

  use super::*;

  fn check<T: FloatExt>() {
    for n in 0..=65 {
      let a = std::array::from_fn::<_, 65, _>(|i| T::from_f64_fast(i as f64 / 7.0 - 4.0));
      let x = &a[..n];
      let y = &a[65 - n..];
      assert_eq!(sum(x), ArrayView1::from(x).sum());
      let reference = x.iter().zip(y).map(|(&v, &w)| v * w).sum::<T>();
      let scale = x.iter().zip(y).map(|(&v, &w)| (v * w).abs()).sum::<T>();
      assert!((dot(x, y) - reference).abs() <= T::from_usize_(n) * T::machine_epsilon() * scale);
      assert_eq!(sum_sq(x), dot(x, x));
      let mut reference = a;
      axpy(T::one(), y, &mut reference[..n]);
      let mut shifted = a;
      let actual = shift_dot(&mut shifted[..n], y);
      assert_eq!(shifted, reference);
      assert_eq!(
        actual.to_f64().unwrap().to_bits(),
        dot(&reference[..n], y).to_f64().unwrap().to_bits()
      );
      let mut dst = a;
      axpy(T::from_f64_fast(-0.25), x, &mut dst[..n]);
      for i in 0..n {
        assert_eq!(dst[i], x[i] - T::from_f64_fast(0.25) * x[i]);
      }
    }
    let mut x = [T::one(); 17];
    for i in [0, 7, 8, 16] {
      x[i] = T::nan();
      assert!(sum(&x).is_nan() && sum_sq(&x).is_nan());
      x[i] = T::one();
    }
  }

  #[test]
  fn reductions_and_updates_cover_both_widths_and_tails() {
    check::<f32>();
    check::<f64>();
  }
}
