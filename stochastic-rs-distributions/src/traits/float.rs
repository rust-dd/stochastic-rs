//! Foundational `RealExt`, `SimdFloatExt` and `FloatExt` traits.

use std::cmp::Ordering;
use std::fmt::Debug;
use std::iter::Sum;
use std::mem::MaybeUninit;
use std::ops::AddAssign;
use std::ops::SubAssign;

use ndarray::Array1;
use ndarray::ScalarOperand;
use num_complex::Complex;
use rand::Rng;
use stochastic_rs_core::simd_rng::SimdRngExt;

/// The scalar surface for code that only computes: no lanes or RNG, so an AAD dual can implement
/// it.
pub trait RealExt:
  num_traits::Float
  + num_traits::FromPrimitive
  + num_traits::Signed
  + num_traits::FloatConst
  + Sum
  + num_traits::Zero
  + Default
  + Debug
  + Send
  + Sync
  + ScalarOperand
  + AddAssign
  + SubAssign
  + 'static
{
  /// Converts a count or grid index to the scalar used in arithmetic.
  fn from_usize_(n: usize) -> Self;
  /// Cheap `f64 -> Self` conversion for compile-time-known constants; a
  /// plain `as`-style cast rather than the checked `FromPrimitive` route.
  fn from_f64_fast(v: f64) -> Self;
  /// Converts a single-precision constant without a checked conversion.
  #[inline(always)]
  fn from_f32_fast(v: f32) -> Self {
    Self::from_f64_fast(v as f64)
  }

  /// Half the circumference of a circle of radius one.
  fn pi() -> Self;
  /// Angle in radians of one complete turn.
  fn two_pi() -> Self;
  /// Smallest positive normal value representable by the underlying float.
  fn min_positive_val() -> Self;
  /// The gap from one to the next value: required, since num-traits' default `Float::epsilon` is
  /// `f32`'s whatever the scalar.
  fn machine_epsilon() -> Self;

  /// The larger of the two, NaN when either is NaN — `Float::max` returns the other operand
  /// instead.
  #[inline]
  fn max_or_nan(self, other: Self) -> Self {
    if self.is_nan() || other.is_nan() {
      Self::nan()
    } else {
      self.max(other)
    }
  }

  /// The smaller of the two, NaN when either is NaN.
  #[inline]
  fn min_or_nan(self, other: Self) -> Self {
    if self.is_nan() || other.is_nan() {
      Self::nan()
    } else {
      self.min(other)
    }
  }

  /// The largest of `items`, NaN if any is, `−∞` for none; the NaN flag is its own reduction, so
  /// the max still vectorises where a `max_or_nan` fold does not.
  #[inline]
  fn max_or_nan_fold<I: IntoIterator<Item = Self>>(items: I) -> Self {
    let (max, nan) = items
      .into_iter()
      .fold((Self::neg_infinity(), false), |(m, n), x| {
        (m.max(x), n | x.is_nan())
      });
    if nan { Self::nan() } else { max }
  }

  /// The smallest of `items`, NaN if any is, `+∞` for none.
  #[inline]
  fn min_or_nan_fold<I: IntoIterator<Item = Self>>(items: I) -> Self {
    let (min, nan) = items
      .into_iter()
      .fold((Self::infinity(), false), |(m, n), x| {
        (m.min(x), n | x.is_nan())
      });
    if nan { Self::nan() } else { min }
  }

  /// Ascending with NaN last whatever its sign, where `total_cmp` places a NaN by its sign bit;
  /// branch-free: an `if` chain sorts 100k samples about 4× slower.
  #[inline]
  fn nan_last(&self, other: &Self) -> Ordering {
    let (a_nan, b_nan) = (self.is_nan(), other.is_nan());
    let less = (self < other) | (!a_nan & b_nan);
    let greater = (other < self) | (a_nan & !b_nan);
    greater.cmp(&less)
  }

  /// Descending with NaN last whatever its sign.
  #[inline]
  fn nan_last_descending(&self, other: &Self) -> Ordering {
    (-*self).nan_last(&-*other)
  }
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
pub(crate) mod accelerate;

mod sealed {
  #[diagnostic::on_unimplemented(
    message = "`{Self}` cannot implement the sealed trait `SimdFloatExt`",
    note = "`f32` and `f64` are the simulation scalars; a custom scalar stops at `RealExt`"
  )]
  pub trait Sealed: Sized + crate::wishart::backend::BartlettProduct {
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    fn exp_in_place(values: &mut [Self]);

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    fn pow_in_place(values: &mut [Self], exponent: Self);

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    fn bartlett_product(
      l: &ndarray::Array2<Self>,
      a: &ndarray::Array2<Self>,
    ) -> ndarray::Array2<Self>;
  }

  #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
  impl Sealed for f32 {}

  #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
  impl Sealed for f64 {}
}

/// 8-lane SIMD surface over a [`RealExt`] scalar plus the uniform RNG fills the SIMD samplers
/// draw from; sealed, `f32` and `f64` are its only implementors.
pub trait SimdFloatExt: RealExt + sealed::Sealed {
  #[doc(hidden)]
  type Simd: Copy
    + std::ops::Mul<Output = Self::Simd>
    + std::ops::Add<Output = Self::Simd>
    + std::ops::Sub<Output = Self::Simd>
    + std::ops::Div<Output = Self::Simd>
    + std::ops::Neg<Output = Self::Simd>;

  #[doc(hidden)]
  fn splat(val: Self) -> Self::Simd;

  #[doc(hidden)]
  fn simd_from_array(arr: [Self; 8]) -> Self::Simd;

  #[doc(hidden)]
  fn simd_to_array(v: Self::Simd) -> [Self; 8];

  #[doc(hidden)]
  fn simd_ln(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_sqrt(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_cos(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_sin(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_exp(v: Self::Simd) -> Self::Simd;

  /// Lane-wise `e^v − 1`, exact where the subtraction alone would cancel.
  #[doc(hidden)]
  fn simd_exp_m1(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_tan(v: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_max(a: Self::Simd, b: Self::Simd) -> Self::Simd;

  #[doc(hidden)]
  fn simd_powf(v: Self::Simd, exp: Self) -> Self::Simd;

  /// Fills the destination with uniform draws from the supplied stream.
  fn fill_uniform<R: Rng + ?Sized>(rng: &mut R, out: &mut [Self]);

  /// Fills a batch of uniform draws with the scalar type's vectorized generator.
  fn fill_uniform_simd<R: SimdRngExt>(rng: &mut R, out: &mut [Self]);

  /// `fill_uniform_simd` into uninitialised storage; writes every element and reads none, so a
  /// caller may `assume_init`.
  #[doc(hidden)]
  fn fill_uniform_simd_uninit<R: SimdRngExt>(rng: &mut R, out: &mut [MaybeUninit<Self>]);

  /// Consumes one uniform draw from the supplied random stream.
  fn sample_uniform<R: Rng + ?Sized>(rng: &mut R) -> Self;

  /// Returns one uniform variate from the SIMD stream.
  #[inline(always)]
  fn sample_uniform_simd<R: SimdRngExt>(rng: &mut R) -> Self {
    let mut buf = [Self::zero(); 8];
    Self::fill_uniform_simd(rng, &mut buf);
    buf[0]
  }

  #[doc(hidden)]
  fn simd_from_i32x8(v: wide::i32x8) -> Self::Simd;

  #[doc(hidden)]
  const PREFERS_F32_WN: bool = false;

  /// Markov-lift factor reduction $\sum_l (w_l e_l)(H_l + J_l)$ for one path; `we` is `w_l e_l`
  /// pre-merged; panics unless the slices share one length.
  #[doc(hidden)]
  fn history_sum_fused(we: &[Self], h_state: &[Self], j_state: &[Self]) -> Self;

  /// One path's factor-state update, `omx` holding $(1 - e_l)/x_l$; panics unless the slices share
  /// one length.
  #[doc(hidden)]
  fn update_state_fused(
    h_state: &mut [Self],
    j_state: &mut [Self],
    exp_neg: &[Self],
    omx: &[Self],
    f_prev: Self,
    g_dw: Self,
  );

  /// Adds `we_l (h_row + j_row)` to every path's `history`; panics unless the slices share one
  /// length.
  #[doc(hidden)]
  fn batch_history_accumulate(we_l: Self, h_row: &[Self], j_row: &[Self], history: &mut [Self]);

  /// Factor $l$'s state update across every path; panics unless the slices share one length.
  #[doc(hidden)]
  fn batch_update_state(
    e_l: Self,
    omx_l: Self,
    h_row: &mut [Self],
    j_row: &mut [Self],
    f_prev: &[Self],
    g_dw: &[Self],
  );
}

/// The full simulation-grade float: [`RealExt`] arithmetic, [`SimdFloatExt`] lanes and the batched
/// normal / fGN scratch every sampler draws through; sealed through `SimdFloatExt`.
pub trait FloatExt: RealExt + SimdFloatExt {
  /// Writes centered Gaussian draws with unit variance into the destination.
  fn fill_standard_normal_slice(out: &mut [Self]);
  /// Writes centered Gaussian draws scaled by the supplied factor.
  #[inline]
  fn fill_standard_normal_scaled_slice(out: &mut [Self], scale: Self) {
    Self::fill_standard_normal_slice(out);
    for x in out.iter_mut() {
      *x = *x * scale;
    }
  }

  /// Loans the calling thread's complex FFT workspace for the duration of the closure.
  fn with_fgn_complex_scratch<R, F: FnOnce(&mut [Complex<Self>]) -> R>(len: usize, f: F) -> R;
  /// Allocates Gaussian draws in a one-dimensional array.
  fn normal_array(n: usize, mu: Self, sigma: Self) -> Array1<Self>;
}

#[cfg(test)]
mod tests {
  use super::RealExt;

  #[test]
  fn nan_last_puts_every_nan_last_whatever_its_sign() {
    let mut xs = [f64::NAN, 2.0, -f64::NAN, -1.0, 0.0];
    xs.sort_by(f64::nan_last);
    assert_eq!(xs[..3], [-1.0, 0.0, 2.0]);
    assert!(xs[3..].iter().all(|x| x.is_nan()));
    let mut ys = [f32::NAN, 2.0, -f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
    ys.sort_by(f32::nan_last);
    assert_eq!(ys[..3], [f32::NEG_INFINITY, 2.0, f32::INFINITY]);
    assert!(ys[3..].iter().all(|y| y.is_nan()));
  }

  #[test]
  fn nan_last_descending_puts_every_nan_last_whatever_its_sign() {
    let mut xs = [f64::NAN, 2.0, -f64::NAN, -1.0, 0.0];
    xs.sort_by(f64::nan_last_descending);
    assert_eq!(xs[..3], [2.0, 0.0, -1.0]);
    assert!(xs[3..].iter().all(|x| x.is_nan()));
  }

  #[test]
  fn nan_last_ties_the_signed_zeros_and_any_two_nans() {
    use std::cmp::Ordering;
    assert_eq!((-0.0_f64).nan_last(&0.0), Ordering::Equal);
    assert_eq!(0.0_f64.nan_last_descending(&-0.0), Ordering::Equal);
    assert_eq!(f64::NAN.nan_last(&-f64::NAN), Ordering::Equal);
    assert_eq!((-f64::NAN).nan_last_descending(&f64::NAN), Ordering::Equal);
  }

  /// Arithmetic leaves a NaN's sign unspecified (x86 sets it), so both signs must lose a minimum.
  #[test]
  fn a_nan_of_either_sign_never_wins_a_minimum_or_a_maximum() {
    for nan in [f64::NAN, -f64::NAN] {
      let xs = [nan, 3.0, f64::NEG_INFINITY, nan];
      let least = xs.iter().copied().min_by(f64::nan_last);
      assert_eq!(least, Some(f64::NEG_INFINITY));
      let greatest = xs.iter().copied().min_by(f64::nan_last_descending);
      assert_eq!(greatest, Some(3.0));
    }
  }

  #[test]
  fn max_and_min_or_nan_folds() {
    assert_eq!(f64::max_or_nan_fold([1.0, 3.0, 2.0]), 3.0);
    assert_eq!(f64::min_or_nan_fold([1.0, 3.0, 2.0]), 1.0);
    assert_eq!(f64::max_or_nan_fold(std::iter::empty()), f64::NEG_INFINITY);
    assert_eq!(f64::min_or_nan_fold(std::iter::empty()), f64::INFINITY);
    assert!(f64::max_or_nan_fold([1.0, f64::NAN, 2.0]).is_nan());
    assert!(f32::min_or_nan_fold([1.0_f32, f32::NAN]).is_nan());
    assert_eq!(f64::max_or_nan_fold([f64::NEG_INFINITY, -1.0]), -1.0);
    assert_eq!(f64::min_or_nan_fold([f64::INFINITY, 1.0]), 1.0);
    let xs = (0..1_000).map(|i| (i as f64).sin()).collect::<Vec<_>>();
    assert_eq!(
      f64::max_or_nan_fold(xs.iter().copied()),
      xs.iter().copied().fold(f64::NEG_INFINITY, f64::max_or_nan)
    );
  }

  #[test]
  fn a_nan_wins_at_every_position_of_every_short_slice() {
    for n in 1..=33_usize {
      let xs = (0..n)
        .map(|i| ((i * 7) % 11) as f64 - 5.0)
        .collect::<Vec<_>>();
      assert_eq!(
        f64::max_or_nan_fold(xs.iter().copied()),
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
      );
      assert_eq!(
        f64::min_or_nan_fold(xs.iter().copied()),
        xs.iter().copied().fold(f64::INFINITY, f64::min)
      );
      for at in 0..n {
        let mut with_nan = xs.clone();
        with_nan[at] = f64::NAN;
        assert!(f64::max_or_nan_fold(with_nan.iter().copied()).is_nan());
        assert!(f64::min_or_nan_fold(with_nan.iter().copied()).is_nan());
      }
    }
  }
}
