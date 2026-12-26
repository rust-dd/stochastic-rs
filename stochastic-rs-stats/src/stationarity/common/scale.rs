//! A series at unit scale and centred, and the refusal of a constant's rounding or an exact fit.

use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;

use super::ROUNDING_MARGIN;
use crate::StatsError;
use crate::input::as_slice_or_copy;
use crate::input::checked_peak;
use crate::input::reject_constant;
use crate::input::validate;
use crate::traits::FloatExt;
use crate::traits::RealExt;

/// An exact fit leaves a residual mean square near `ε² ≈ 5e-32` of the series' own variance; one
/// below this fraction is refused, as is a series whose variance an explosive tail dominates.
const EXACT_FIT: f64 = 1e-24;

/// `y` less its mean, twice: the second pass takes off the rounding of the first's mean, as large
/// as the variation itself where the level dwarfs it; scale `y` first, the sum overflows.
pub(crate) fn centred<T: RealExt>(y: &[T]) -> Vec<T> {
  centre_owned(y.to_vec())
}

fn centre_owned<T: RealExt>(mut deviations: Vec<T>) -> Vec<T> {
  for _ in 0..2 {
    let mean = deviations.iter().copied().sum::<T>() / T::from_usize_(deviations.len());
    deviations.iter_mut().for_each(|v| *v -= mean);
  }
  deviations
}

/// `2^k` for a `k` whose power is a normal double.
fn two_to(k: i32) -> f64 {
  f64::from_bits(((1023 + k) as u64) << 52)
}

/// The `k` whose `2^k` is nearest `size` in ratio, from its binary exponent and mantissa: a rounded
/// `log2` reads the exponent into the answer beside `√2`. 0 unless `size` is positive and finite.
fn nearest_power_of_two(size: f64) -> i32 {
  if !(size > 0.0 && size.is_finite()) {
    return 0;
  }
  let (normal, shift) = if size < f64::MIN_POSITIVE {
    (size * two_to(54), -54)
  } else {
    (size, 0)
  };
  let bits = normal.to_bits();
  let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023 + shift;
  let mantissa = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
  exponent + i32::from(mantissa >= std::f64::consts::SQRT_2)
}

/// The power of two nearest the inverse of the largest magnitude in `y`, held inside `T`'s range.
fn unit_scale<T: RealExt>(y: &[T]) -> T {
  scale_for_peak(T::max_or_nan_fold(y.iter().map(|v| v.abs())))
}

fn scale_for_peak<T: RealExt>(size: T) -> T {
  let range = nearest_power_of_two(T::max_value().to_f64().unwrap()) - 2;
  let k = nearest_power_of_two(size.to_f64().unwrap()).clamp(-range, range);
  T::from_f64_fast(two_to(-k))
}

/// `y` times its [`unit_scale`], and that scale: exact, it leaves a scale-free statistic as it is
/// and puts it on the scale of the trend terms beside it.
pub(crate) fn unit_scaled<T: RealExt>(mut y: Vec<T>) -> (Vec<T>, T) {
  let unit = unit_scale(&y);
  for v in &mut y {
    *v = *v * unit;
  }
  (y, unit)
}

/// Each column of `x` times its own [`unit_scale`], and those scales.
pub(crate) fn columns_unit_scaled(x: ArrayView2<f64>) -> (Array2<f64>, Vec<f64>) {
  let mut scaled = x.to_owned();
  let scale = |mut column: ndarray::ArrayViewMut1<f64>| {
    let unit = unit_scale(&column.to_vec());
    column.mapv_inplace(|v| v * unit);
    unit
  };
  let units = scaled.columns_mut().into_iter().map(scale).collect();
  (scaled, units)
}

/// `v` over `unit^power`, a value read off data times `unit` in the data's own units; `Numerical`
/// where it leaves the normal doubles, zero from zero excepted.
pub(crate) fn in_data_units(v: f64, unit: f64, power: f64) -> Result<f64, StatsError> {
  // One factor at a time, as `per_unit`: the whole power can leave the doubles where `v` over it
  // does not.
  let whole = power.trunc();
  let factor = if whole < 0.0 { 1.0 / unit } else { unit };
  in_the_doubles(
    per_unit(v, factor, whole.abs() as usize) / unit.powf(power - whole),
    v,
  )
}

/// `mapped`, the value of `v` in the data's own units, unless it left the normal doubles there:
/// the crate's one rule for it, zero from zero excepted.
pub(crate) fn in_the_doubles(mapped: f64, v: f64) -> Result<f64, StatsError> {
  if mapped.is_normal() || v == 0.0 {
    Ok(mapped)
  } else {
    Err(StatsError::Numerical {
      stage: "data scale",
    })
  }
}

/// `y` at unit scale, [`centred`], at the unit of what is left, with the two units: a level at unit
/// scale leaves its spread beside rounding, and a statistic free of both reads neither.
pub(crate) fn about_mean<T: RealExt>(y: Vec<T>) -> (Vec<T>, [T; 2]) {
  let (at_unit, unit) = unit_scaled(y);
  let (deviations, spread_unit) = unit_spread(at_unit);
  (deviations, [unit, spread_unit])
}

/// Validate at the input precision and apply the two mean and scale corrections in f64.
pub(crate) fn checked_deviations<T: FloatExt>(y: &[T]) -> Result<Vec<f64>, StatsError> {
  let unit = scale_for_peak(checked_peak(y)?.to_f64().unwrap());
  let values = y.iter().map(|x| x.to_f64().unwrap() * unit).collect();
  Ok(unit_spread(values).0)
}

fn unit_spread<T: RealExt>(at_unit: Vec<T>) -> (Vec<T>, T) {
  unit_scaled(centre_owned(at_unit))
}

/// `params` fitted to the data times `unit`, each as [`in_data_units`] at its power; `Numerical`
/// where one is not finite at unit scale.
pub(crate) fn params_in_data_units<const K: usize>(
  params: [f64; K],
  unit: f64,
  powers: [usize; K],
) -> Result<[f64; K], StatsError> {
  if !params.iter().all(|p| p.is_finite()) {
    return Err(StatsError::Numerical { stage: "estimate" });
  }
  let mut mapped = params;
  for (value, power) in mapped.iter_mut().zip(powers) {
    *value = in_data_units(*value, unit, power as f64)?;
  }
  Ok(mapped)
}

/// Whether a column of `x` holds one nonzero value throughout, which puts the constant in its span.
pub(crate) fn has_constant_column(x: ArrayView2<f64>) -> bool {
  x.columns()
    .into_iter()
    .any(|c| c[0] != 0.0 && c.iter().all(|v| *v == c[0]))
}

/// `y` and each column of `x` at unit scale; about their means too where `x` holds a constant,
/// which absorbs every level. `y`'s two units come back, the second 1 without a constant.
pub(crate) fn regression_at_unit_scale(
  y: Vec<f64>,
  x: ArrayView2<f64>,
) -> (Vec<f64>, [f64; 2], Array2<f64>) {
  if !has_constant_column(x) {
    let ((y, unit), (x, _)) = (unit_scaled(y), columns_unit_scaled(x));
    return (y, [unit, 1.0], x);
  }
  let (y, units) = about_mean(y);
  let mut scaled = x.to_owned();
  for mut column in scaled.columns_mut() {
    let level = column[0];
    let values = column.to_vec();
    let free = match values.iter().all(|v| *v == level) {
      true => unit_scaled(values).0,
      false => about_mean(values).0,
    };
    column.assign(&ndarray::Array1::from_vec(free));
  }
  (y, units, scaled)
}

/// `v`, read off data times `unit`, divided by `unit` `power` times: one factor at a time, so that
/// none overflows where the quotient does not.
pub(crate) fn per_unit(v: f64, unit: f64, power: usize) -> f64 {
  (0..power).fold(v, |v, _| v / unit)
}

/// [`unit_scaled`] `y` with `min_n` finite points or more and more than a constant's rounding; the
/// length comes first, as a series too short to compare is vacuously constant.
pub(crate) fn prepared_with_unit(
  y: ArrayView1<f64>,
  min_n: usize,
) -> Result<(Vec<f64>, f64), StatsError> {
  let y = as_slice_or_copy(y);
  validate(&y, min_n)?;
  reject_constant(&y, "constant series")?;
  Ok(unit_scaled(y.into_owned()))
}

/// [`prepared_with_unit`]'s series.
pub(crate) fn prepared(y: ArrayView1<f64>, min_n: usize) -> Result<Vec<f64>, StatsError> {
  Ok(prepared_with_unit(y, min_n)?.0)
}

/// `DegenerateData("zero residual variance")` when `residuals` keep at most `EXACT_FIT` of `y`'s
/// variance, or `(ROUNDING_MARGIN κ ε)²` at the solve's κ; `Err` as `reject_constant` on `y`.
pub(crate) fn reject_exact_fit(
  y: &[f64],
  residuals: &[f64],
  condition: f64,
) -> Result<(), StatsError> {
  reject_constant(y, "constant series")?;
  let mean = y.iter().sum::<f64>() / y.len() as f64;
  let spread = f64::max_or_nan_fold(y.iter().map(|v| (v - mean).abs()));
  // Over the largest deviation, so that no square overflows.
  let square = |v: f64| (v / spread) * (v / spread);
  // Both sums run in index order, interleaved so that neither waits on the other.
  let (mut own, mut left) = (-0.0, -0.0);
  for (v, u) in y.iter().zip(residuals) {
    own += square(v - mean);
    left += square(*u);
  }
  for v in y.iter().skip(residuals.len()) {
    own += square(v - mean);
  }
  for u in residuals.iter().skip(y.len()) {
    left += square(*u);
  }
  let (own, left) = (own / y.len() as f64, left / residuals.len() as f64);
  let rounding = (ROUNDING_MARGIN * condition * f64::EPSILON).powi(2);
  if left <= EXACT_FIT.max_or_nan(rounding) * own {
    return Err(StatsError::DegenerateData("zero residual variance"));
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A power of two moves no bit: the unit of `m 2^e` is the unit of `m` over `2^e`, also for the
  /// mantissas beside `√2`, where a rounded `log2` reads the exponent into its answer.
  #[test]
  fn the_unit_of_a_series_follows_a_power_of_two_exactly() {
    let root = std::f64::consts::SQRT_2.to_bits();
    for offset in (-2000_i64..=2000).step_by(125).chain([-1, 0, 1]) {
      let mantissa = f64::from_bits(root.wrapping_add_signed(offset));
      let unit = unit_scale(&[mantissa]);
      for e in [-1000, -700, -52, -3, -1, 1, 3, 52, 700, 1000] {
        let scaled = unit_scale(&[-mantissa * two_to(e)]);
        assert_eq!(
          scaled * two_to(e),
          unit,
          "mantissa √2 {offset:+} ulps at 2^{e}"
        );
      }
    }
  }

  #[test]
  fn the_unit_is_the_nearest_power_of_two_to_the_inverse_of_the_largest_size() {
    for (size, unit) in [(1.0, 1.0), (1.4, 1.0), (1.5, 0.5), (0.7, 2.0), (0.75, 1.0)] {
      assert_eq!(unit_scale(&[0.1 * size, -size]), unit, "{size}");
    }
    assert_eq!(unit_scale(&[5e-324_f64]), two_to(1022));
    assert_eq!(unit_scale(&[f64::MAX]), two_to(-1022));
    assert_eq!(unit_scale(&[3.0e-45_f32, 0.0]), 2f32.powi(126));
    assert_eq!(unit_scale(&[0.0_f64, -0.0]), 1.0);
  }
}
