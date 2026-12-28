//! Concrete f32 spellings of the authoritative family expression vocabulary.

#[cfg(not(test))]
use metal_oxide_device::Float;

pub(crate) fn atan(value: f32) -> f32 {
  value.atan()
}

pub(crate) fn exp(value: f32) -> f32 {
  value.exp()
}

pub(crate) fn sin(value: f32) -> f32 {
  value.sin()
}

pub(crate) fn sqrt(value: f32) -> f32 {
  value.sqrt()
}

pub(crate) fn tanh(value: f32) -> f32 {
  value.tanh()
}

/// Within 2⁻⁵ of 1 the series of `ln(1 + x)`: there the fast log's absolute error of 2⁻²¹ can
/// outweigh the result, and turn `−ln u` of a uniform near 1 zero or negative.
pub(crate) fn ln(value: f32) -> f32 {
  let x = value - 1.0;
  if x.abs() < 0.031_25 {
    x * (1.0 + x * (-0.5 + x * (0.333_333_34 + x * (-0.25 + x * 0.2))))
  } else {
    value.ln()
  }
}

pub(crate) fn pow(value: f32, exponent: f32) -> f32 {
  value.powf(exponent)
}

pub(crate) fn abs(value: f32) -> f32 {
  value.abs()
}

#[allow(clippy::neg_multiply)]
pub(crate) fn negate(value: f32) -> f32 {
  // Keep negation available to the family kernels' fast-math contractions.
  value * -1.0
}

pub(crate) fn recip(value: f32) -> f32 {
  1.0 / value
}

pub(crate) fn positive(value: f32) -> f32 {
  if value > 0.0 { value } else { 0.0 }
}

pub(crate) fn variance_carry(value: f32, boundary: f32) -> f32 {
  if boundary <= 0.0 {
    value
  } else if boundary >= 2.0 {
    value.abs()
  } else {
    positive(value)
  }
}

pub(crate) fn max(left: f32, right: f32) -> f32 {
  if left > right { left } else { right }
}

pub(crate) fn min(left: f32, right: f32) -> f32 {
  if left < right { left } else { right }
}

pub(crate) fn less(left: f32, right: f32) -> f32 {
  if left < right { 1.0 } else { 0.0 }
}

pub(crate) fn leq(left: f32, right: f32) -> f32 {
  if left <= right { 1.0 } else { 0.0 }
}

pub(crate) fn geq(left: f32, right: f32) -> f32 {
  if left >= right { 1.0 } else { 0.0 }
}

pub(crate) fn pick(condition: f32, yes: f32, no: f32) -> f32 {
  if condition != 0.0 { yes } else { no }
}

pub(crate) fn lit(value: f32) -> f32 {
  value
}
