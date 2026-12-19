//! Gauss–Seidel sweeps for an interpolation whose later pillars reshape its earlier intervals, each
//! quote re-solved in its slot of the curve; they contract unless the pillars are strongly uneven.
//!
//! Reference: QuantLib, `IterativeBootstrap::calculate`, ql/termstructures/iterativebootstrap.hpp
//! Reference: Hagan & West (2008), Wilmott Mag., May, 70–81, §2

use super::Place;
use super::quote_node;
use crate::curves::discount_curve::DiscountCurve;
use crate::curves::types::BootstrapInstrument;
use crate::curves::types::CurvePoint;
use crate::curves::types::InterpolationMethod;
use crate::traits::RealExt;

/// Sweeps while each at least halves the largest move of a node, relative to itself: `true` once
/// that move is within `tolerance`, `false` at a sweep that does not or a node with no root.
pub(super) fn settles<T: RealExt>(
  points: &mut [CurvePoint<T>],
  quotes: &[(&BootstrapInstrument<T>, usize)],
  discount: Option<&DiscountCurve<T>>,
  method: InterpolationMethod,
  tolerance: T,
) -> bool {
  let mut previous = T::infinity();
  loop {
    let mut largest = T::zero();
    for (slot, &(instrument, quote)) in quotes.iter().enumerate() {
      let Ok(node) = quote_node(Place::At(points, slot), instrument, discount, method, quote)
      else {
        return false;
      };
      largest = largest.max_or_nan((node - points[slot].discount_factor).abs() / node);
      points[slot].discount_factor = node;
    }
    if largest <= tolerance {
      return true;
    }
    if largest <= T::from_f64_fast(0.5) * previous {
      previous = largest;
    } else {
      return false;
    }
  }
}

#[cfg(test)]
mod tests;
