use ndarray::Array1;

use super::*;
use crate::curves::InterpolationMethod;

/// A NaN coordinate costs NaN, which ends the simplex as no model.
#[test]
fn a_nan_coordinate_costs_nan() {
  let curve = DiscountCurve::from_zero_rates(
    Array1::from_vec(vec![0.5, 1.0, 5.0, 10.0]).view(),
    Array1::from_vec(vec![0.03; 4]).view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let quote = SwaptionQuote {
    tau: 1.0,
    tenor: 2.0,
    black_vol: 0.2,
    fixed_accrual: 0.5,
    direction: SwaptionDirection::Payer,
    weight: None,
  };
  let cost = HullWhiteCost {
    quotes: vec![quote],
    curve_points: serialize_curve(&curve),
    notional: 1.0,
    regularization: None,
  };
  let Ok(at) = cost.cost(&vec![0.1, 0.01]);
  assert!(at.is_finite(), "{at}");
  for x in [vec![f64::NAN, 0.01], vec![0.1, f64::NAN]] {
    let Ok(at) = cost.cost(&x);
    assert!(at.is_nan(), "{x:?}: {at}");
  }
}
