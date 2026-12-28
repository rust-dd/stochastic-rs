// docs: tutorials/commodity-forward-cva
use stochastic_rs::ndarray::Array2;
use stochastic_rs::ndarray::array;
use stochastic_rs::quant::credit::HazardInterpolation::PiecewiseConstantHazard;
use stochastic_rs::quant::credit::SurvivalCurve;
use stochastic_rs::quant::curves::DiscountCurve;
use stochastic_rs::quant::curves::InterpolationMethod::LogLinearOnDiscountFactors;
use stochastic_rs::quant::risk::xva::ExposureProfile;
use stochastic_rs::quant::risk::xva::cva;

#[test]
fn net_forwards_before_taking_positive_exposure() {
  let times = array![0.5, 1.0];
  let curve = DiscountCurve::from_zero_rates(
    times.view(),
    array![0.04, 0.04].view(),
    LogLinearOnDiscountFactors,
  );
  let survival = SurvivalCurve::from_hazard_rates(
    times.view(),
    array![0.02, 0.02].view(),
    PiecewiseConstantHazard,
  );
  let prices = array![[80., 84.], [80., 76.], [70., 74.], [70., 66.]];
  let remaining = times.mapv(|t| curve.discount_factor(1.0) / curve.discount_factor(t));
  let unit = (prices - 75.0) * remaining;
  let long = &unit * 1_000.0;
  let short = &unit * -600.0;
  let loss = |marks: &Array2<f64>| {
    let profile = ExposureProfile::from_mtm(marks.view(), times.to_vec(), 0.95);
    cva(&profile, &survival, &curve, 0.6)
  };
  let separate = loss(&long) + loss(&short);
  let netted = loss(&(&long + &short));
  assert!((separate - 45.66).abs() < 0.005);
  assert!((netted - 11.41).abs() < 0.005);
  println!("separate {separate:.2} USD, netted {netted:.2} USD");
}
