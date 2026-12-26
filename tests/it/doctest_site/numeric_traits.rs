// docs: concepts/traits
use stochastic_rs::traits::FloatExt;
use stochastic_rs::traits::RealExt;
use stochastic_rs::traits::SimdFloatExt;

#[test]
fn supported_simulation_scalars_meet_all_three_bounds() {
  fn check<T: RealExt + SimdFloatExt + FloatExt>() {}
  check::<f32>();
  check::<f64>();
}
