// docs: concepts/gpu-support#coefficients-as-expressions
use stochastic_rs::simd_rng::Unseeded;
use stochastic_rs::stochastic::interest::cheyette::Cheyette;
use stochastic_rs::traits::Expr;
use stochastic_rs::traits::ProcessExt;

#[test]
fn device_compatible_coefficients() {
  let f0: fn(f32) -> f32 = |_| 0.03;
  let sigma = (Expr::lit(0.01) + Expr::x().abs() * 0.4).compile().unwrap();
  let model = Cheyette::<f32, _>::new(f0, 0.5, sigma, 252, Some(1.0), Unseeded);
  assert!(model.device_ready());
}
