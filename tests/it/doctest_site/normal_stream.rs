// docs: distributions
use stochastic_rs::distributions::DistributionSampler;
use stochastic_rs::distributions::SimdDistribution;
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::rand::distr::Distribution;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::simd_rng::SeedExt;

#[test]
fn draw_a_scalar_and_a_batch() {
  let law = SimdNormal::<f64>::new(0.0, 1.0);
  let mut rng = Deterministic::new(0).rng();
  let x = law.sample(&mut rng);

  let mut stream = law.seeded(&Deterministic::new(42));
  let y = stream.sample();
  let mut buf = vec![0.0_f64; 10_000];
  stream.fill_slice(&mut buf);
  assert!(x.is_finite() && y.is_finite() && buf.iter().all(|v| v.is_finite()));
}
