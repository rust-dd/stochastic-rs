// docs: distributions#closed-form-analytics
use stochastic_rs::distributions::normal::SimdNormal;
use stochastic_rs::traits::DistributionExt;

#[test]
fn normal_analytics() {
  let law = SimdNormal::<f64>::new(0.0, 1.0);
  assert!(law.pdf(0.5).unwrap() > 0.0);
  assert!(law.cdf(0.5).unwrap() > 0.5);
  assert!(law.characteristic_function(2.0).is_some());
  assert_eq!(law.variance(), Some(1.0));
}
