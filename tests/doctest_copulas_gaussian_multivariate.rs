// docs: copulas#gaussian-copula--multivariate-sampling
//! Backs the Gaussian multivariate copula example on the copulas page.

use ndarray::array;
use stochastic_rs::copulas::multivariate::gaussian::GaussianMultivariate;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::MultivariateExt;

#[test]
fn gaussian_multivariate_sample() {
  let corr = array![[1.0, 0.7, 0.3], [0.7, 1.0, 0.5], [0.3, 0.5, 1.0]];
  let cop = GaussianMultivariate::new(corr);
  // An `Array2<f64>` of shape (10_000, 3).
  let samples = cop.sample(10_000, &Deterministic::new(7)).unwrap();
  assert_eq!(samples.dim(), (10_000, 3));
}
