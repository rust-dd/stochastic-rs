// docs: tutorials/heston#estimate-from-data
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stats::heston_mle::fit_heston_nmle_with_delta;
use stochastic_rs::stochastic::params::VarianceBoundary;
use stochastic_rs::stochastic::volatility::HestonPow;
use stochastic_rs::stochastic::volatility::heston::Euler;
use stochastic_rs::stochastic::volatility::heston::Heston;
use stochastic_rs::traits::ProcessExt;

#[test]
fn estimate_from_observed_variance() {
  let model = Heston::<f64, Euler, _>::new(
    100.0,
    0.04,
    2.0,
    0.04,
    0.3,
    -0.7,
    0.03,
    10_001,
    Some(1.0),
    HestonPow::Sqrt,
    VarianceBoundary::FullTruncation,
    Deterministic::new(7),
  );
  let [spot, variance] = model.sample();
  let fit = fit_heston_nmle_with_delta(spot.view(), variance.view(), 0.03, 1.0 / 10_000.0).unwrap();
  assert!((fit.sigma - 0.3).abs() < 0.02);
  assert!((fit.rho + 0.7).abs() < 0.02);
}
