// docs: tutorials/heston
//! Fits Heston to a year of daily prices alone, and to the same prices with their variance.

use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stats::heston_mle::fit_heston_nmle_with_delta;
use stochastic_rs::stats::heston_nmle_cekf::HestonNmleCekfConfig;
use stochastic_rs::stats::heston_nmle_cekf::fit_heston_nmle_cekf;
use stochastic_rs::stochastic::params::VarianceBoundary;
use stochastic_rs::stochastic::volatility::HestonPow;
use stochastic_rs::stochastic::volatility::heston::Euler;
use stochastic_rs::stochastic::volatility::heston::Heston;
use stochastic_rs::traits::ProcessExt;

#[test]
fn heston_from_prices_alone_and_with_the_variance() {
  let (r, delta) = (0.03, 1.0 / 252.0);
  let heston = Heston::<f64, Euler, _>::new(
    100.0,     // s0
    0.04,      // v0
    2.0,       // kappa
    0.04,      // theta
    0.3,       // sigma
    -0.7,      // rho
    r,         // mu
    253,       // n: 252 daily steps
    Some(1.0), // t
    HestonPow::Sqrt,
    VarianceBoundary::FullTruncation,
    Deterministic::new(7),
  );
  let [s, v] = heston.sample();

  // Prices alone: 12 passes of the filter and the refit by default.
  let config = HestonNmleCekfConfig {
    r,
    delta,
    ..HestonNmleCekfConfig::default()
  };
  let fit = fit_heston_nmle_cekf(s.view(), config).unwrap();
  // `stopped at the bound of rho` after 12 passes: sigma 1.78 for 0.3, rho -0.9999 for -0.7.
  println!("{} after {}", fit.message, fit.iterations);
  assert!(!fit.converged);
  assert!(fit.params.rho < -0.99 && fit.params.sigma > 0.6);

  // With the variance observed, the closed-form NMLE of the same paper: sigma 0.294, rho -0.696.
  let known = fit_heston_nmle_with_delta(s.view(), v.view(), r, delta).unwrap();
  assert!((known.sigma - 0.3).abs() < 0.03 && (known.rho + 0.7).abs() < 0.03);
}
