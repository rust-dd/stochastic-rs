// docs: tutorials/swap-cva
use stochastic_rs::ndarray::array;
use stochastic_rs::quant::credit::HazardInterpolation::PiecewiseConstantHazard;
use stochastic_rs::quant::credit::SurvivalCurve;
use stochastic_rs::quant::curves::BootstrapInstrument;
use stochastic_rs::quant::curves::BootstrapSpec;
use stochastic_rs::quant::curves::InterpolationMethod::LogLinearOnDiscountFactors;
use stochastic_rs::quant::curves::bootstrap;
use stochastic_rs::quant::risk::xva::cva;
use stochastic_rs::quant::risk::xva::irs::HullWhiteSwapExposure;
use stochastic_rs::simd_rng::Deterministic;

#[test]
fn stress_swap_cva() {
  let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
  let rates = [0.02, 0.0225, 0.025, 0.0275, 0.03];
  let quotes = rates
    .iter()
    .enumerate()
    .map(|(i, &k)| BootstrapInstrument::swap_on_times(k, times[..=i].to_vec(), vec![]))
    .collect::<Vec<_>>();
  let curve = bootstrap(BootstrapSpec::new(&quotes, LogLinearOnDiscountFactors)).unwrap();
  let swap = HullWhiteSwapExposure::new(0.1, 0.01, 1_000_000.0, 0.0, times, 1.0);
  let par = swap.par_rate(&curve);
  assert!((par - 0.03).abs() < 1e-10);
  let swap = swap.with_fixed_rate(par);
  let profile = swap.profile(&curve, 4_000, 0.95, &Deterministic::new(7));
  assert_eq!(profile.epe[4], 0.0);

  for h in [0.02, 0.04] {
    let survival = SurvivalCurve::from_hazard_rates(
      array![1.0, 5.0].view(),
      array![h, h].view(),
      PiecewiseConstantHazard,
    );
    let loss = cva(&profile, &survival, &curve, 0.6);
    let check = profile
      .times
      .iter()
      .zip(&profile.epe)
      .map(|(&t, &e)| curve.discount_factor(t) * e * ((-h * (t - 1.0)).exp() - (-h * t).exp()))
      .sum::<f64>();
    assert!((loss - 0.6 * check).abs() < 1e-8);
    println!("hazard {h:.2}, CVA {loss:.2} USD");
  }
}
