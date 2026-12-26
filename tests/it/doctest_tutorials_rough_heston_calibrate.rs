// docs: tutorials/rough-heston
//! Recover a synthetic surface from a different initial guess, then reprice the ATM call.

use stochastic_rs::quant::OptionQuote;
use stochastic_rs::quant::OptionType::Call;
use stochastic_rs::quant::calibration::RoughHestonCalibrator;
use stochastic_rs::quant::pricing::fourier::RoughHeston;
use stochastic_rs::quant::pricing::fourier::RoughHestonParams;
use stochastic_rs::traits::{CalibrationResult, Calibrator, ModelPricer, ToModel};

#[test]
fn rough_heston_fit() {
  let params = RoughHestonParams::new(0.04, 1.0, 0.04, 0.3, -0.65, 0.1);
  let model = RoughHeston::new(params, Default::default());
  let (s, r, q) = (100.0, 0.03, 0.01);
  let mut quotes = vec![];
  for tau in [0.5, 1.0] {
    for k in [80.0, 90.0, 100.0, 110.0, 120.0] {
      let price = model.price_call(s, k, r, q, tau);
      quotes.push(OptionQuote::new(k, tau, price, Call));
    }
  }
  let start = RoughHestonParams::new(0.042, 1.1, 0.041, 0.29, -0.62, 0.105);
  let cal = RoughHestonCalibrator::new(s, r, q, quotes);
  let fit = cal.calibrate(Some(start)).unwrap();
  assert!(fit.converged() && fit.rmse() < 1e-7);
  let price = fit.to_model().price_call(s, 100.0, r, q, 1.0);
  assert!((price - 8.365925).abs() < 1e-5);
  println!("RMSE = {:.3e}, call = {price:.6}", fit.rmse());
}
