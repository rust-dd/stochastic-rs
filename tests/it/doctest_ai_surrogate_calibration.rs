// docs: ai#calibrating-with-a-surrogate
//! In a separate project, enable `ai` on `stochastic-rs` and omit the crate-level feature check.
#![cfg(feature = "ai")]

use stochastic_rs::ai::Device;
use stochastic_rs::ai::calibration::HestonSurrogateCalibrator;
use stochastic_rs::ai::volatility::common::TrainConfig;
use stochastic_rs::ai::volatility::grid::MATURITIES;
use stochastic_rs::ai::volatility::heston::HestonNn;
use stochastic_rs::ai::volatility::heston::INPUT_DIM;
use stochastic_rs::ai::volatility::heston::OUTPUT_DIM;
use stochastic_rs::ai::volatility::heston::PARAM_LB;
use stochastic_rs::ai::volatility::heston::PARAM_UB;
use stochastic_rs::ai::volatility::heston::STRIKES;
use stochastic_rs::ndarray::Array1;
use stochastic_rs::ndarray::Array2;
use stochastic_rs::quant::pricing::heston::HestonParams;
use stochastic_rs::quant::vol_surface::ImpliedVolSurface;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::CalibrationResult;
use stochastic_rs::traits::Calibrator;
use stochastic_rs::traits::ModelPricer;
use stochastic_rs::traits::ToModel;

/// Synthetic targets for the example. The five amplitudes sum to 0.7, so the 0.8 offset
/// keeps every grid value positive throughout the training box.
fn synthetic_surface(params: &[f32]) -> Vec<f32> {
  (0..OUTPUT_DIM)
    .map(|k| {
      let mut v = 0.8 + 0.03 * k as f32 / OUTPUT_DIM as f32;
      for (j, &p) in params.iter().enumerate() {
        let x = (p - 0.5 * (PARAM_LB[j] + PARAM_UB[j])) / (0.5 * (PARAM_UB[j] - PARAM_LB[j]));
        v +=
          (0.08 + 0.02 * (j + 1) as f32) * x * ((k as f32 + 1.0) * (j as f32 + 1.0) * 0.11).sin();
      }
      v
    })
    .collect()
}

#[test]
fn calibrate_heston_on_a_surrogate() {
  // 1. Train a small surrogate on (parameters → surface) pairs.
  let rows = 256;
  let mut params = Array2::<f32>::zeros((rows, INPUT_DIM));
  let mut surfaces = Array2::<f32>::zeros((rows, OUTPUT_DIM));
  for i in 0..rows {
    let theta: Vec<f32> = (0..INPUT_DIM)
      .map(|j| {
        let u = ((i * 7 + j * 13) % 97) as f32 / 96.0;
        PARAM_LB[j] + u * (PARAM_UB[j] - PARAM_LB[j])
      })
      .collect();
    params.row_mut(i).assign(&Array1::from_vec(theta.clone()));
    surfaces
      .row_mut(i)
      .assign(&Array1::from_vec(synthetic_surface(&theta)));
  }
  assert!(surfaces.iter().all(|&iv| iv > 0.0));
  let mut model = HestonNn::new(&Device::Cpu, &Deterministic::new(7)).unwrap();
  let cfg = TrainConfig::default().with_epochs(30);
  model.train(&params, &surfaces, &cfg).unwrap();

  // 2. Reverse each Heston row to give the calibrator ascending market strikes at spot 100.
  let flat = synthetic_surface(&[0.02, -0.6, 0.4, 0.05, 3.0]);
  assert!(flat.iter().all(|&iv| iv > 0.0));
  let n_k = STRIKES.len();
  let ivs = Array2::from_shape_fn((MATURITIES.len(), n_k), |(t, k)| {
    f64::from(flat[t * n_k + n_k - 1 - k])
  });
  let strikes = STRIKES.iter().rev().map(|k| k * 100.0).collect();
  let forwards = vec![100.0; MATURITIES.len()];
  let market = ImpliedVolSurface::from_iv_grid(strikes, MATURITIES.to_vec(), forwards, ivs);
  let calibrator = HestonSurrogateCalibrator::from_surface(&model, &market, 100.0).unwrap();
  let result = calibrator.calibrate(None).unwrap();
  assert!(result.converged(), "{}", result.message().unwrap_or(""));
  assert!(result.fit.in_bounds);
  assert!(result.rmse() < 0.05, "rmse {}", result.rmse());
  let fitted: HestonParams = result.params();
  assert!(fitted.kappa() > 0.0 && fitted.rho() < 0.0);

  // 3. Build the Fourier pricer from the fitted parameters and price a European call.
  let pricer = result.to_model();
  let call = pricer.price_call(100.0, 100.0, 0.01, 0.0, 1.0);
  assert!(call > 0.0 && call < 100.0);
}
