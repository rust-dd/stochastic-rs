//! Surrogate of the one-factor Bergomi surface with flat forward variance (`NN1Factor.ipynb`);
//! inputs `[xi0, nu, beta, rho]`: forward variance, vol-of-vol, mean-reversion speed, correlation.
//!
//! Source: <https://github.com/amuguruza/NN-StochVol-Calibrations>, `1Factor/Flat Forward Variance`

use std::path::Path;

use anyhow::Result;
use candle_core::Device;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;

use super::common::StochVolModelSpec;
use super::common::StochVolNn;
use super::common::TrainConfig;
use super::common::TrainReport;
use super::grid;

/// Identifier written to the saved network specification.
pub const MODEL_ID: &str = "one_factor";
/// Number of model parameters per training row.
pub const INPUT_DIM: usize = 4;
/// Number of implied volatilities in one flattened surface.
pub const OUTPUT_DIM: usize = grid::LEN;
/// Width of the hidden layers when no custom width is requested.
pub const DEFAULT_HIDDEN_DIM: usize = 30;
/// Lower parameter limits in the network's input order.
pub const PARAM_LB: [f32; INPUT_DIM] = [0.01, 0.5, 0.0, -1.0];
/// Upper parameter limits in the network's input order.
pub const PARAM_UB: [f32; INPUT_DIM] = [0.16, 4.0, 10.0, 0.0];

/// `K / S0` of output column `i`, ascending.
pub const STRIKES: [f64; grid::MONEYNESS.len()] = grid::MONEYNESS;

/// One-factor Bergomi surrogate with flat initial forward variance.
#[derive(Debug)]
pub struct OneFactorNn {
  inner: StochVolNn,
}

impl OneFactorNn {
  /// Initializes the default network on the requested device from the given seed.
  pub fn new(device: &Device, seed: &impl SeedExt) -> Result<Self> {
    Self::with_hidden(device, DEFAULT_HIDDEN_DIM, seed)
  }

  /// Initializes the seeded network with a caller-selected hidden layer width.
  pub fn with_hidden(device: &Device, hidden_dim: usize, seed: &impl SeedExt) -> Result<Self> {
    let spec = StochVolModelSpec::new(
      MODEL_ID,
      hidden_dim,
      PARAM_LB.to_vec(),
      PARAM_UB.to_vec(),
      STRIKES.to_vec(),
      grid::MATURITIES.to_vec(),
    )?;
    Ok(Self {
      inner: StochVolNn::new(spec, device, seed)?,
    })
  }

  /// Fits the network and records the error on both sides of the data split.
  pub fn train(
    &mut self,
    params: &Array2<f32>,
    surfaces: &Array2<f32>,
    config: &TrainConfig<impl SeedExt>,
  ) -> Result<TrainReport> {
    self.inner.train(params, surfaces, config)
  }

  /// The flat surface, [`OUTPUT_DIM`] long: one block per [`grid::MATURITIES`] entry, with columns
  /// in [`STRIKES`] order (ascending).
  pub fn predict_surface(&self, params: &[f32; INPUT_DIM]) -> Result<Vec<f32>> {
    self.inner.predict_surface(params)
  }

  /// Each input row is one parameter vector and each output row a flattened surface.
  pub fn predict_surfaces(&self, params: &Array2<f32>) -> Result<Array2<f32>> {
    self.inner.predict_surfaces(params)
  }

  /// [`ImpliedVolSurface`](stochastic_rs_quant::vol_surface::ImpliedVolSurface) at `spot` on the
  /// training grid: strikes [`STRIKES`] times `spot`, ascending; one forward per maturity.
  #[cfg(feature = "quant")]
  pub fn predict_implied_vol_surface(
    &self,
    params: &[f32; INPUT_DIM],
    spot: f64,
    forwards: &[f64],
  ) -> Result<stochastic_rs_quant::vol_surface::ImpliedVolSurface> {
    self
      .inner
      .predict_implied_vol_surface(params, spot, forwards)
  }

  /// Writes the model weights and their grid specification to the supplied directory.
  pub fn save<P: AsRef<Path>>(&self, dir: P) -> Result<()> {
    self.inner.save(dir)
  }

  /// Restores the weights and grid specification on the requested device.
  pub fn load<P: AsRef<Path>>(dir: P, device: &Device) -> Result<Self> {
    let inner = StochVolNn::load(MODEL_ID, dir, device)?;
    inner.spec().ensure_grid(&STRIKES, &grid::MATURITIES)?;
    Ok(Self { inner })
  }
}

#[cfg(feature = "quant")]
impl crate::calibration::SurrogateModel for OneFactorNn {
  fn nn(&self) -> &StochVolNn {
    &self.inner
  }
}

#[cfg(test)]
mod tests {
  use std::fs;

  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::volatility::common::synthetic_surface_dataset;

  #[test]
  fn train_save_load_roundtrip() -> Result<()> {
    let device = Device::Cpu;
    let (params, surfaces) = synthetic_surface_dataset(&PARAM_LB, &PARAM_UB, 192, OUTPUT_DIM, 11);
    let mut model = OneFactorNn::new(&device, &Deterministic::new(7))?;
    let cfg = TrainConfig {
      test_ratio: 0.2,
      batch_size: 32,
      epochs: 20,
      learning_rate: 1e-3,
      random_seed: Deterministic::new(1234),
      shuffle: true,
    };
    let report = model.train(&params, &surfaces, &cfg)?;
    assert_eq!(report.epochs.len(), cfg.epochs);
    assert!(report.epochs.last().unwrap().train_rmse.is_finite());

    let save_dir = std::env::temp_dir().join(format!(
      "stochastic_rs_one_factor_nn_{}_{}",
      std::process::id(),
      2002_u64
    ));
    if save_dir.exists() {
      let _ = fs::remove_dir_all(&save_dir);
    }
    model.save(&save_dir)?;
    let loaded = OneFactorNn::load(&save_dir, &device)?;

    let sample = [
      params[[0, 0]],
      params[[0, 1]],
      params[[0, 2]],
      params[[0, 3]],
    ];
    let p1 = model.predict_surface(&sample)?;
    let p2 = loaded.predict_surface(&sample)?;
    let max_diff = p1
      .iter()
      .zip(p2.iter())
      .map(|(a, b)| (a - b).abs())
      .max_by(f32::total_cmp)
      .unwrap();
    assert!(max_diff < 1e-4);

    let _ = fs::remove_dir_all(&save_dir);
    Ok(())
  }
}
