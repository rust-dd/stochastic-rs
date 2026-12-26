//! Heston implied-volatility surrogate (`Heston/NNHeston.ipynb`). Inputs `[xi0, rho, sigma, theta,
//! kappa]`: initial variance, correlation, vol-of-vol, long-run variance, mean-reversion speed.
//!
//! Source: <https://github.com/amuguruza/NN-StochVol-Calibrations>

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
pub const MODEL_ID: &str = "heston";
/// Number of model parameters per training row.
pub const INPUT_DIM: usize = 5;
/// Number of implied volatilities in one flattened surface.
pub const OUTPUT_DIM: usize = grid::LEN;
/// Width of the hidden layers when no custom width is requested.
pub const DEFAULT_HIDDEN_DIM: usize = 30;
/// Lower parameter limits in the network's input order.
pub const PARAM_LB: [f32; INPUT_DIM] = [0.0001, -0.95, 0.01, 0.01, 1.0];
/// Upper parameter limits in the network's input order.
pub const PARAM_UB: [f32; INPUT_DIM] = [0.04, -0.1, 1.0, 0.2, 10.0];

/// `K / S0` of output column `i`, descending: the shipped set is indexed by inverse moneyness
/// `S0 / K`, so these are the reciprocals of [`grid::MONEYNESS`].
pub const STRIKES: [f64; grid::MONEYNESS.len()] = grid::inverse(grid::MONEYNESS);

/// Heston surrogate on the strike and maturity grid bundled with its weights.
#[derive(Debug)]
pub struct HestonNn {
  inner: StochVolNn,
}

impl HestonNn {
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

  /// The flat surface, [`OUTPUT_DIM`] long and maturity-major, with columns in [`STRIKES`] order
  /// (descending); `predict_implied_vol_surface` sorts them ascending.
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
impl crate::calibration::SurrogateModel for HestonNn {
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
    let (params, surfaces) = synthetic_surface_dataset(&PARAM_LB, &PARAM_UB, 192, OUTPUT_DIM, 7);
    let mut model = HestonNn::new(&device, &Deterministic::new(7))?;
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
    assert!(report.epochs.last().unwrap().val_rmse.is_finite());

    let save_dir = std::env::temp_dir().join(format!(
      "stochastic_rs_heston_nn_{}_{}",
      std::process::id(),
      1001_u64
    ));
    if save_dir.exists() {
      let _ = fs::remove_dir_all(&save_dir);
    }
    model.save(&save_dir)?;
    let loaded = HestonNn::load(&save_dir, &device)?;

    let sample = [
      params[[0, 0]],
      params[[0, 1]],
      params[[0, 2]],
      params[[0, 3]],
      params[[0, 4]],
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

  #[cfg(feature = "quant")]
  #[test]
  fn predict_implied_vol_surface_roundtrip() -> Result<()> {
    let device = Device::Cpu;
    let (params, surfaces) = synthetic_surface_dataset(&PARAM_LB, &PARAM_UB, 64, OUTPUT_DIM, 11);
    let mut model = HestonNn::new(&device, &Deterministic::new(7))?;
    let cfg = TrainConfig {
      epochs: 5,
      ..TrainConfig::default()
    };
    model.train(&params, &surfaces, &cfg)?;

    let sample = [
      params[[0, 0]],
      params[[0, 1]],
      params[[0, 2]],
      params[[0, 3]],
      params[[0, 4]],
    ];
    let flat = model.predict_surface(&sample)?;
    let n_t = grid::MATURITIES.len();
    let surface = model.predict_implied_vol_surface(&sample, 1.0, &vec![1.0; n_t])?;
    assert_eq!(surface.ivs().dim(), (n_t, STRIKES.len()));
    assert!(surface.strikes().windows(2).all(|w| w[0] < w[1]));
    for t in 0..n_t {
      for i in 0..STRIKES.len() {
        let col = STRIKES.len() - 1 - i;
        assert_eq!(
          surface.ivs()[[t, col]],
          f64::from(flat[t * STRIKES.len() + i])
        );
      }
    }
    Ok(())
  }

  #[test]
  fn load_rejects_a_directory_whose_grid_is_not_the_shipped_one() -> Result<()> {
    let spec = StochVolModelSpec::new(
      MODEL_ID,
      8,
      PARAM_LB.to_vec(),
      PARAM_UB.to_vec(),
      grid::MONEYNESS.to_vec(),
      grid::MATURITIES.to_vec(),
    )?;
    let (params, surfaces) = synthetic_surface_dataset(&PARAM_LB, &PARAM_UB, 32, OUTPUT_DIM, 3);
    let mut nn = StochVolNn::new(spec, &Device::Cpu, &Deterministic::new(7))?;
    let cfg = TrainConfig {
      epochs: 1,
      ..TrainConfig::default()
    };
    nn.train(&params, &surfaces, &cfg)?;
    let dir =
      std::env::temp_dir().join(format!("stochastic_rs_heston_grid_{}", std::process::id()));
    nn.save(&dir)?;
    let result = HestonNn::load(&dir, &Device::Cpu);
    let _ = fs::remove_dir_all(&dir);
    let message = format!("{:#}", result.expect_err("a foreign grid must not load"));
    assert!(
      message.contains("strikes[0]") && message.contains("0.5") && message.contains("2.0"),
      "{message}"
    );
    Ok(())
  }
}
