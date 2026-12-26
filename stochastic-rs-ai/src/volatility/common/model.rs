use std::fmt;
use std::fs;
use std::path::Path;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::AdamW;
use candle_nn::Module;
use candle_nn::Optimizer;
use candle_nn::ParamsAdamW;
use candle_nn::VarBuilder;
use candle_nn::VarMap;
use ndarray::Array2;
use ndarray::Axis;
use rand::seq::SliceRandom;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::SimdRng;

use super::dataset::train_test_split_indices;
use super::init::seed_weights;
use super::metadata::FORMAT_VERSION;
use super::metadata::parse_f64_vec_field;
use super::metadata::parse_metadata;
use super::metadata::parse_usize_field;
use super::metadata::parse_vec_field;
use super::metadata::serialize_metadata;
use super::network::FeedForwardNet;
use super::network::array2_to_tensor;
use super::network::model_rmse;
use super::scaler::BoundedScaler;
use super::scaler::StandardScaler;
use super::spec::EpochMetrics;
use super::spec::StochVolModelSpec;
use super::spec::TrainConfig;
use super::spec::TrainReport;
#[cfg(feature = "quant")]
use super::spec::check_ascending;

const META_FILE: &str = "metadata.txt";
const WEIGHTS_FILE: &str = "weights.safetensors";

/// Feed-forward surrogate mapping a batch of model parameters to implied volatility grids.
pub struct StochVolNn {
  spec: StochVolModelSpec,
  device: Device,
  varmap: VarMap,
  model: FeedForwardNet,
  param_scaler: BoundedScaler,
  output_scaler: Option<StandardScaler>,
}

impl fmt::Debug for StochVolNn {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("StochVolNn")
      .field("device", &crate::device::describe(&self.device))
      .field("input_dim", &self.spec.input_dim())
      .field("hidden_dim", &self.spec.hidden_dim)
      .field("output_dim", &self.spec.output_dim())
      .finish_non_exhaustive()
  }
}

impl StochVolNn {
  /// Draws two streams from `seed` for the weights and biases, in the same order on every device.
  pub fn new(spec: StochVolModelSpec, device: &Device, seed: &impl SeedExt) -> Result<Self> {
    let model = Self::build(spec, device)?;
    seed_weights(&model.varmap, device, seed)?;
    Ok(model)
  }

  fn build(spec: StochVolModelSpec, device: &Device) -> Result<Self> {
    let varmap = VarMap::new();
    let vs = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = FeedForwardNet::new(vs, spec.input_dim(), spec.hidden_dim, spec.output_dim())?;
    let param_scaler = BoundedScaler::new(spec.param_lb.clone(), spec.param_ub.clone());
    Ok(Self {
      spec,
      device: device.clone(),
      varmap,
      model,
      param_scaler,
      output_scaler: None,
    })
  }

  /// Parameter bounds and the output grid paired with these weights.
  pub fn spec(&self) -> &StochVolModelSpec {
    &self.spec
  }

  /// Fits the network and records the error on both sides of the data split.
  pub fn train(
    &mut self,
    params: &Array2<f32>,
    surfaces: &Array2<f32>,
    config: &TrainConfig<impl SeedExt>,
  ) -> Result<TrainReport> {
    if params.nrows() != surfaces.nrows() {
      bail!("params and surfaces must have the same number of rows");
    }
    if params.nrows() < 2 {
      bail!("at least two samples are required for train/test split");
    }
    if params.ncols() != self.spec.input_dim() {
      bail!("params width must equal input_dim");
    }
    if surfaces.ncols() != self.spec.output_dim() {
      bail!("surfaces width must equal output_dim");
    }
    if config.batch_size == 0 {
      bail!("batch_size must be > 0");
    }
    if !(0.0..1.0).contains(&config.test_ratio) {
      bail!("test_ratio must be in [0,1)");
    }

    let seed = config.random_seed.clone().reserve_seeds(1);
    let (train_idx, test_idx) =
      train_test_split_indices(params.nrows(), config.test_ratio, SimdRng::from_seed(seed));
    let n_train = train_idx.len();
    let inputs = |rows: &[usize]| {
      let x = self
        .param_scaler
        .scale_array2(&params.select(Axis(0), rows))?;
      array2_to_tensor(&x, &self.device)
    };
    let x_train = inputs(&train_idx)?;
    let x_test = inputs(&test_idx)?;
    let (output_scaler, y_train) = {
      let train = surfaces.select(Axis(0), &train_idx);
      let scaler = StandardScaler::fit(&train)?;
      let y = array2_to_tensor(&scaler.transform(&train)?, &self.device)?;
      (scaler, y)
    };
    let y_test = array2_to_tensor(
      &output_scaler.transform(&surfaces.select(Axis(0), &test_idx))?,
      &self.device,
    )?;
    self.output_scaler = Some(output_scaler);

    let optimizer_params = ParamsAdamW {
      lr: config.learning_rate,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-7,
      weight_decay: 0.0,
    };
    let mut opt = AdamW::new(self.varmap.all_vars(), optimizer_params)?;

    let mut report = TrainReport { epochs: Vec::new() };
    let mut order = (0..n_train as i64).collect::<Vec<_>>();
    let mut rng = SimdRng::from_seed(seed ^ 0xABCD_1234_EF98_7654);

    for epoch in 1..=config.epochs {
      // The permutation evolves in place across epochs. Only its indices cross the device boundary.
      let permutation = if config.shuffle {
        order.shuffle(&mut rng);
        Some(Tensor::from_slice(&order, n_train, &self.device)?)
      } else {
        None
      };
      for start in (0..n_train).step_by(config.batch_size) {
        let len = config.batch_size.min(n_train - start);
        let (xb, yb) = batch_rows(&x_train, &y_train, permutation.as_ref(), start, len)?;

        let pred = self.model.forward(&xb)?;
        let rmse = candle_nn::loss::mse(&pred, &yb)?.sqrt()?;
        opt.backward_step(&rmse)?;
      }

      let train_rmse = model_rmse(&self.model, &x_train, &y_train)?;
      let val_rmse = model_rmse(&self.model, &x_test, &y_test)?;
      report.epochs.push(EpochMetrics {
        epoch,
        train_rmse,
        val_rmse,
      });
    }

    Ok(report)
  }

  /// Returns implied volatilities in maturity-major order for one parameter vector.
  pub fn predict_surface(&self, params: &[f32]) -> Result<Vec<f32>> {
    let scaler = self
      .output_scaler
      .as_ref()
      .ok_or_else(|| anyhow!("model is not trained or loaded (missing output scaler)"))?;

    let scaled_params = self.param_scaler.scale_vector(params)?;
    let xt = Tensor::from_slice(&scaled_params, (1, self.spec.input_dim()), &self.device)?;
    let yt = self.model.forward(&xt)?;
    let y_scaled = yt.to_vec2::<f32>()?;
    let arr = Array2::from_shape_vec(
      (1, self.spec.output_dim()),
      y_scaled.into_iter().flatten().collect(),
    )?;
    let arr = scaler.inverse_transform(&arr)?;
    Ok(arr.row(0).to_vec())
  }

  /// Surface and Jacobian `∂F̃_k/∂θ_j` in parameter and implied-volatility units, with one row per
  /// grid point and one column per parameter.
  pub fn predict_surface_with_jacobian(&self, params: &[f32]) -> Result<(Vec<f32>, Array2<f32>)> {
    let scaler = self
      .output_scaler
      .as_ref()
      .ok_or_else(|| anyhow!("model is not trained or loaded (missing output scaler)"))?;
    let scaled = self.param_scaler.scale_vector(params)?;
    let x = Tensor::from_slice(&scaled, (1, self.spec.input_dim()), &self.device)?;
    let (y, raw) = self.model.forward_with_jacobian(&x)?;
    let y_scaled = Array2::from_shape_vec(
      (1, self.spec.output_dim()),
      y.flatten_all()?.to_vec1::<f32>()?,
    )?;
    let surface = scaler.inverse_transform(&y_scaled)?.row(0).to_vec();
    let mut jacobian = Array2::from_shape_vec(
      (self.spec.output_dim(), self.spec.input_dim()),
      raw.flatten_all()?.to_vec1::<f32>()?,
    )?;
    for ((k, j), g) in jacobian.indexed_iter_mut() {
      *g = *g * scaler.std[k] / self.param_scaler.half_range(j);
    }
    Ok((surface, jacobian))
  }

  /// The prediction on the spec's grid at `spot`, strikes ascending; `Err` unless one forward per
  /// maturity.
  #[cfg(feature = "quant")]
  pub fn predict_implied_vol_surface(
    &self,
    params: &[f32],
    spot: f64,
    forwards: &[f64],
  ) -> Result<stochastic_rs_quant::vol_surface::ImpliedVolSurface> {
    let n_k = self.spec.strikes.len();
    let n_t = self.spec.maturities.len();
    if forwards.len() != n_t {
      bail!("{} forwards for {n_t} maturities", forwards.len());
    }
    if !(spot.is_finite() && spot > 0.0) {
      bail!("spot must be finite and positive");
    }
    if forwards.iter().any(|f| !(f.is_finite() && *f > 0.0)) {
      bail!("forwards must be finite and positive");
    }
    let (strikes, order) = self.spec.ascending_strikes(spot);
    check_ascending("scaled strikes", &strikes)?;
    check_ascending("maturities", &self.spec.maturities)?;
    let pred = self.predict_surface(params)?;
    let ivs =
      Array2::<f64>::from_shape_fn((n_t, n_k), |(t, k)| f64::from(pred[t * n_k + order[k]]));
    Ok(
      stochastic_rs_quant::vol_surface::ImpliedVolSurface::from_iv_grid(
        strikes,
        self.spec.maturities.clone(),
        forwards.to_vec(),
        ivs,
      ),
    )
  }

  /// Each input row is one parameter vector and each output row a flattened surface.
  pub fn predict_surfaces(&self, params: &Array2<f32>) -> Result<Array2<f32>> {
    let scaler = self
      .output_scaler
      .as_ref()
      .ok_or_else(|| anyhow!("model is not trained or loaded (missing output scaler)"))?;

    if params.ncols() != self.spec.input_dim() {
      bail!("params width must equal input_dim");
    }

    let x_scaled = self.param_scaler.scale_array2(params)?;
    let xt = array2_to_tensor(&x_scaled, &self.device)?;
    let yt = self.model.forward(&xt)?;
    let y_scaled = yt.to_vec2::<f32>()?;
    let mut flat = Vec::with_capacity(params.nrows() * self.spec.output_dim());
    for row in y_scaled {
      flat.extend_from_slice(&row);
    }
    let arr = Array2::from_shape_vec((params.nrows(), self.spec.output_dim()), flat)?;
    scaler.inverse_transform(&arr)
  }

  /// Writes the model weights and their grid specification to the supplied directory.
  pub fn save<P: AsRef<Path>>(&self, dir: P) -> Result<()> {
    let scaler = self
      .output_scaler
      .as_ref()
      .ok_or_else(|| anyhow!("cannot save an untrained model (missing output scaler)"))?;
    let dir = dir.as_ref();
    fs::create_dir_all(dir).with_context(|| format!("failed to create directory {dir:?}"))?;

    self
      .varmap
      .save(dir.join(WEIGHTS_FILE))
      .with_context(|| format!("failed to save weights to {:?}", dir.join(WEIGHTS_FILE)))?;

    let meta = serialize_metadata(&self.spec, scaler);
    fs::write(dir.join(META_FILE), meta)
      .with_context(|| format!("failed to write metadata to {:?}", dir.join(META_FILE)))?;
    Ok(())
  }

  /// Restores the weights and grid specification on the requested device.
  pub fn load<P: AsRef<Path>>(expected_model_id: &str, dir: P, device: &Device) -> Result<Self> {
    let dir = dir.as_ref();
    let meta_path = dir.join(META_FILE);
    let content = fs::read_to_string(&meta_path)
      .with_context(|| format!("failed to read metadata from {meta_path:?}"))?;
    let parsed = parse_metadata(&content)?;

    let model_id = parsed
      .get("model_id")
      .ok_or_else(|| anyhow!("missing model_id in metadata"))?;
    if model_id != expected_model_id {
      bail!("metadata model_id '{model_id}' does not match expected '{expected_model_id}'");
    }

    let version = parse_usize_field(&parsed, "version")?;
    if version != FORMAT_VERSION {
      let note = if version < FORMAT_VERSION {
        "; it carries no grid, retrain or add it by hand"
      } else {
        ""
      };
      bail!("metadata is format {version}; this build reads only format {FORMAT_VERSION}{note}");
    }
    let hidden_dim = parse_usize_field(&parsed, "hidden_dim")?;
    let lb = parse_vec_field(&parsed, "param_lb")?;
    let ub = parse_vec_field(&parsed, "param_ub")?;
    let strikes = parse_f64_vec_field(&parsed, "strikes")?;
    let maturities = parse_f64_vec_field(&parsed, "maturities")?;
    let mean = parse_vec_field(&parsed, "surface_mean")?;
    let std = parse_vec_field(&parsed, "surface_std")?;

    let spec = StochVolModelSpec::new(model_id.clone(), hidden_dim, lb, ub, strikes, maturities)?;
    if mean.len() != spec.output_dim() || std.len() != spec.output_dim() {
      bail!("surface scaler metadata width does not match the grid");
    }

    let mut model = Self::build(spec, device)?;
    model.output_scaler = Some(StandardScaler { mean, std });
    model
      .varmap
      .load(dir.join(WEIGHTS_FILE))
      .with_context(|| format!("failed to load weights from {:?}", dir.join(WEIGHTS_FILE)))?;
    Ok(model)
  }
}

fn batch_rows(
  x: &Tensor,
  y: &Tensor,
  permutation: Option<&Tensor>,
  start: usize,
  len: usize,
) -> Result<(Tensor, Tensor)> {
  if let Some(indices) = permutation {
    let batch = indices.narrow(0, start, len)?;
    Ok((x.index_select(&batch, 0)?, y.index_select(&batch, 0)?))
  } else {
    Ok((x.narrow(0, start, len)?, y.narrow(0, start, len)?))
  }
}

#[cfg(test)]
mod tests;
