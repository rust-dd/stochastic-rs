use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::AdamW;
use candle_nn::Module;
use candle_nn::Optimizer;
use candle_nn::ParamsAdamW;
use ndarray::Array2;
use rand::seq::SliceRandom;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::SimdRng;

use super::super::dataset::train_test_split_indices;
use super::super::network::FeedForwardNet;
use super::super::network::array2_to_tensor;
use super::super::scaler::BoundedScaler;
use super::super::scaler::StandardScaler;
use super::super::spec::EpochMetrics;
use super::super::spec::TrainConfig;
use super::super::spec::TrainReport;
use super::StochVolNn;
use super::batch_rows;

struct Data<'a> {
  params: &'a Array2<f32>,
  surfaces: &'a Array2<f32>,
  input: &'a BoundedScaler,
  output: &'a StandardScaler,
  device: &'a Device,
}

enum Batches<'a> {
  Resident(Tensor, Tensor),
  Streamed(&'a Data<'a>, &'a [usize]),
}

impl Data<'_> {
  fn upload(&self, rows: &[usize]) -> Result<(Tensor, Tensor)> {
    let x = Array2::from_shape_fn((rows.len(), self.params.ncols()), |(i, j)| {
      self.input.scale(self.params[[rows[i], j]], j)
    });
    let y = Array2::from_shape_fn((rows.len(), self.surfaces.ncols()), |(i, j)| {
      self.output.scale(self.surfaces[[rows[i], j]], j)
    });
    Ok((
      array2_to_tensor(&x, self.device)?,
      array2_to_tensor(&y, self.device)?,
    ))
  }

  fn batches<'a>(&'a self, rows: &'a [usize], resident: bool) -> Result<Batches<'a>> {
    if resident {
      let (x, y) = self.upload(rows)?;
      Ok(Batches::Resident(x, y))
    } else {
      Ok(Batches::Streamed(self, rows))
    }
  }
}

impl Batches<'_> {
  fn each(
    &self,
    size: usize,
    order: Option<&[i64]>,
    mut visit: impl FnMut(Tensor, Tensor) -> Result<()>,
  ) -> Result<()> {
    match self {
      Self::Resident(x, y) => {
        let n = x.dim(0)?;
        let permutation = order
          .map(|idx| Tensor::from_slice(idx, n, x.device()))
          .transpose()?;
        for start in (0..n).step_by(size) {
          let (xb, yb) = batch_rows(x, y, permutation.as_ref(), start, size.min(n - start))?;
          visit(xb, yb)?;
        }
      }
      Self::Streamed(data, rows) => {
        let mut selected = Vec::new();
        for (i, chunk) in rows.chunks(size).enumerate() {
          let indices = if let Some(order) = order {
            selected.clear();
            selected.extend(
              order[i * size..][..chunk.len()]
                .iter()
                .map(|&j| rows[j as usize]),
            );
            &selected[..]
          } else {
            chunk
          };
          let (xb, yb) = data.upload(indices)?;
          visit(xb, yb)?;
        }
      }
    }
    Ok(())
  }

  fn rmse(&self, model: &FeedForwardNet, size: usize) -> Result<f32> {
    let mut total = 0.0;
    let mut count = 0;
    self.each(size, None, |x, y| {
      let pred = model.forward(&x)?.detach();
      let squared_error = pred.sub(&y)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
      total += f64::from(squared_error);
      count += y.elem_count();
      Ok(())
    })?;
    let rmse = (total / count as f64).sqrt() as f32;
    if !rmse.is_finite() {
      bail!("non-finite RMSE during training");
    }
    Ok(rmse)
  }
}

impl StochVolNn {
  fn validate_training(
    &self,
    params: &Array2<f32>,
    surfaces: &Array2<f32>,
    config: &TrainConfig<impl SeedExt>,
  ) -> Result<()> {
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
    if config.epochs == 0 {
      bail!("epochs must be > 0");
    }
    if config.batch_size == 0 {
      bail!("batch_size must be > 0");
    }
    let rate = config.learning_rate as f32;
    if !(rate.is_finite() && rate > 0.0) {
      bail!("learning_rate must be finite and positive in f32");
    }
    if !(0.0..1.0).contains(&config.test_ratio) {
      bail!("test_ratio must be in [0,1)");
    }
    if !params.iter().chain(surfaces).all(|value| value.is_finite()) {
      bail!("params and surfaces must be finite");
    }
    Ok(())
  }

  pub(super) fn fit(
    &self,
    params: &Array2<f32>,
    surfaces: &Array2<f32>,
    config: &TrainConfig<impl SeedExt>,
  ) -> Result<(Self, TrainReport)> {
    self.validate_training(params, surfaces, config)?;
    let seed = config.random_seed.clone().reserve_seeds(1);
    let (train_idx, test_idx) =
      train_test_split_indices(params.nrows(), config.test_ratio, SimdRng::from_seed(seed));
    let n_train = train_idx.len();
    let row_bytes = (params.ncols() + surfaces.ncols()) * size_of::<f32>();
    let batch_bytes = config.batch_size.min(n_train.max(test_idx.len())) * row_bytes;
    if batch_bytes > config.device_data_budget_bytes {
      bail!("device_data_budget_bytes must hold one batch ({batch_bytes} bytes)");
    }
    // Shuffling a resident split needs one index per row and a separate gathered batch.
    let extra = if config.shuffle {
      n_train * size_of::<i64>() + batch_bytes
    } else {
      0
    };
    let resident = params.nrows() * row_bytes + extra <= config.device_data_budget_bytes;
    let scaler = StandardScaler::fit(surfaces, &train_idx)?;
    let data = Data {
      params,
      surfaces,
      input: &self.param_scaler,
      output: &scaler,
      device: &self.device,
    };
    let train = data.batches(&train_idx, resident)?;
    let test = data.batches(&test_idx, resident)?;
    let mut candidate = Self::build(self.spec.clone(), &self.device)?;
    {
      let vars = self
        .varmap
        .data()
        .lock()
        .map_err(|_| anyhow!("the variable map is poisoned"))?;
      candidate
        .varmap
        .set(vars.iter().map(|(name, v)| (name, v.as_tensor())))?;
    }
    let report = candidate.optimize(&train, &test, config, n_train, seed)?;
    candidate.output_scaler = Some(scaler);
    Ok((candidate, report))
  }

  fn optimize(
    &self,
    train: &Batches<'_>,
    test: &Batches<'_>,
    config: &TrainConfig<impl SeedExt>,
    n_train: usize,
    seed: u64,
  ) -> Result<TrainReport> {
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
      if config.shuffle {
        order.shuffle(&mut rng);
      }
      train.each(
        config.batch_size,
        config.shuffle.then_some(&order),
        |x, y| {
          let pred = self.model.forward(&x)?;
          let rmse = candle_nn::loss::mse(&pred, &y)?.sqrt()?;
          opt.backward_step(&rmse)?;
          Ok(())
        },
      )?;
      report.epochs.push(EpochMetrics {
        epoch,
        train_rmse: train.rmse(&self.model, config.batch_size)?,
        val_rmse: test.rmse(&self.model, config.batch_size)?,
      });
    }
    Ok(report)
  }
}
