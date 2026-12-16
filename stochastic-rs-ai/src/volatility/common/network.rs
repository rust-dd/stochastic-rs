use anyhow::Result;
use anyhow::anyhow;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::VarBuilder;
use candle_nn::linear;
use ndarray::Array2;

pub(super) struct FeedForwardNet {
  dense1: Linear,
  dense2: Linear,
  dense3: Linear,
  out: Linear,
}

impl FeedForwardNet {
  pub(super) fn new(
    vs: VarBuilder,
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
  ) -> Result<Self> {
    let dense1 = linear(input_dim, hidden_dim, vs.pp("dense_1"))?;
    let dense2 = linear(hidden_dim, hidden_dim, vs.pp("dense_2"))?;
    let dense3 = linear(hidden_dim, hidden_dim, vs.pp("dense_3"))?;
    let out = linear(hidden_dim, output_dim, vs.pp("dense_4"))?;
    Ok(Self {
      dense1,
      dense2,
      dense3,
      out,
    })
  }

  fn hidden(&self, xs: &Tensor) -> candle_core::Result<[Tensor; 3]> {
    let a = self.dense1.forward(xs)?.elu(1.0)?;
    let b = self.dense2.forward(&a)?.elu(1.0)?;
    let c = self.dense3.forward(&b)?.elu(1.0)?;
    Ok([a, b, c])
  }

  /// Each row starts as one output's gradient. Applying the same three chain rules to all rows
  /// avoids building a separate backward graph for every quote.
  pub(super) fn forward_with_jacobian(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
    let [a, b, c] = self.hidden(x)?;
    let y = self.out.forward(&c)?;
    // For ELU with alpha = 1 the derivative at z is 1 + min(ELU(z), 0).
    let slope = |activation: Tensor| activation.detach().minimum(0_f32)? + 1.0;
    let layers = [
      (slope(c)?, self.dense3.weight().detach()),
      (slope(b)?, self.dense2.weight().detach()),
      (slope(a)?, self.dense1.weight().detach()),
    ];
    // One-row products preserve the reduction order of Candle's single-quote backward pass.
    let output = self.out.weight().detach();
    let rows = output.dim(0)?;
    let mut gradients = Vec::with_capacity(rows);
    for k in 0..rows {
      let mut g = output.narrow(0, k, 1)?;
      for (slope, weight) in &layers {
        g = g.mul(slope)?.matmul(weight)?;
      }
      gradients.push(g);
    }
    let jacobian = Tensor::cat(&gradients, 0)?;
    Ok((y, jacobian))
  }
}

impl Module for FeedForwardNet {
  fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
    self.out.forward(&self.hidden(xs)?[2])
  }
}

pub(super) fn array2_to_tensor(arr: &Array2<f32>, device: &Device) -> Result<Tensor> {
  let slice = arr
    .as_slice()
    .ok_or_else(|| anyhow!("Array2 must be contiguous"))?;
  Ok(Tensor::from_slice(
    slice,
    (arr.nrows(), arr.ncols()),
    device,
  )?)
}

pub(super) fn model_rmse(model: &FeedForwardNet, x: &Tensor, y: &Tensor) -> Result<f32> {
  let pred = model.forward(x)?.detach();
  let rmse = candle_nn::loss::mse(&pred, y)?.sqrt()?;
  Ok(rmse.to_scalar::<f32>()?)
}
