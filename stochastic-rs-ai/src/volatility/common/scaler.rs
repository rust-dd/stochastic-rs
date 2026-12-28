use anyhow::Result;
use anyhow::bail;
use ndarray::Array2;

#[derive(Clone, Debug)]
pub(super) struct BoundedScaler {
  lb: Vec<f32>,
  ub: Vec<f32>,
}

impl BoundedScaler {
  pub(super) fn new(lb: Vec<f32>, ub: Vec<f32>) -> Self {
    Self { lb, ub }
  }

  /// Half of the `j`-th parameter's range: the parameter-to-scaled-coordinate
  /// map is `(θ_j − centre_j) / half_range_j`, so this is `dθ_j / dx_j`.
  pub(super) fn half_range(&self, j: usize) -> f32 {
    0.5 * (self.ub[j] - self.lb[j])
  }

  pub(super) fn scale(&self, x: f32, j: usize) -> f32 {
    (x - 0.5 * (self.lb[j] + self.ub[j])) / self.half_range(j)
  }

  pub(super) fn scale_array2(&self, x: &Array2<f32>) -> Result<Array2<f32>> {
    if x.ncols() != self.lb.len() {
      bail!("input width mismatch for bounded scaling");
    }
    // Candle reads a row-major slice even when the input is a transposed or strided array.
    Ok(Array2::from_shape_fn(x.dim(), |(i, j)| {
      self.scale(x[[i, j]], j)
    }))
  }

  pub(super) fn scale_vector(&self, x: &[f32]) -> Result<Vec<f32>> {
    if x.len() != self.lb.len() {
      bail!("input length mismatch for bounded scaling");
    }
    let mut out = vec![0.0_f32; x.len()];
    for i in 0..x.len() {
      out[i] = self.scale(x[i], i);
    }
    Ok(out)
  }
}

#[derive(Clone, Debug)]
pub(super) struct StandardScaler {
  pub(super) mean: Vec<f32>,
  pub(super) std: Vec<f32>,
}

impl StandardScaler {
  pub(super) fn fit(data: &Array2<f32>, rows: &[usize]) -> Result<Self> {
    if rows.is_empty() || data.ncols() == 0 {
      bail!("cannot fit StandardScaler on empty matrix");
    }
    let mut mean = vec![0.0_f32; data.ncols()];
    let mut std = vec![0.0_f32; data.ncols()];
    for &i in rows {
      for (sum, &x) in mean.iter_mut().zip(data.row(i)) {
        *sum += x;
      }
    }
    for value in &mut mean {
      *value /= rows.len() as f32;
    }
    for &i in rows {
      for ((sum, &x), &center) in std.iter_mut().zip(data.row(i)).zip(&mean) {
        let d = x - center;
        *sum += d * d;
      }
    }
    for value in &mut std {
      if !value.is_finite() {
        bail!("surface scaling overflowed");
      }
      *value = (*value / rows.len() as f32).sqrt().max(1e-6);
    }
    Ok(Self { mean, std })
  }

  pub(super) fn scale(&self, x: f32, j: usize) -> f32 {
    (x - self.mean[j]) / self.std[j]
  }

  pub(super) fn inverse_transform(&self, mut data: Array2<f32>) -> Result<Array2<f32>> {
    if data.ncols() != self.mean.len() {
      bail!("input width mismatch for StandardScaler::inverse_transform");
    }
    for mut row in data.rows_mut() {
      for (j, value) in row.iter_mut().enumerate() {
        *value = *value * self.std[j] + self.mean[j];
      }
    }
    Ok(data)
  }
}
