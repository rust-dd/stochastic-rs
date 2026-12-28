use anyhow::Result;
use anyhow::bail;
#[cfg(feature = "quant")]
use ndarray::ArrayView2;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;

/// Optimizer settings and the seeded split between training and validation.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TrainConfig<S: SeedExt = Deterministic> {
  /// Fraction of the observations held out of training.
  pub test_ratio: f32,
  /// Number of training examples per optimizer update.
  pub batch_size: usize,
  /// Bytes for device inputs, targets and permutation indices, excluding model and activations.
  pub device_data_budget_bytes: usize,
  /// Number of complete passes over the training observations.
  pub epochs: usize,
  /// Step scale passed to the optimizer.
  pub learning_rate: f64,
  /// Seed for the training split and shuffling.
  pub random_seed: S,
  /// Whether to permute the training observations between passes.
  pub shuffle: bool,
}

impl Default for TrainConfig {
  fn default() -> Self {
    Self {
      test_ratio: 0.15,
      batch_size: 32,
      device_data_budget_bytes: 64 * 1024 * 1024,
      epochs: 200,
      learning_rate: 1e-3,
      random_seed: Deterministic::new(42),
      shuffle: true,
    }
  }
}

impl<S: SeedExt> TrainConfig<S> {
  /// Sets the held-out fraction. Training accepts values in `[0, 1)`.
  #[must_use]
  pub fn with_test_ratio(mut self, test_ratio: f32) -> Self {
    self.test_ratio = test_ratio;
    self
  }

  /// Sets the number of examples per update. Training requires a nonzero batch size.
  #[must_use]
  pub fn with_batch_size(mut self, batch_size: usize) -> Self {
    self.batch_size = batch_size;
    self
  }

  /// Stream batches when the full data would exceed this budget. One batch must still fit.
  #[must_use]
  pub fn with_device_data_budget_bytes(mut self, bytes: usize) -> Self {
    self.device_data_budget_bytes = bytes;
    self
  }

  /// Sets the number of passes over the training data.
  #[must_use]
  pub fn with_epochs(mut self, epochs: usize) -> Self {
    self.epochs = epochs;
    self
  }

  /// Sets the optimizer's step scale.
  #[must_use]
  pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
    self.learning_rate = learning_rate;
    self
  }

  /// Each fit uses a snapshot of this source for the split and shuffling.
  #[must_use]
  pub fn with_random_seed<U: SeedExt>(self, random_seed: U) -> TrainConfig<U> {
    TrainConfig {
      test_ratio: self.test_ratio,
      batch_size: self.batch_size,
      device_data_budget_bytes: self.device_data_budget_bytes,
      epochs: self.epochs,
      learning_rate: self.learning_rate,
      random_seed,
      shuffle: self.shuffle,
    }
  }

  /// Chooses whether to shuffle the training examples between passes.
  #[must_use]
  pub fn with_shuffle(mut self, shuffle: bool) -> Self {
    self.shuffle = shuffle;
    self
  }
}

/// Training and held-out errors after one pass over the training set.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EpochMetrics {
  /// Position of this pass in the training history.
  pub epoch: usize,
  /// Training RMSE measured in standardized target units.
  pub train_rmse: f32,
  /// Held-out RMSE measured in standardized target units.
  pub val_rmse: f32,
}

/// Error history in training order.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TrainReport {
  /// Per-epoch metrics in training order.
  pub epochs: Vec<EpochMetrics>,
}

/// The contract of a surrogate: the parameter box and the strike-maturity grid its output is laid
/// out on.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct StochVolModelSpec {
  /// Identifier used to associate saved weights with the model specification.
  pub model_id: String,
  /// Number of hidden units per hidden layer.
  pub hidden_dim: usize,
  /// Lower bounds in the network's input coordinate order.
  pub param_lb: Vec<f32>,
  /// Upper bounds in the network's input coordinate order.
  pub param_ub: Vec<f32>,
  /// Strikes as `K / S0` in the network's column order (descending for the shipped Heston set).
  pub strikes: Vec<f64>,
  /// Maturities in years, strictly ascending; the output is maturity-major.
  pub maturities: Vec<f64>,
}

impl StochVolModelSpec {
  /// Validates the input box and price grid before associating them with the model.
  pub fn new(
    model_id: impl Into<String>,
    hidden_dim: usize,
    param_lb: Vec<f32>,
    param_ub: Vec<f32>,
    strikes: Vec<f64>,
    maturities: Vec<f64>,
  ) -> Result<Self> {
    Self::check_inputs(hidden_dim, &param_lb, &param_ub)?;
    Self::check_strikes(&strikes)?;
    Self::check_maturities(&maturities)?;
    Ok(Self {
      model_id: model_id.into(),
      hidden_dim,
      param_lb,
      param_ub,
      strikes,
      maturities,
    })
  }

  /// Changes the identifier used to associate saved weights with this specification.
  #[must_use]
  pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
    self.model_id = model_id.into();
    self
  }

  /// Sets the hidden layer width. A zero width is an error.
  pub fn with_hidden_dim(mut self, hidden_dim: usize) -> Result<Self> {
    Self::check_inputs(hidden_dim, &self.param_lb, &self.param_ub)?;
    self.hidden_dim = hidden_dim;
    Ok(self)
  }

  /// Replaces both sides of the parameter box together, allowing its dimension to change.
  /// Both vectors must be nonempty and finite, with one lower bound below each upper bound.
  pub fn with_param_bounds(mut self, param_lb: Vec<f32>, param_ub: Vec<f32>) -> Result<Self> {
    Self::check_inputs(self.hidden_dim, &param_lb, &param_ub)?;
    self.param_lb = param_lb;
    self.param_ub = param_ub;
    Ok(self)
  }

  /// Sets distinct, positive, finite strikes in the network's column order.
  pub fn with_strikes(mut self, strikes: Vec<f64>) -> Result<Self> {
    Self::check_strikes(&strikes)?;
    self.strikes = strikes;
    Ok(self)
  }

  /// Sets positive, finite maturities in strictly ascending order.
  pub fn with_maturities(mut self, maturities: Vec<f64>) -> Result<Self> {
    Self::check_maturities(&maturities)?;
    self.maturities = maturities;
    Ok(self)
  }

  fn check_inputs(hidden_dim: usize, param_lb: &[f32], param_ub: &[f32]) -> Result<()> {
    if param_lb.is_empty() || param_lb.len() != param_ub.len() {
      bail!("param_lb and param_ub must be non-empty and of equal length");
    }
    if hidden_dim == 0 {
      bail!("hidden_dim must be > 0");
    }
    for (i, (lb, ub)) in param_lb.iter().zip(param_ub).enumerate() {
      if !lb.is_finite() || !ub.is_finite() {
        bail!("parameter bounds must be finite");
      }
      if ub <= lb {
        bail!("param_ub[{i}] must be greater than param_lb[{i}]");
      }
    }
    Ok(())
  }

  fn check_strikes(strikes: &[f64]) -> Result<()> {
    if strikes.is_empty() || strikes.iter().any(|k| !k.is_finite() || *k <= 0.0) {
      bail!("strikes must be non-empty, finite and positive");
    }
    let mut sorted = strikes.to_vec();
    sorted.sort_by(f64::total_cmp);
    check_ascending("strikes", &sorted)
  }

  fn check_maturities(maturities: &[f64]) -> Result<()> {
    if maturities.is_empty() || maturities.iter().any(|t| !t.is_finite() || *t <= 0.0) {
      bail!("maturities must be non-empty, finite and positive");
    }
    check_ascending("maturities", maturities)
  }

  /// `Err` unless the grid is exactly `strikes` and `maturities`: a wrapper's own constants.
  pub(crate) fn ensure_grid(&self, strikes: &[f64], maturities: &[f64]) -> Result<()> {
    let owner = format!("the {} surrogate", self.model_id);
    for (axis, saved, own) in [
      ("strikes", &self.strikes[..], strikes),
      ("maturities", &self.maturities[..], maturities),
    ] {
      check_axis(axis, ("saved", saved), (&owner, own), 0.0)?;
    }
    Ok(())
  }

  /// The strikes times `spot`, ascending, and the network column each one sits in: ascending cell
  /// `(t, k)` is flat entry `t · n_k + order[k]`.
  #[cfg(feature = "quant")]
  pub(crate) fn ascending_strikes(&self, spot: f64) -> (Vec<f64>, Vec<usize>) {
    let mut order = (0..self.strikes.len()).collect::<Vec<usize>>();
    order.sort_by(|&a, &b| self.strikes[a].total_cmp(&self.strikes[b]));
    let strikes = order.iter().map(|&k| self.strikes[k] * spot).collect();
    (strikes, order)
  }

  /// `ivs` over the ascending `strikes` × `maturities`, in the network's flat order once both axes
  /// are this grid at `spot`.
  #[cfg(feature = "quant")]
  pub(crate) fn network_order(
    &self,
    strikes: &[f64],
    maturities: &[f64],
    ivs: ArrayView2<'_, f64>,
    spot: f64,
  ) -> Result<Vec<f64>> {
    if !(spot.is_finite() && spot > 0.0) {
      bail!("spot must be finite and positive, got {spot:?}");
    }
    let (grid_strikes, order) = self.ascending_strikes(spot);
    let owner = format!("the {} grid", self.model_id);
    for (axis, got, want) in [
      ("strikes", strikes, &grid_strikes[..]),
      ("maturities", maturities, &self.maturities[..]),
    ] {
      check_axis(axis, ("surface", got), (&owner, want), 1e-12)?;
    }
    let n_k = order.len();
    if ivs.dim() != (maturities.len(), n_k) {
      bail!(
        "the surface grid is {:?}, its axes give ({}, {n_k})",
        ivs.dim(),
        maturities.len()
      );
    }
    let mut market = vec![0.0; ivs.len()];
    for ((t, k), &iv) in ivs.indexed_iter() {
      market[t * n_k + order[k]] = iv;
    }
    Ok(market)
  }

  /// Number of model parameters expected in one input row.
  pub fn input_dim(&self) -> usize {
    self.param_lb.len()
  }

  /// Number of grid cells in one flattened surface.
  pub fn output_dim(&self) -> usize {
    self.strikes.len() * self.maturities.len()
  }
}

/// Finite and strictly ascending: what `ImpliedVolSurface::from_iv_grid` asserts of each axis.
pub(super) fn check_ascending(what: &str, values: &[f64]) -> Result<()> {
  if values.iter().any(|v| !v.is_finite()) || !values.windows(2).all(|w| w[0] < w[1]) {
    bail!("{what} must be finite and strictly ascending");
  }
  Ok(())
}

/// `Err` naming the axis, the first differing index and both values unless the axes match to
/// `rel_tol` relative; a NaN never matches.
fn check_axis(
  axis: &str,
  (got_label, got): (&str, &[f64]),
  (want_label, want): (&str, &[f64]),
  rel_tol: f64,
) -> Result<()> {
  if got.len() != want.len() {
    bail!(
      "{got_label} {axis} has {} entries, {want_label} has {}",
      got.len(),
      want.len()
    );
  }
  let off = (0..want.len()).find(|&i| {
    let within = (got[i] - want[i]).abs() <= rel_tol * want[i].abs();
    !within
  });
  match off {
    Some(i) => bail!(
      "{got_label} {axis}[{i}] is {:?}, {want_label}'s is {:?}",
      got[i],
      want[i]
    ),
    None => Ok(()),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn toy(strikes: Vec<f64>, maturities: Vec<f64>) -> Result<StochVolModelSpec> {
    StochVolModelSpec::new("toy", 8, vec![0.0], vec![1.0], strikes, maturities)
  }

  #[test]
  fn the_spec_carries_the_grid_and_derives_the_dimensions() {
    let spec = StochVolModelSpec::new(
      "toy",
      8,
      vec![0.0, 0.0],
      vec![1.0, 1.0],
      vec![1.1, 0.9, 1.0],
      vec![0.5, 1.0],
    )
    .unwrap();
    assert_eq!((spec.input_dim(), spec.output_dim()), (2, 6));
    assert_eq!(spec.strikes, vec![1.1, 0.9, 1.0]);
  }

  #[test]
  fn a_bad_grid_is_an_error() {
    assert!(toy(vec![], vec![0.5]).is_err());
    assert!(toy(vec![1.0, 1.0], vec![0.5]).is_err());
    assert!(toy(vec![1.0], vec![1.0, 0.5]).is_err());
    assert!(toy(vec![-1.0], vec![0.5]).is_err());
    assert!(toy(vec![f64::NAN], vec![0.5]).is_err());
    assert!(toy(vec![1.0], vec![]).is_err());
  }
}
