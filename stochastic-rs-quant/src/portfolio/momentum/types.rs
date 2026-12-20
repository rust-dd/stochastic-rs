//! Inputs and outputs of the momentum signals, weighting schemes and portfolio engine.

use crate::error::QuantError;
use crate::error::check_finite;

/// Generic model output contract for momentum and portfolio construction.
pub trait ModelEstimate {
  /// Asset identifier.
  fn ticker(&self) -> &str;
  /// Expected annualized return.
  fn annualized_return(&self) -> f64;
  /// Expected annualized volatility.
  fn implied_vol(&self) -> f64;
  /// Optional model label for diagnostics.
  fn model_label(&self) -> Option<&str> {
    None
  }

  /// Optional calibration/evaluation window.
  fn calibration_window(&self) -> Option<usize> {
    None
  }

  /// Optional model error metric (e.g. rolling MAPE).
  fn rolling_error(&self) -> Option<f64> {
    None
  }
}

/// Generic model estimate per asset used by public API consumers.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AssetModelEstimate {
  /// Asset identifier.
  pub ticker: String,
  /// Expected annualized return.
  pub annualized_return: f64,
  /// Expected annualized volatility.
  pub implied_vol: f64,
  /// Model label used for the estimate.
  pub model_label: String,
  /// Calibration/evaluation window.
  pub calibration_window: usize,
  /// Model error metric (e.g. rolling MAPE).
  pub rolling_error: f64,
}

impl AssetModelEstimate {
  /// Supply an asset forecast and the model diagnostics behind it.
  pub fn new(
    ticker: impl Into<String>,
    annualized_return: f64,
    implied_vol: f64,
    model_label: impl Into<String>,
    calibration_window: usize,
    rolling_error: f64,
  ) -> Self {
    Self {
      ticker: ticker.into(),
      annualized_return,
      implied_vol,
      model_label: model_label.into(),
      calibration_window,
      rolling_error,
    }
  }
}

impl ModelEstimate for AssetModelEstimate {
  fn ticker(&self) -> &str {
    &self.ticker
  }

  fn annualized_return(&self) -> f64 {
    self.annualized_return
  }

  fn implied_vol(&self) -> f64 {
    self.implied_vol
  }

  fn model_label(&self) -> Option<&str> {
    Some(&self.model_label)
  }

  fn calibration_window(&self) -> Option<usize> {
    Some(self.calibration_window)
  }

  fn rolling_error(&self) -> Option<f64> {
    Some(self.rolling_error)
  }
}

/// Computed momentum score and associated diagnostics.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MomentumScore {
  /// Asset identifier.
  pub ticker: String,
  /// Predicted annualized return.
  pub predicted_return: f64,
  /// Predicted annualized volatility.
  pub predicted_vol: f64,
  /// Risk-adjusted momentum score.
  pub momentum_score: f64,
  /// Model label used for this score.
  pub model_label: String,
  /// Calibration/evaluation window used for this score.
  pub calibration_window: usize,
  /// Generic model error metric associated with this score.
  pub model_error: f64,
}

impl MomentumScore {
  /// Supply a scored forecast for portfolio construction or decile analysis.
  pub fn new(
    ticker: impl Into<String>,
    predicted_return: f64,
    predicted_vol: f64,
    momentum_score: f64,
    model_label: impl Into<String>,
    calibration_window: usize,
    model_error: f64,
  ) -> Self {
    Self {
      ticker: ticker.into(),
      predicted_return,
      predicted_vol,
      momentum_score,
      model_label: model_label.into(),
      calibration_window,
      model_error,
    }
  }
}

/// Weighting policy inside long/short baskets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum WeightScheme {
  /// Allocates the same weight to each selected asset.
  #[default]
  Equal,
  /// Scales the allocation by each selected asset's score.
  ScoreWeighted,
}

impl std::str::FromStr for WeightScheme {
  type Err = QuantError;

  fn from_str(s: &str) -> Result<Self, Self::Err> {
    match s.to_lowercase().as_str() {
      "equal" | "eq" => Ok(Self::Equal),
      "score" | "score-weighted" | "scoreweighted" => Ok(Self::ScoreWeighted),
      _ => Err(QuantError::invalid(
        "weight scheme",
        format!("'{s}', expected one of equal, score-weighted"),
      )),
    }
  }
}

/// Long/short momentum portfolio output.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct MomentumPortfolio {
  /// Long allocations `(ticker, weight)`.
  pub long_positions: Vec<(String, f64)>,
  /// Short allocations `(ticker, abs_weight)`.
  pub short_positions: Vec<(String, f64)>,
  /// Expected portfolio return.
  pub expected_return: f64,
  /// Expected portfolio volatility.
  pub expected_vol: f64,
}

/// Decile aggregation of momentum scores.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DecileBucket {
  /// 1-based decile id.
  pub decile: usize,
  /// Tickers in the decile.
  pub tickers: Vec<String>,
  /// Mean predicted return in decile.
  pub avg_predicted_return: f64,
  /// Mean predicted volatility in decile.
  pub avg_predicted_vol: f64,
  /// Mean momentum score in decile.
  pub avg_momentum_score: f64,
}

/// Build-time options for momentum portfolio construction.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MomentumBuildConfig {
  /// Number of long names.
  pub long_n: usize,
  /// Number of short names.
  pub short_n: usize,
  /// Weighting scheme for both legs.
  pub weighting: WeightScheme,
  /// Optional target return to trigger optimizer-based build.
  pub target_return: Option<f64>,
}

impl Default for MomentumBuildConfig {
  fn default() -> Self {
    Self {
      long_n: 10,
      short_n: 0,
      weighting: WeightScheme::Equal,
      target_return: None,
    }
  }
}

impl MomentumBuildConfig {
  /// Choose how many of the highest ranked assets to buy.
  #[must_use]
  pub fn with_long_n(mut self, long_n: usize) -> Self {
    self.long_n = long_n;
    self
  }

  /// Choose how many of the lowest ranked assets to short. Zero disables the short basket.
  #[must_use]
  pub fn with_short_n(mut self, short_n: usize) -> Self {
    self.short_n = short_n;
    self
  }

  /// Choose how to allocate weights within each basket.
  #[must_use]
  pub fn with_weighting(mut self, weighting: WeightScheme) -> Self {
    self.weighting = weighting;
    self
  }

  /// Set the optimizer target or clear it with `None`. Panics on a non-finite return.
  #[must_use]
  pub fn with_target_return(mut self, target_return: Option<f64>) -> Self {
    if let Some(target_return) = target_return {
      check_finite("target_return", target_return);
    }
    self.target_return = target_return;
    self
  }
}
