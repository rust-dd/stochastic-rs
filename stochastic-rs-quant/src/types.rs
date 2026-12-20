//! Option taxonomy and calibration-loss types; the crate root re-exports each one.

use std::collections::HashMap;
use std::fmt::Display;

use crate::loss;

/// Call or put.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum OptionType {
  /// Right to buy at the strike.
  #[default]
  Call,
  /// Right to sell at the strike.
  Put,
}

/// A call and a put that one computation yields together.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CallPut {
  /// Value of the call side at the shared strike and expiry.
  pub call: f64,
  /// Value of the put side at the shared strike and expiry.
  pub put: f64,
}

impl CallPut {
  /// Pair the call and put values at one strike and expiry.
  pub const fn new(call: f64, put: f64) -> Self {
    Self { call, put }
  }
}

/// European or American exercise.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OptionStyle {
  /// Exercise allowed before or at expiration.
  American,
  /// Exercise restricted to expiration.
  #[default]
  European,
}

/// Moneyness bucket, from deep in the money to deep out of the money.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Moneyness {
  /// Exercise has substantial intrinsic value relative to the reference price.
  #[default]
  DeepInTheMoney,
  /// Exercise has positive intrinsic value.
  InTheMoney,
  /// Strike near the reference asset price.
  AtTheMoney,
  /// Exercise currently has no intrinsic value.
  OutOfTheMoney,
  /// A large favorable price move is needed for exercise to pay.
  DeepOutOfTheMoney,
}

impl Display for Moneyness {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Moneyness::DeepInTheMoney => write!(f, "Deep in the money"),
      Moneyness::InTheMoney => write!(f, "In the money"),
      Moneyness::AtTheMoney => write!(f, "At the money"),
      Moneyness::OutOfTheMoney => write!(f, "Out of the money"),
      Moneyness::DeepOutOfTheMoney => write!(f, "Deep out of the money"),
    }
  }
}

/// Individual loss metric selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LossMetric {
  /// Mean absolute difference between model and market prices.
  Mae,
  /// Mean squared pricing residual.
  Mse,
  /// Square root of the mean squared residual, in price units.
  Rmse,
  /// Mean signed market minus model error as a percentage of market.
  Mpe,
  /// Mean absolute error as a percentage of market.
  Mape,
  /// 100 times the mean squared relative error.
  Mspe,
  /// Root mean squared percentage error, computed as `sqrt(100 × Mspe)`.
  Rmspe,
  /// Mean model minus market residual divided by market.
  Mre,
  /// Mean relative error scaled by 100.
  Mrpe,
}

impl LossMetric {
  /// Metrics evaluated when a fit requests the complete set of loss measures.
  pub const ALL: &'static [Self] = &[
    Self::Mae,
    Self::Mse,
    Self::Rmse,
    Self::Mpe,
    Self::Mape,
    Self::Mspe,
    Self::Rmspe,
    Self::Mre,
    Self::Mrpe,
  ];

  fn compute(self, market: &[f64], model: &[f64]) -> f64 {
    match self {
      Self::Mae => loss::mae(market, model),
      Self::Mse => loss::mse(market, model),
      Self::Rmse => loss::rmse(market, model),
      Self::Mpe => loss::mpe(market, model),
      Self::Mape => loss::mape(market, model),
      Self::Mspe => loss::mspe(market, model),
      Self::Rmspe => loss::rmspe(market, model),
      Self::Mre => loss::mre(market, model),
      Self::Mrpe => loss::mrpe(market, model),
    }
  }
}

/// Holds calibration loss metrics as a `HashMap<LossMetric, f64>`.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct CalibrationLossScore {
  /// Error values keyed by the requested loss measures.
  pub scores: HashMap<LossMetric, f64>,
}

impl CalibrationLossScore {
  /// Compute all loss metrics.
  pub fn compute(market: &[f64], model: &[f64]) -> Self {
    Self::compute_selected(market, model, LossMetric::ALL)
  }

  /// Compute only the selected metrics.
  pub fn compute_selected(market: &[f64], model: &[f64], metrics: &[LossMetric]) -> Self {
    let scores = metrics
      .iter()
      .map(|&m| (m, m.compute(market, model)))
      .collect();
    Self { scores }
  }

  /// The metric's value, NaN when it was not computed; [`Self::try_get`] gives an `Option`.
  pub fn get(&self, metric: LossMetric) -> f64 {
    self.scores.get(&metric).copied().unwrap_or(f64::NAN)
  }

  /// The metric's value, `None` when the calibrator did not compute it.
  pub fn try_get(&self, metric: LossMetric) -> Option<f64> {
    self.scores.get(&metric).copied()
  }
}
