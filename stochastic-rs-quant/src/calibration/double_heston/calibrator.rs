use super::loss::DoubleHestonProblem;
use super::params::DoubleHestonParams;
use super::params::FOLD;
use super::params::room_in_box;
use crate::OptionQuote;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::least_squares::solve_in_box_with_restart_bound;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::validate_quotes;
use crate::pricing::heston::HestonParams;

/// Double-Heston fit to vanilla quotes by Levenberg–Marquardt on a central-difference Jacobian.
#[derive(Clone, Debug)]
pub struct DoubleHestonCalibrator {
  pub(super) s: f64,
  pub(super) r: f64,
  pub(super) q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// `None` starts from a fast factor (0.02, 3, 0.02, 0.3, −0.6) and a slow one
  /// (0.02, 0.5, 0.02, 0.15, −0.3), projected. From this default, an unregularized fit with
  /// fewer than ten quotes uses a smaller trust radius after repeated changes of active bounds.
  pub start: Option<DoubleHestonParams>,
  /// Levenberg–Marquardt knobs; `regularization` pulls the first factor's `(v0, κ, θ, σ, ρ)`, then
  /// the second's.
  pub options: CalibrationOptions,
}

impl DoubleHestonCalibrator {
  /// Panics unless `s` is finite and positive and `r`, `q` finite; `calibrate` checks the quotes.
  pub fn new(s: f64, r: f64, q: f64, quotes: Vec<OptionQuote>) -> Self {
    assert_spot_and_rates(s, r, q);
    Self {
      s,
      r,
      q,
      quotes,
      start: None,
      options: CalibrationOptions::default(),
    }
  }

  /// Spot price used to form forwards at each expiry.
  pub fn s(&self) -> f64 {
    self.s
  }

  /// Risk-free rate used for discounting.
  pub fn r(&self) -> f64 {
    self.r
  }

  /// Continuous dividend yield entering the forward price.
  pub fn q(&self) -> f64 {
    self.q
  }

  /// Panics unless both factors satisfy [`HestonParams::new`]. The fit starts from the projection
  /// onto the calibration box.
  pub fn with_start(mut self, start: DoubleHestonParams) -> Self {
    if let Some(reason) = start_violation(&start) {
      panic!("{reason}");
    }
    self.start = Some(start);
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }

  pub(super) fn start_and_restart_bound(
    &self,
    initial: Option<DoubleHestonParams>,
  ) -> (DoubleHestonParams, Option<f64>) {
    if let Some(start) = initial.or(self.start) {
      return (start, None);
    }
    // With fewer prices than parameters, large steps across the folds can spend the
    // budget switching active bounds. Start repeated solves at 10% of the scaled norm.
    let sparse = self.quotes.len() < FOLD.len();
    let anchored = self
      .options
      .regularization
      .as_ref()
      .is_some_and(|reg| reg.is_active());
    (
      Self::fallback_params(),
      (sparse && !anchored).then_some(0.1),
    )
  }

  fn fallback_params() -> DoubleHestonParams {
    DoubleHestonParams {
      first: HestonParams {
        v0: 0.02,
        kappa: 3.0,
        theta: 0.02,
        sigma: 0.3,
        rho: -0.6,
      },
      second: HestonParams {
        v0: 0.02,
        kappa: 0.5,
        theta: 0.02,
        sigma: 0.15,
        rho: -0.3,
      },
    }
    .projected()
  }
}

/// The first factor outside the Heston domain, named, in `HestonParams::new`'s words.
fn start_violation(start: &DoubleHestonParams) -> Option<String> {
  [("first", start.first), ("second", start.second)]
    .into_iter()
    .find_map(|(factor, params)| {
      params
        .violation()
        .map(|reason| format!("{factor} factor: {reason}"))
    })
}

impl crate::traits::Calibrator for DoubleHestonCalibrator {
  type Params = DoubleHestonParams;
  type Output = Calibrated<DoubleHestonParams>;
  type Error = QuantError;

  /// A start replaces `self.start`; `InvalidInput` unless its factors pass `HestonParams::new`,
  /// `Optimizer` when the fit cannot evaluate it, and the `CalibrationOptions` errors.
  fn calibrate(
    &self,
    initial: Option<DoubleHestonParams>,
  ) -> Result<Calibrated<DoubleHestonParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let (start, bound) = self.start_and_restart_bound(initial);
    if let Some(reason) = start_violation(&start) {
      return Err(QuantError::invalid("start", reason));
    }
    let lm = self.options.lm(true, FOLD.len())?;
    let mut solution = solve_in_box_with_restart_bound(
      DoubleHestonProblem::new(self, start),
      lm,
      room_in_box,
      bound,
    );
    let fitted = solution.problem();
    let params = fitted.effective_params();
    let model = fitted.compute_model_prices_for(&params);
    let (fitted, report) = solution.repriced(&model, |p| &p.market);
    report.calibrated(
      params,
      &fitted.market,
      &model,
      self.options.loss_metrics,
      fitted.trail.into_entries(),
    )
  }
}
