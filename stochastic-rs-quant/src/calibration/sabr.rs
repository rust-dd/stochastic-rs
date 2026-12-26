//! SABR fit to vanilla prices by Levenberg–Marquardt. A non-positive `s` panics in `new`; a
//! non-positive strike is `Err(InvalidQuote)`: unlike a caplet's rate, it has no shifted reading.
//!
//! $$
//! dF_t=\alpha_t F_t^\beta dW_t^1,\quad d\alpha_t=\nu\alpha_t dW_t^2,\ d\langle W^1,W^2\rangle_t=\rho dt
//! $$
//!
//! Reference: Hagan et al. (2002), Wilmott Mag., 84–108

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_distributions::RealExt;

use crate::OptionQuote;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::finite_or_nan;
use crate::calibration::least_squares::LeastSquaresProblem;
use crate::calibration::least_squares::Room;
use crate::calibration::least_squares::Trail;
use crate::calibration::least_squares::solve_in_box;
use crate::calibration::periodic_map;
use crate::calibration::periodic_slope;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::validate_quotes;
use crate::calibration::scale_columns;
use crate::calibration::stencil::derivative;
use crate::calibration::stencil::room;
use crate::calibration::stencil::step;
use crate::pricing::sabr::SabrParams;
use crate::pricing::sabr::SabrPricer;
use crate::pricing::sabr::forward_fx;
use crate::traits::ToModel;

const RHO_BOUND: f64 = 0.9999;
const ALPHA_MIN: f64 = 1e-6;
const NU_MIN: f64 = 1e-6;
const BOUNDS: [(f64, f64); 3] = [
  (ALPHA_MIN, f64::INFINITY),
  (NU_MIN, f64::INFINITY),
  (-RHO_BOUND, RHO_BOUND),
];
const DEFAULT_START: SabrParams = SabrParams {
  alpha: 0.2,
  beta: 1.0,
  rho: 0.0,
  nu: 0.8,
};

impl<D> ToModel for Calibrated<SabrParams, D> {
  type Model = SabrPricer;

  fn to_model(&self) -> SabrPricer {
    SabrPricer::new(self.params)
  }
}

impl SabrParams {
  /// Into the fit's box, `α = |α|` and `ν = |ν|` floored at `1e-6`; non-finite `β` or `ρ` gives NaN.
  pub fn project_in_place(&mut self) {
    self.alpha = self.alpha.abs().max_or_nan(ALPHA_MIN);
    self.beta = finite_or_nan(self.beta).clamp(0.0, 1.0);
    self.nu = self.nu.abs().max_or_nan(NU_MIN);
    self.rho = finite_or_nan(self.rho).clamp(-RHO_BOUND, RHO_BOUND);
  }

  /// Returns a copy projected onto the parameter bounds.
  pub fn projected(mut self) -> Self {
    self.project_in_place();
    self
  }
}

/// Lossless round-trip [α, β, ρ, ν]. Use `SabrParams::as_lm_vec` for the
/// 3-vec [α, ν, ρ] form the Levenberg-Marquardt solver operates on.
impl From<SabrParams> for Array1<f64> {
  fn from(p: SabrParams) -> Self {
    Array1::from_vec(vec![p.alpha, p.beta, p.rho, p.nu])
  }
}

/// Lossless round-trip from a 4-vec [α, β, ρ, ν]. Panics on a vector with
/// fewer than 4 elements (e.g. an LM 3-vec).
impl From<Array1<f64>> for SabrParams {
  fn from(v: Array1<f64>) -> Self {
    assert_eq!(
      v.len(),
      4,
      "SabrParams::from(Array1) expects 4 elements [alpha, beta, rho, nu], got {}",
      v.len()
    );
    SabrParams {
      alpha: v[0],
      beta: v[1],
      rho: v[2],
      nu: v[3],
    }
  }
}

impl SabrParams {
  /// `[α, ν, ρ]` for the LM optimiser, without the user-set CEV exponent `β`; the 4-vector
  /// [`From`]/[`Into`] round-trips losslessly.
  pub(crate) fn as_lm_vec(self) -> Array1<f64> {
    Array1::from_vec(vec![self.alpha, self.nu, self.rho])
  }
}

/// Levenberg–Marquardt fit of `(α, ν, ρ)` to vanilla quotes at the start's fixed `β`.
#[derive(Clone, Debug)]
pub struct SabrCalibrator {
  s: f64,
  r: f64,
  q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// `None` starts from `α = 0.2, β = 1, ρ = 0, ν = 0.8`.
  pub start: Option<SabrParams>,
  /// Levenberg–Marquardt knobs; `regularization` pulls Hagan's `(α, ρ, ν)`.
  pub options: CalibrationOptions,
}

impl SabrCalibrator {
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

  /// Panics unless `start` passes [`SabrParams::new`]; its `β` stays fixed through the fit.
  pub fn with_start(mut self, start: SabrParams) -> Self {
    self.start = Some(SabrParams::new(
      start.alpha,
      start.beta,
      start.rho,
      start.nu,
    ));
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

impl crate::traits::Calibrator for SabrCalibrator {
  type Params = SabrParams;
  type Output = Calibrated<SabrParams>;
  type Error = QuantError;

  /// A start replaces `self.start`; `InvalidInput` unless the one used passes `SabrParams::new`,
  /// `Optimizer` when the fit cannot evaluate it, and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<SabrParams>) -> Result<Calibrated<SabrParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let start = initial.or(self.start);
    if let Some(reason) = start.and_then(|start| start.violation()) {
      return Err(QuantError::invalid("start", reason));
    }
    let lm = self.options.lm(false, 3)?;
    let problem = SabrProblem {
      calibrator: self,
      market: self.quotes.iter().map(|quote| quote.price).collect(),
      forwards: self
        .quotes
        .iter()
        .map(|quote| forward_fx(self.s, quote.tau, self.r, self.q))
        .collect(),
      params: start.unwrap_or(DEFAULT_START).projected(),
      reflections: Array1::ones(3),
      trail: Trail::new(),
    };
    let mut solution = solve_in_box(problem, lm, room_in_box);
    let problem = solution.problem();
    let model = problem.model_prices(&problem.params);
    let (problem, report) = solution.repriced(&model, |p| &p.market);
    report.calibrated(
      problem.params,
      &problem.market,
      &model,
      self.options.loss_metrics,
      problem.trail.into_entries(),
    )
  }
}

/// Trial steps reflect at the two floors and both correlation bounds. The starting point
/// still uses the calibrator's public projection.
fn fold(x: ArrayView1<f64>) -> (Array1<f64>, Array1<f64>) {
  let mut point = x.to_owned();
  let mut slopes = Array1::ones(3);
  for j in 0..2 {
    let floor = BOUNDS[j].0;
    if x[j] < floor {
      point[j] = 2.0 * floor - x[j];
      slopes[j] = -1.0;
    }
  }
  point[2] = periodic_map(x[2], -RHO_BOUND, RHO_BOUND);
  slopes[2] = periodic_slope(x[2], -RHO_BOUND, RHO_BOUND);
  (point, slopes)
}

fn room_in_box(x: ArrayView1<f64>) -> Room {
  let (point, slopes) = fold(x);
  room(&point, &BOUNDS, slopes.view())
}

struct SabrProblem<'a> {
  calibrator: &'a SabrCalibrator,
  market: Vec<f64>,
  forwards: Vec<f64>,
  params: SabrParams,
  /// Slopes of the three folds in optimiser order (α, ν, ρ).
  reflections: Array1<f64>,
  trail: Trail<SabrParams>,
}

impl SabrProblem<'_> {
  /// NaN for parameters `SabrParams::new` refuses: the optimiser rejects the step, where a
  /// pricer built from them would panic.
  fn model_prices(&self, p: &SabrParams) -> Vec<f64> {
    if p.violation().is_some() {
      return vec![f64::NAN; self.market.len()];
    }
    let pricer = SabrPricer::new(*p);
    let SabrCalibrator { s, r, q, .. } = *self.calibrator;
    let quotes = self.calibrator.quotes.iter().zip(&self.forwards);
    quotes
      .map(|(quote, &f)| {
        pricer.price_at_forward(f, s, quote.strike, r, q, quote.tau, quote.option_type)
      })
      .collect()
  }

  fn residuals_for(&self, p: &SabrParams) -> Array1<f64> {
    let model = self.model_prices(p);
    Array1::from_iter(self.market.iter().zip(&model).map(|(m, q)| m - q))
  }

  /// `∂r/∂(α, ν, ρ)` at the projected point, each stencil inside the box; `scale` times the shared
  /// step.
  fn difference_jacobian(&self, scale: f64) -> Array2<f64> {
    let point = self.params.as_lm_vec();
    let mut jacobian = Array2::zeros((self.market.len(), point.len()));
    for (j, mut column) in jacobian.columns_mut().into_iter().enumerate() {
      let x = point[j];
      column.assign(&derivative(x, scale * step(x), BOUNDS[j], |value| {
        let mut moved = point.clone();
        moved[j] = value;
        let (alpha, nu, rho) = (moved[0], moved[1], moved[2]);
        let beta = self.params.beta;
        self.residuals_for(&SabrParams {
          alpha,
          beta,
          rho,
          nu,
        })
      }));
    }
    jacobian
  }
}

impl LeastSquaresProblem for SabrProblem<'_> {
  fn set_params(&mut self, x: ArrayView1<f64>) {
    let (point, slopes) = fold(x);
    self.reflections = slopes;
    self.params.alpha = point[0];
    self.params.nu = point[1];
    self.params.rho = point[2];
  }

  fn params(&self) -> Array1<f64> {
    self.params.as_lm_vec()
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let model = self.model_prices(&self.params);
    let residuals = Array1::from_iter(self.market.iter().zip(&model).map(|(m, q)| m - q));
    let options = &self.calibrator.options;
    self.trail.stage(
      options,
      &self.market,
      &model,
      &self.params,
      residuals.view(),
    );
    Some(residuals)
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let jacobian = self.difference_jacobian(1.0);
    Some(scale_columns(jacobian, self.reflections.view()))
  }

  fn accept(&mut self) {
    self.trail.accept();
  }

  /// Hagan's `(α, ρ, ν)`.
  fn natural_params(&self) -> Vec<f64> {
    vec![self.params.alpha, self.params.rho, self.params.nu]
  }

  /// The reorder from the optimiser's `(α, ν, ρ)` to Hagan's `(α, ρ, ν)`.
  fn natural_jacobian(&self) -> Array2<f64> {
    let order = ndarray::array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
    scale_columns(order, self.reflections.view())
  }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod regularization_tests;
