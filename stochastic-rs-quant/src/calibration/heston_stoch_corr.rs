//! Heston stochastic-correlation calibration of `[κ_v, θ_v, σ_v, v₀, κ_r, μ_r, σ_r, ρ₀, ρ₂]` by
//! bounded Levenberg–Marquardt on relative price errors.
//!
//! Reference: Teng et al. (2016), Int. J. Theor. Appl. Finance 19(6), DOI 10.1142/S0219024916500333
//! Source: <https://github.com/tanasr/HestonStochCorr>

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use rayon::prelude::*;

use crate::OptionQuote;
use crate::QuantError;
use crate::calibration::Calibrated;
use crate::calibration::CalibrationOptions;
use crate::calibration::Knob;
use crate::calibration::least_squares::LeastSquaresProblem;
use crate::calibration::least_squares::LmOptions;
use crate::calibration::least_squares::PRICER_ACCURACY;
use crate::calibration::least_squares::Room;
use crate::calibration::least_squares::solve_in_box;
use crate::calibration::periodic_map;
use crate::calibration::periodic_slopes;
use crate::calibration::quote::assert_spot_and_rates;
use crate::calibration::quote::check_finite_start;
use crate::calibration::quote::validate_quotes;
use crate::calibration::scale_columns;
use crate::calibration::stencil;
use crate::loss;
use crate::pricing::heston_stoch_corr::HestonStochCorrPricer;
use crate::traits::ToModel;

/// Parameter bounds for HSCM calibration (matches Python repo).
pub(crate) const BOUNDS: [(f64, f64); 9] = [
  (0.01, 10.0),  // kappa_v
  (0.001, 1.0),  // theta_v
  (0.01, 2.0),   // sigma_v
  (0.001, 0.5),  // v0
  (0.01, 20.0),  // kappa_r
  (-0.99, 0.99), // mu_r
  (0.01, 2.0),   // sigma_r
  (-0.99, 0.99), // rho0
  (-0.99, 0.99), // rho2
];

/// A mild-skew, short-tenor SPX-style start in `HscmParams` order.
const DEFAULT_START: [f64; 9] = [2.0, 0.04, 0.3, 0.04, 5.0, -0.5, 0.2, -0.7, 0.3];

const NAMES: [&str; 9] = [
  "kappa_v", "theta_v", "sigma_v", "v0", "kappa_r", "mu_r", "sigma_r", "rho0", "rho2",
];

/// Calibrated parameter set for the Heston-stochastic-correlation model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HscmParams {
  /// Reversion speed of the variance factor.
  pub kappa_v: f64,
  /// Long-run variance level.
  pub theta_v: f64,
  /// Volatility of the variance process.
  pub sigma_v: f64,
  /// Initial variance of the asset.
  pub v0: f64,
  /// Reversion speed of the stochastic correlation.
  pub kappa_r: f64,
  /// Long-run level of the correlation process.
  pub mu_r: f64,
  /// Volatility of the correlation process.
  pub sigma_r: f64,
  /// Correlation at the start of the simulation.
  pub rho0: f64,
  /// Additional correlation coupling the stochastic factors.
  pub rho2: f64,
}

impl HscmParams {
  /// Pass `[kappa_v, theta_v, sigma_v, v0, kappa_r, mu_r, sigma_r, rho0, rho2]` in optimizer order.
  pub const fn new(values: [f64; 9]) -> Self {
    Self::from_values(&values)
  }

  fn values(&self) -> [f64; 9] {
    [
      self.kappa_v,
      self.theta_v,
      self.sigma_v,
      self.v0,
      self.kappa_r,
      self.mu_r,
      self.sigma_r,
      self.rho0,
      self.rho2,
    ]
  }

  const fn from_values(x: &[f64]) -> Self {
    Self {
      kappa_v: x[0],
      theta_v: x[1],
      sigma_v: x[2],
      v0: x[3],
      kappa_r: x[4],
      mu_r: x[5],
      sigma_r: x[6],
      rho0: x[7],
      rho2: x[8],
    }
  }
}

/// Through [`HestonStochCorrPricer::new`], so it panics where `new` does.
impl From<HscmParams> for HestonStochCorrPricer {
  fn from(p: HscmParams) -> Self {
    HestonStochCorrPricer::new(
      p.v0, p.kappa_v, p.theta_v, p.sigma_v, p.rho0, p.kappa_r, p.mu_r, p.sigma_r, p.rho2,
    )
  }
}

impl<D> ToModel for Calibrated<HscmParams, D> {
  type Model = HestonStochCorrPricer;

  fn to_model(&self) -> HestonStochCorrPricer {
    HestonStochCorrPricer::from(self.params.clone())
  }
}

struct Problem<'a> {
  calibrator: &'a HscmCalibrator,
  x: Array1<f64>,
  signs: Array1<f64>,
}

fn folded(x: ArrayView1<f64>) -> Array1<f64> {
  Array1::from_iter(
    x.iter()
      .zip(BOUNDS)
      .map(|(&v, (lo, hi))| periodic_map(v, lo, hi)),
  )
}

fn rooms(x: ArrayView1<f64>) -> Room {
  stencil::room(&folded(x), &BOUNDS, periodic_slopes(x, &BOUNDS).view())
}

impl Problem<'_> {
  fn errors(&self, x: &Array1<f64>) -> Array1<f64> {
    let cal = self.calibrator;
    let prices = cal.prices(&HscmParams::from_values(x.as_slice().unwrap()));
    Array1::from_iter(prices.into_iter().zip(&cal.quotes).map(|(price, quote)| {
      (price - quote.price) / quote.price.max(cal.s * 1e-8).max(f64::from_bits(1))
    }))
  }
}

impl LeastSquaresProblem for Problem<'_> {
  fn params(&self) -> Array1<f64> {
    self.x.clone()
  }

  fn set_params(&mut self, x: ArrayView1<f64>) {
    self.signs = periodic_slopes(x, &BOUNDS);
    self.x = folded(x);
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    self
      .x
      .iter()
      .all(|v| v.is_finite())
      .then(|| self.errors(&self.x))
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let mut jac = Array2::zeros((self.calibrator.quotes.len(), BOUNDS.len()));
    jac
      .axis_iter_mut(ndarray::Axis(1))
      .into_par_iter()
      .enumerate()
      .for_each(|(i, mut column)| {
        let mut x = self.x.clone();
        column.assign(&stencil::derivative(
          x[i],
          stencil::step(x[i]),
          BOUNDS[i],
          |v| {
            x[i] = v;
            self.errors(&x)
          },
        ));
      });
    Some(scale_columns(jac, self.signs.view()))
  }
}

/// Bounded least squares on price errors relative to the larger of the quote and
/// one hundred-millionth of spot. Loss metrics retain their original price units.
#[derive(Clone, Debug)]
pub struct HscmCalibrator {
  s: f64,
  r: f64,
  q: f64,
  /// Market observations entering the calibration objective.
  pub quotes: Vec<OptionQuote>,
  /// `None` starts from (2, 0.04, 0.3, 0.04, 5, −0.5, 0.2, −0.7, 0.3); a start is clamped to
  /// `BOUNDS`.
  pub start: Option<HscmParams>,
  /// Up to 500 LM iterations by default, with a relative tolerance of 1e-10.
  /// The separate residual budget is 1,000 evaluations. Custom patience, history
  /// and regularization are unsupported.
  pub options: CalibrationOptions,
}

impl HscmCalibrator {
  fn prices(&self, params: &HscmParams) -> Vec<f64> {
    HestonStochCorrPricer::from(params.clone()).prices_for(&self.quotes, self.s, self.r, self.q)
  }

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

  /// Panics unless every value of `start` is finite.
  pub fn with_start(mut self, start: HscmParams) -> Self {
    check_start(&start).unwrap_or_else(|e| panic!("{e}"));
    self.start = Some(start);
    self
  }

  /// Applies the supplied stopping criteria and calibration settings.
  pub fn with_options(mut self, options: CalibrationOptions) -> Self {
    self.options = options;
    self
  }
}

fn check_start(start: &HscmParams) -> Result<(), QuantError> {
  let fields = NAMES.into_iter().zip(start.values()).collect::<Vec<_>>();
  check_finite_start(&fields)
}

impl crate::traits::Calibrator for HscmCalibrator {
  type Params = HscmParams;
  type Output = Calibrated<HscmParams>;
  type Error = QuantError;

  /// A start replaces `self.start`; `InvalidInput` unless every value of it is finite, `Optimizer`
  /// when the objective there is not finite, and the `CalibrationOptions` errors.
  fn calibrate(&self, initial: Option<HscmParams>) -> Result<Calibrated<HscmParams>, QuantError> {
    validate_quotes(&self.quotes)?;
    let unread = [Knob::Patience, Knob::RecordHistory, Knob::Regularization];
    self.options.check(&unread)?;
    let start = initial.or_else(|| self.start.clone());
    if let Some(start) = &start {
      check_start(start)?;
    }
    let x_init = start
      .map_or(DEFAULT_START, |p| p.values())
      .iter()
      .zip(BOUNDS)
      .map(|(&v, (lower, upper))| v.clamp(lower, upper))
      .collect::<Vec<_>>();
    let problem = Problem {
      calibrator: self,
      x: Array1::from_vec(x_init),
      signs: Array1::ones(9),
    };
    let options = LmOptions {
      tolerance: self.options.tolerance.or(Some(1e-10)),
      max_iterations: self.options.max_iterations.or(Some(500)),
      pivoted_qr: self.quotes.len() >= BOUNDS.len(),
      ..LmOptions::default()
    };
    let mut solution = solve_in_box(problem, options, rooms);
    let fitted = solution.problem();
    let params = HscmParams::from_values(fitted.x.as_slice().unwrap());
    let market = self.quotes.iter().map(|q| q.price).collect::<Vec<_>>();
    let model = self.prices(&params);
    let (_, report) = solution.settled(loss::rmse(&market, &model), &market, PRICER_ACCURACY);
    report.calibrated(
      params,
      &market,
      &model,
      self.options.loss_metrics,
      Vec::new(),
    )
  }
}

#[cfg(test)]
mod tests;
