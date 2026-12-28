//! Levenberg–Marquardt fit of `F̃` on its exact Jacobian (§3.3 of "Deep learning volatility"):
//!
//! $$
//! \hat\theta = \arg\min_{\theta}\ \sum_{k}
//!   w_k^2\bigl(\tilde F(\theta)_k - \sigma^{\text{mkt}}_k\bigr)^2
//! $$
//!
//! Works in scaled box coordinates; a solution on the box edge is a warning rather than an answer.
//! Reference: Horvath et al. (2021), Quant. Finance 21(1), 11–27, DOI 10.1080/14697688.2020.1817974

use std::cell::OnceCell;
use std::fmt;

use anyhow::Result;
use anyhow::bail;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_quant::calibration::least_squares::LeastSquaresProblem;
use stochastic_rs_quant::calibration::least_squares::LmOptions;
use stochastic_rs_quant::calibration::least_squares::solve;
use stochastic_rs_quant::calibration::rbergomi::RBergomiParams;
use stochastic_rs_quant::calibration::rbergomi::RBergomiXi0;
use stochastic_rs_quant::pricing::fourier::HestonFourier;
use stochastic_rs_quant::pricing::heston::HestonParams;
use stochastic_rs_quant::pricing::rbergomi::RBergomiPricer;
use stochastic_rs_quant::traits::CalibrationResult;
use stochastic_rs_quant::traits::Calibrator;
use stochastic_rs_quant::traits::RealExt;
use stochastic_rs_quant::traits::ToModel;
use stochastic_rs_quant::vol_surface::ImpliedVolSurface;

use crate::volatility::common::StochVolNn;
use crate::volatility::heston::HestonNn;
use crate::volatility::rbergomi::RBergomiNn;

/// An f32 network's relative accuracy: its exact fits read `2.1e-7` of the quotes' root mean
/// square or less, and a stop `1e-5` of the training box short of one reads `8.5e-6` or more.
const SURROGATE_ACCURACY: f64 = 8.0 * f32::EPSILON as f64;

/// A trained surrogate the calibrator can differentiate: anything that wraps
/// a [`StochVolNn`].
pub trait SurrogateModel {
  /// The network behind the model.
  fn nn(&self) -> &StochVolNn;
}

impl SurrogateModel for StochVolNn {
  fn nn(&self) -> &StochVolNn {
    self
  }
}

/// Result of a surrogate calibration in the network's own parameter order.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SurrogateCalibrationResult {
  /// Calibrated parameters, in the surrogate's input order and units.
  pub params: Vec<f64>,
  /// Unweighted root-mean-square implied-volatility error on the grid.
  pub rmse: f64,
  /// Largest absolute implied-volatility error on the grid.
  pub max_error: f64,
  /// Whether the fitted surface is stationary or reprices the market within network accuracy.
  pub converged: bool,
  /// Whether every parameter lies inside the training box.
  pub in_bounds: bool,
  /// Residual evaluations for the solve and any final first-order check.
  pub evaluations: usize,
  /// The optimiser's termination reason.
  pub message: String,
}

impl CalibrationResult for SurrogateCalibrationResult {
  type Params = Vec<f64>;
  fn rmse(&self) -> f64 {
    self.rmse
  }

  fn converged(&self) -> bool {
    self.converged
  }

  fn params(&self) -> Vec<f64> {
    self.params.clone()
  }

  fn iterations(&self) -> Option<usize> {
    Some(self.evaluations)
  }

  fn message(&self) -> Option<&str> {
    Some(&self.message)
  }

  fn max_error(&self) -> Option<f64> {
    Some(self.max_error)
  }
}

/// Levenberg–Marquardt calibration of a surrogate to market implied vols on its grid.
pub struct SurrogateCalibrator<'m, M: SurrogateModel> {
  model: &'m M,
  market: Vec<f64>,
  weights: Vec<f64>,
  initial: Option<Vec<f64>>,
  tolerance: f64,
  patience: usize,
}

impl<M: SurrogateModel> fmt::Debug for SurrogateCalibrator<'_, M> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("SurrogateCalibrator")
      .field("grid_points", &self.market.len())
      .field("tolerance", &self.tolerance)
      .field("patience", &self.patience)
      .finish_non_exhaustive()
  }
}

impl<M: SurrogateModel> Clone for SurrogateCalibrator<'_, M> {
  fn clone(&self) -> Self {
    Self {
      market: self.market.clone(),
      weights: self.weights.clone(),
      initial: self.initial.clone(),
      ..*self
    }
  }
}

impl<'m, M: SurrogateModel> SurrogateCalibrator<'m, M> {
  /// `market` flat in the network's order, maturity-major with columns in the spec's `strikes`
  /// order (descending for Heston), finite; [`Self::from_surface`] takes the ascending grid.
  pub fn new(model: &'m M, market: Vec<f64>) -> Result<Self> {
    let dim = model.nn().spec().output_dim();
    if market.len() != dim {
      bail!(
        "market surface has {} entries, the surrogate grid has {dim}",
        market.len()
      );
    }
    if market.iter().any(|v| !v.is_finite()) {
      bail!("market surface contains a non-finite value");
    }
    Ok(Self {
      model,
      market,
      weights: vec![1.0; dim],
      initial: None,
      tolerance: 1e-10,
      patience: 200,
    })
  }

  /// `surface` as `predict_implied_vol_surface` lays it out at `spot`, strikes ascending; `Err`
  /// naming the axis, the index and both values unless each axis is the grid's to 1e-12 relative.
  pub fn from_surface(model: &'m M, surface: &ImpliedVolSurface, spot: f64) -> Result<Self> {
    let market = model.nn().spec().network_order(
      surface.strikes(),
      surface.maturities(),
      surface.ivs().view(),
      spot,
    )?;
    Self::new(model, market)
  }

  /// Finite non-negative weights in network order. At least one quote must have positive weight.
  pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
    if weights.len() != self.market.len() {
      bail!(
        "{} weights for {} grid points",
        weights.len(),
        self.market.len()
      );
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
      bail!("weights must be finite and non-negative");
    }
    if !weights.iter().any(|w| *w > 0.0) {
      bail!("at least one weight must be positive");
    }
    self.weights = weights;
    Ok(self)
  }

  /// Starting point in parameter units; the box centre otherwise.
  pub fn with_initial(mut self, initial: Vec<f64>) -> Result<Self> {
    if initial.len() != self.model.nn().spec().input_dim() {
      bail!(
        "{} initial values for {} parameters",
        initial.len(),
        self.model.nn().spec().input_dim()
      );
    }
    self.initial = Some(initial);
    Ok(self)
  }

  /// Levenberg–Marquardt `ftol`/`xtol`/`gtol`, all set to `tolerance`.
  pub fn with_tolerance(mut self, tolerance: f64) -> Self {
    self.tolerance = tolerance;
    self
  }

  /// Maximum number of residual evaluations.
  pub fn with_patience(mut self, patience: usize) -> Self {
    self.patience = patience;
    self
  }

  fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
    let spec = self.model.nn().spec();
    (
      spec.param_lb.iter().map(|&v| v as f64).collect(),
      spec.param_ub.iter().map(|&v| v as f64).collect(),
    )
  }

  /// Runs the calibration from `initial` (parameter units), or from the
  /// builder's starting point, or from the box centre.
  pub fn run(&self, initial: Option<Vec<f64>>) -> Result<SurrogateCalibrationResult> {
    let (lb, ub) = self.bounds();
    let n = lb.len();
    let start = initial.or_else(|| self.initial.clone());
    if let Some(s) = &start
      && s.len() != n
    {
      bail!("{} initial values for {n} parameters", s.len());
    }
    let x0 = Array1::from_iter((0..n).map(|j| match &start {
      Some(s) => ((s[j] - 0.5 * (lb[j] + ub[j])) / (0.5 * (ub[j] - lb[j]))).clamp(-1.0, 1.0),
      None => 0.0,
    }));
    let problem = Problem {
      model: self.model,
      market: &self.market,
      weights: &self.weights,
      lb,
      ub,
      x: x0,
      cache: OnceCell::new(),
    };
    let mut options = LmOptions::default();
    options.tolerance = Some(self.tolerance);
    options.patience = self.patience;
    options.pivoted_qr = true;
    let mut solution = solve(problem, options);
    let problem = solution.problem();
    let (surface, _) = problem
      .evaluate()
      .ok_or_else(|| anyhow::anyhow!("the surrogate could not be evaluated at the solution"))?;
    let errors: Vec<f64> = surface
      .iter()
      .zip(&self.market)
      .map(|(&f, &m)| f as f64 - m)
      .collect();
    let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
    let max_error = errors
      .iter()
      .fold(0.0_f64, |acc, e| acc.max_or_nan(e.abs()));
    let in_bounds = problem.x.iter().all(|x| x.abs() <= 1.0 + 1e-9);
    let (problem, report) = solution.settled(rmse, &self.market, SURROGATE_ACCURACY);
    Ok(SurrogateCalibrationResult {
      params: problem.theta().iter().map(|&t| t as f64).collect(),
      rmse,
      max_error,
      converged: report.converged,
      in_bounds,
      evaluations: report.evaluations,
      message: report.message().to_owned(),
    })
  }
}

impl<M: SurrogateModel> Calibrator for SurrogateCalibrator<'_, M> {
  type Params = Vec<f64>;
  type Output = SurrogateCalibrationResult;
  type Error = anyhow::Error;

  fn calibrate(&self, initial: Option<Vec<f64>>) -> Result<SurrogateCalibrationResult> {
    self.run(initial)
  }
}

/// The least-squares problem in scaled coordinates; it caches the network evaluation per point
/// because the optimiser asks for residuals and Jacobian separately.
struct Problem<'m, M: SurrogateModel> {
  model: &'m M,
  market: &'m [f64],
  weights: &'m [f64],
  lb: Vec<f64>,
  ub: Vec<f64>,
  x: Array1<f64>,
  cache: OnceCell<(Vec<f32>, Array2<f32>)>,
}

impl<M: SurrogateModel> Problem<'_, M> {
  fn theta(&self) -> Vec<f32> {
    (0..self.lb.len())
      .map(|j| {
        (0.5 * (self.lb[j] + self.ub[j]) + 0.5 * (self.ub[j] - self.lb[j]) * self.x[j]) as f32
      })
      .collect()
  }

  fn evaluate(&self) -> Option<&(Vec<f32>, Array2<f32>)> {
    if let Some(cached) = self.cache.get() {
      return Some(cached);
    }
    let value = self
      .model
      .nn()
      .predict_surface_with_jacobian(&self.theta())
      .ok()?;
    if value.0.iter().any(|v| !v.is_finite()) || value.1.iter().any(|v| !v.is_finite()) {
      return None;
    }
    Some(self.cache.get_or_init(|| value))
  }
}

impl<M: SurrogateModel> LeastSquaresProblem for Problem<'_, M> {
  fn set_params(&mut self, x: ArrayView1<f64>) {
    self.x.assign(&x);
    self.cache.take();
  }

  fn params(&self) -> Array1<f64> {
    self.x.clone()
  }

  fn residuals(&mut self) -> Option<Array1<f64>> {
    let (surface, _) = self.evaluate()?;
    Some(Array1::from_iter(
      surface
        .iter()
        .zip(self.market)
        .zip(self.weights)
        .map(|((&f, &m), &w)| w * (f as f64 - m)),
    ))
  }

  fn jacobian(&self) -> Option<Array2<f64>> {
    let (_, jacobian) = self.evaluate()?;
    let (rows, cols) = jacobian.dim();
    Some(Array2::from_shape_fn((rows, cols), |(k, j)| {
      self.weights[k] * jacobian[(k, j)] as f64 * 0.5 * (self.ub[j] - self.lb[j])
    }))
  }
}

/// The Heston surrogate's input order `[v0, ρ, σ, θ, κ]` as quant's
/// [`HestonParams`].
pub fn heston_params_from_surrogate(v: &[f64]) -> HestonParams {
  HestonParams::from_array([v[0], v[4], v[3], v[2], v[1]])
}

/// Quant's [`HestonParams`] in the Heston surrogate's input order.
pub fn heston_params_to_surrogate(p: &HestonParams) -> Vec<f64> {
  vec![p.v0(), p.rho(), p.sigma(), p.theta(), p.kappa()]
}

/// Quant's [`RBergomiParams`] with a flat ξ₀ from the surrogate's input order `[ξ₀, η, ρ, H]`,
/// which its training box shows: `[0.01, 0.16]`, `[0.3, 4]`, `[−0.95, −0.1]`, `[0.025, 0.5]`.
pub fn rbergomi_params_from_surrogate(v: &[f64]) -> RBergomiParams {
  RBergomiParams::new(v[3], v[2], v[1], RBergomiXi0::Constant(v[0]))
}

/// Quant's [`RBergomiParams`] in the rough Bergomi surrogate's input order; a non-constant
/// forward-variance curve enters by its value at `t = 0`, the flat-ξ₀ surrogate's only shape.
pub fn rbergomi_params_to_surrogate(p: &RBergomiParams) -> Vec<f64> {
  let xi0 = match &p.xi0 {
    RBergomiXi0::Constant(v) => *v,
    other => other.value(0.0),
  };
  vec![xi0, p.eta, p.rho, p.hurst]
}

/// Heston calibration on the [`HestonNn`] surrogate, producing
/// [`HestonParams`] and a [`HestonFourier`] pricer.
#[derive(Clone, Debug)]
pub struct HestonSurrogateCalibrator<'m> {
  inner: SurrogateCalibrator<'m, HestonNn>,
}

/// [`HestonSurrogateCalibrator`]'s output.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonSurrogateResult {
  /// Heston parameters recovered from the fitted network inputs.
  pub params: HestonParams,
  /// Fitted input vector, aggregate errors and solver diagnostics.
  pub fit: SurrogateCalibrationResult,
}

impl<'m> HestonSurrogateCalibrator<'m> {
  /// `market` flat in the network's order, whose columns descend in strike.
  pub fn new(model: &'m HestonNn, market: Vec<f64>) -> Result<Self> {
    Ok(Self {
      inner: SurrogateCalibrator::new(model, market)?,
    })
  }

  /// Matches the market surface to the network grid using spot. Mismatched grids return an error.
  pub fn from_surface(model: &'m HestonNn, surface: &ImpliedVolSurface, spot: f64) -> Result<Self> {
    Ok(Self {
      inner: SurrogateCalibrator::from_surface(model, surface, spot)?,
    })
  }

  /// Supply weights by maturity and then by descending strike, including after `from_surface`.
  pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
    self.inner = self.inner.with_weights(weights)?;
    Ok(self)
  }

  /// Sets the objective, step and gradient tolerances together.
  pub fn with_tolerance(mut self, tolerance: f64) -> Self {
    self.inner = self.inner.with_tolerance(tolerance);
    self
  }

  /// Sets the residual evaluation budget for the fit.
  pub fn with_patience(mut self, patience: usize) -> Self {
    self.inner = self.inner.with_patience(patience);
    self
  }
}

impl CalibrationResult for HestonSurrogateResult {
  type Params = HestonParams;
  fn rmse(&self) -> f64 {
    self.fit.rmse
  }

  fn converged(&self) -> bool {
    self.fit.converged
  }

  fn params(&self) -> HestonParams {
    self.params
  }

  fn iterations(&self) -> Option<usize> {
    Some(self.fit.evaluations)
  }

  fn message(&self) -> Option<&str> {
    Some(&self.fit.message)
  }

  fn max_error(&self) -> Option<f64> {
    Some(self.fit.max_error)
  }
}

impl ToModel for HestonSurrogateResult {
  type Model = HestonFourier;
  fn to_model(&self) -> HestonFourier {
    self.params.to_model()
  }
}

impl Calibrator for HestonSurrogateCalibrator<'_> {
  type Params = HestonParams;
  type Output = HestonSurrogateResult;
  type Error = anyhow::Error;

  fn calibrate(&self, initial: Option<HestonParams>) -> Result<HestonSurrogateResult> {
    let fit = self
      .inner
      .run(initial.as_ref().map(heston_params_to_surrogate))?;
    let params = fitted_heston_params(&fit)?;
    Ok(HestonSurrogateResult { params, fit })
  }
}

/// The scaled coordinates are unbounded, so a fit can leave the Heston domain that
/// `to_model` would panic on.
fn fitted_heston_params(fit: &SurrogateCalibrationResult) -> Result<HestonParams> {
  let params = heston_params_from_surrogate(&fit.params);
  match params.violation() {
    Some(reason) => Err(anyhow::anyhow!("the fit left the Heston domain: {reason}")),
    None => Ok(params),
  }
}

/// Rough Bergomi calibration on the [`RBergomiNn`] surrogate, producing
/// [`RBergomiParams`] and an [`RBergomiPricer`].
#[derive(Clone, Debug)]
pub struct RBergomiSurrogateCalibrator<'m> {
  inner: SurrogateCalibrator<'m, RBergomiNn>,
}

/// [`RBergomiSurrogateCalibrator`]'s output.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RBergomiSurrogateResult {
  /// Rough Bergomi parameters recovered from the fitted network inputs.
  pub params: RBergomiParams,
  /// Fitted input vector, aggregate errors and solver diagnostics.
  pub fit: SurrogateCalibrationResult,
}

impl<'m> RBergomiSurrogateCalibrator<'m> {
  /// Accepts a flattened market grid in the network’s strike and maturity order.
  pub fn new(model: &'m RBergomiNn, market: Vec<f64>) -> Result<Self> {
    Ok(Self {
      inner: SurrogateCalibrator::new(model, market)?,
    })
  }

  /// Matches the market surface to the network grid using spot. Mismatched grids return an error.
  pub fn from_surface(
    model: &'m RBergomiNn,
    surface: &ImpliedVolSurface,
    spot: f64,
  ) -> Result<Self> {
    Ok(Self {
      inner: SurrogateCalibrator::from_surface(model, surface, spot)?,
    })
  }

  /// Weights each residual in maturity-major network order, including after `from_surface`.
  pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
    self.inner = self.inner.with_weights(weights)?;
    Ok(self)
  }

  /// Sets the objective, step and gradient tolerances together.
  pub fn with_tolerance(mut self, tolerance: f64) -> Self {
    self.inner = self.inner.with_tolerance(tolerance);
    self
  }

  /// Sets the residual evaluation budget for the fit.
  pub fn with_patience(mut self, patience: usize) -> Self {
    self.inner = self.inner.with_patience(patience);
    self
  }
}

impl CalibrationResult for RBergomiSurrogateResult {
  type Params = RBergomiParams;
  fn rmse(&self) -> f64 {
    self.fit.rmse
  }

  fn converged(&self) -> bool {
    self.fit.converged
  }

  fn params(&self) -> RBergomiParams {
    self.params.clone()
  }

  fn iterations(&self) -> Option<usize> {
    Some(self.fit.evaluations)
  }

  fn message(&self) -> Option<&str> {
    Some(&self.fit.message)
  }

  fn max_error(&self) -> Option<f64> {
    Some(self.fit.max_error)
  }
}

impl ToModel for RBergomiSurrogateResult {
  type Model = RBergomiPricer;
  fn to_model(&self) -> RBergomiPricer {
    RBergomiPricer::new(self.params.clone())
  }
}

impl Calibrator for RBergomiSurrogateCalibrator<'_> {
  type Params = RBergomiParams;
  type Output = RBergomiSurrogateResult;
  type Error = anyhow::Error;

  fn calibrate(&self, initial: Option<RBergomiParams>) -> Result<RBergomiSurrogateResult> {
    let fit = self
      .inner
      .run(initial.as_ref().map(rbergomi_params_to_surrogate))?;
    Ok(RBergomiSurrogateResult {
      params: rbergomi_params_from_surrogate(&fit.params),
      fit,
    })
  }
}

#[cfg(test)]
mod tests;
