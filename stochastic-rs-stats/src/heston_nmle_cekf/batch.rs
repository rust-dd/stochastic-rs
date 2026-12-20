//! The damped, alternating batch estimator: filter the series, refresh the parameters, repeat.
//! Wang et al.'s Table 1 refits at each step of one pass; the passes, damping and cap are added.

use ndarray::Array1;
use ndarray::ArrayView1;

use super::BATCH_RHO_MAX;
use super::EPS;
use super::HestonNmleCekfParams;
use super::filter::HestonCekfConsistencyBounds;
use super::filter::HestonCekfCorrection;
use super::filter::HestonCekfFilterConfig;
use super::filter::HestonCekfPositiveStatePolicy;
use super::filter::assert_finite;
use super::filter::assert_noise;
use super::filter::assert_nonnegative;
use super::filter::assert_positive;
use super::filter::filter_heston_cekf_batch;
use super::filter::validate_parameters;
use super::filter::validate_prices;
use crate::StatsError;
use crate::heston_mle::HestonMleFit;
use crate::heston_mle::fit_heston_nmle_with_delta;
use crate::optim::SolverStop;
use crate::optim::certificate::Stop;
use crate::traits::RealExt;

/// Configuration of the batch estimator: `r` finite; `delta`, `tol`, `initial_v0`, `initial_p0`
/// finite, positive; `max_iters > 0`; `q11, q22 >= 0` with `q11 q22 >= q12²`; bounds non-negative.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HestonNmleCekfConfig {
  /// Risk-free rate in the observation equation.
  pub r: f64,
  /// Time between successive observations, in years.
  pub delta: f64,
  /// Iteration budget for estimating the model parameters.
  pub max_iters: usize,
  /// The bar on the distance left that [`HestonNmleCekfFit::converged`] estimates: a share of
  /// `kappa`, `theta` and `sigma`, absolute for `rho`.
  pub tol: f64,
  /// The refit's weight in each blend, in `[0, 1]`.
  pub param_damping: f64,
  /// Initial variance supplied to the filter.
  pub initial_v0: f64,
  /// Initial covariance of the filtering error.
  pub initial_p0: f64,
  /// The first iterate: positive `kappa`, `theta` and `sigma`, and `rho` in `[-0.9999, 0.9999]`,
  /// the bound every iterate's `rho` is held in.
  pub initial_params: HestonNmleCekfParams,
  /// First diagonal element of the noise covariance.
  pub q11: f64,
  /// Cross term of the noise covariance.
  pub q12: f64,
  /// Second diagonal element of the noise covariance.
  pub q22: f64,
  /// How the covariance step is corrected; the default rebuilds the bounds from each iterate.
  pub correction: HestonNmleCekfCorrection,
}

/// How the batch estimator corrects the EKF covariance step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum HestonNmleCekfCorrection {
  /// The plain EKF covariance equations.
  Traditional,
  /// Consistent-EKF terms bounded by each iterate's own coefficients: no prior-bound guarantee.
  #[default]
  IterateBounds,
  /// Consistent-EKF terms against prior bounds over the admissible set: initial parameters outside
  /// them panic, and a refreshed iterate outside them is `Err(Numerical)` at "consistency bounds".
  PriorBounds(HestonCekfConsistencyBounds),
}

impl Default for HestonNmleCekfConfig {
  fn default() -> Self {
    Self {
      r: 0.0,
      delta: 1.0 / 252.0,
      max_iters: 12,
      tol: 1e-6,
      param_damping: 0.7,
      initial_v0: 0.04,
      initial_p0: 0.1,
      initial_params: HestonNmleCekfParams::default(),
      q11: 1.0,
      q12: 0.0,
      q22: 1.0,
      correction: HestonNmleCekfCorrection::IterateBounds,
    }
  }
}

impl HestonNmleCekfConfig {
  /// Sets the risk-free rate in the observation equation. Panics unless `r` is finite.
  #[must_use]
  pub fn with_r(mut self, r: f64) -> Self {
    assert_finite("r", r);
    self.r = r;
    self
  }

  /// Sets the time step in years. Panics unless `delta` is finite and positive.
  #[must_use]
  pub fn with_delta(mut self, delta: f64) -> Self {
    assert_positive("delta", delta);
    self.delta = delta;
    self
  }

  /// Limits parameter refits. Panics unless `max_iters > 0`.
  #[must_use]
  pub fn with_max_iters(mut self, max_iters: usize) -> Self {
    assert_max_iters(max_iters);
    self.max_iters = max_iters;
    self
  }

  /// Sets the tolerance on the distance left to convergence. Panics unless finite and positive.
  #[must_use]
  pub fn with_tol(mut self, tol: f64) -> Self {
    assert_positive("tol", tol);
    self.tol = tol;
    self
  }

  /// Sets the weight on each refit. Panics unless `0 <= param_damping <= 1`.
  #[must_use]
  pub fn with_param_damping(mut self, param_damping: f64) -> Self {
    assert_param_damping(param_damping);
    self.param_damping = param_damping;
    self
  }

  /// Sets the variance at the start of each pass. Panics unless finite and positive.
  #[must_use]
  pub fn with_initial_v0(mut self, initial_v0: f64) -> Self {
    assert_positive("initial_v0", initial_v0);
    self.initial_v0 = initial_v0;
    self
  }

  /// Sets the initial covariance bound for each pass. Panics unless finite and positive.
  #[must_use]
  pub fn with_initial_p0(mut self, initial_p0: f64) -> Self {
    assert_positive("initial_p0", initial_p0);
    self.initial_p0 = initial_p0;
    self
  }

  /// Sets the first iterate. Panics unless all values are finite, `kappa`, `theta` and
  /// `sigma` are positive and `|rho| <= 0.9999`.
  #[must_use]
  pub fn with_initial_params(mut self, initial_params: HestonNmleCekfParams) -> Self {
    assert_initial_params(initial_params);
    self.initial_params = initial_params;
    self
  }

  /// Sets the first noise variance. Panics unless finite and nonnegative.
  #[must_use]
  pub fn with_q11(mut self, q11: f64) -> Self {
    assert_nonnegative("q11", q11);
    self.q11 = q11;
    self
  }

  /// Sets the noise cross term. Panics unless finite. The filter checks the determinant.
  #[must_use]
  pub fn with_q12(mut self, q12: f64) -> Self {
    assert_finite("q12", q12);
    self.q12 = q12;
    self
  }

  /// Sets the second noise variance. Panics unless finite and nonnegative.
  #[must_use]
  pub fn with_q22(mut self, q22: f64) -> Self {
    assert_nonnegative("q22", q22);
    self.q22 = q22;
    self
  }

  /// Selects the batch correction. Panics on non-finite or negative prior bounds.
  #[must_use]
  pub fn with_correction(mut self, correction: HestonNmleCekfCorrection) -> Self {
    if let HestonNmleCekfCorrection::PriorBounds(bounds) = correction {
      bounds.assert_valid();
    }
    self.correction = correction;
    self
  }
}

/// Output of the alternating batch estimator (published API).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HestonNmleCekfFit {
  /// The last iterate, no estimate of the series' parameters: a refit on a filtered path reads the
  /// filter back (the gain's sign in `rho`, its size in `sigma`, the iterate's drift in the rest).
  pub params: HestonMleFit,
  /// Reconstructed variance state at each observation.
  pub vol_path: Array1<f64>,
  /// Filter error covariance at each observation.
  pub cov_path: Array1<f64>,
  /// Damped updates applied to the first iterate.
  pub iterations: usize,
  /// Each parameter's last damped move over one minus its rate, what the map leaves to the fixed
  /// point at one steady rate, is under `tol`, and the refit holds `rho` off the batch's bound.
  pub converged: bool,
  /// `converged`, `stopped at the bound of rho`, `iteration cap reached`, or `solver failed` where
  /// a refit is not a number.
  pub message: String,
}

/// Damped CEKF/NMLE fixed point, read at the returned parameters; `Err` below 4 prices, a bad price
/// or step, a refit failing before the cap or a `PriorBounds` exit; panics on a `config` off range.
pub fn fit_heston_nmle_cekf(
  prices: ArrayView1<'_, f64>,
  config: HestonNmleCekfConfig,
) -> Result<HestonNmleCekfFit, StatsError> {
  validate_batch_config(&config);
  // The refit is the NMLE on the filtered variance path, which needs four points.
  if prices.len() < 4 {
    return Err(StatsError::InsufficientData {
      needed: 4,
      got: prices.len(),
    });
  }
  validate_prices(prices)?;
  let mut parameters = config.initial_params;
  let mut iterations = 0;
  let mut before = None::<[f64; 4]>;
  let (stop, variance_path, covariance_path) = loop {
    let (variance_path, covariance_path) = cekf_pass(prices, parameters, &config)?;
    let capped = iterations == config.max_iters;
    let nmle = fit_heston_nmle_with_delta(prices, variance_path.view(), config.r, config.delta);
    let stop = match nmle.map(|nmle| HestonNmleCekfParams::from(nmle).projected_batch()) {
      // The last iterate has its paths and needs no reading to say that the passes ran out.
      Err(_) if capped => Stop::Capped,
      Err(_) => {
        return Err(StatsError::Numerical {
          stage: "batch variance path",
        });
      }
      Ok(refit) => {
        let now = moves(parameters, refit);
        let left = before.map_or(f64::NAN, |before| {
          distance_left(before, now, config.param_damping)
        });
        match () {
          _ if now.iter().any(|moved| moved.is_nan()) => Stop::Search(SolverStop::Failed),
          _ if (left < config.tol || capped) && refit.rho.abs() == BATCH_RHO_MAX => Stop::bound(3),
          _ if left < config.tol => Stop::Converged,
          _ if capped => Stop::Capped,
          _ => {
            parameters = blend_params(parameters, refit, config.param_damping).projected_batch();
            before = Some(now);
            iterations += 1;
            continue;
          }
        }
      }
    };
    break (stop, variance_path, covariance_path);
  };
  Ok(HestonNmleCekfFit {
    params: HestonMleFit {
      v0: variance_path[0],
      kappa: parameters.kappa,
      theta: parameters.theta,
      sigma: parameters.sigma,
      rho: parameters.rho,
    },
    vol_path: variance_path,
    cov_path: covariance_path,
    iterations,
    converged: stop.converged(),
    message: stop.message(&["kappa", "theta", "sigma", "rho"]),
  })
}

/// The undamped refit's move from `at` to `to`: a share of `at` for `kappa`, `theta` and `sigma`,
/// absolute for `rho`.
pub(super) fn moves(at: HestonNmleCekfParams, to: HestonNmleCekfParams) -> [f64; 4] {
  let relative = |from: f64, to: f64| (to - from) / from;
  [
    relative(at.kappa, to.kappa),
    relative(at.theta, to.theta),
    relative(at.sigma, to.sigma),
    to.rho - at.rho,
  ]
}

/// What a contraction leaves before its last damped move, `d |r'| / (1 − L)` at the rate `L = r/r'`
/// of two refits' moves, the largest over the parameters: NaN unless each rests or `−1 < L < 1`.
pub(super) fn distance_left(before: [f64; 4], now: [f64; 4], damping: f64) -> f64 {
  f64::max_or_nan_fold(before.into_iter().zip(now).map(|(before, now)| {
    let rate = now / before;
    match () {
      _ if before == 0.0 && now == 0.0 => 0.0,
      _ if rate > -1.0 && rate < 1.0 => damping * before.abs() / (1.0 - rate),
      _ => f64::NAN,
    }
  }))
}

pub(super) fn cekf_pass(
  prices: ArrayView1<'_, f64>,
  parameters: HestonNmleCekfParams,
  config: &HestonNmleCekfConfig,
) -> Result<(Array1<f64>, Array1<f64>), StatsError> {
  if let HestonNmleCekfCorrection::PriorBounds(bounds) = config.correction
    && !within(coefficients(parameters, config.delta), bounds)
  {
    return Err(StatsError::Numerical {
      stage: "consistency bounds",
    });
  }
  let result = filter_heston_cekf_batch(prices, parameters, &filter_config(parameters, config))?;
  Ok((result.variance_path, result.error_covariance_bound_path))
}

fn filter_config(
  parameters: HestonNmleCekfParams,
  config: &HestonNmleCekfConfig,
) -> HestonCekfFilterConfig {
  HestonCekfFilterConfig {
    r: config.r,
    delta: config.delta,
    initial_variance: config.initial_v0,
    initial_error_covariance_bound: config.initial_p0,
    q11: config.q11,
    q12: config.q12,
    q22: config.q22,
    correction: batch_correction(parameters, config),
    positive_state_policy: HestonCekfPositiveStatePolicy::Strict,
  }
}

fn batch_correction(
  parameters: HestonNmleCekfParams,
  config: &HestonNmleCekfConfig,
) -> HestonCekfCorrection {
  match config.correction {
    HestonNmleCekfCorrection::Traditional => HestonCekfCorrection::Traditional,
    HestonNmleCekfCorrection::IterateBounds => HestonCekfCorrection::Consistent {
      bounds: coefficients(parameters, config.delta),
    },
    HestonNmleCekfCorrection::PriorBounds(bounds) => HestonCekfCorrection::Consistent { bounds },
  }
}

/// The iterate's own `|1 − κΔ|`, `|κθ|` and `|σ|`, the coefficients the consistent terms bound.
fn coefficients(parameters: HestonNmleCekfParams, delta: f64) -> HestonCekfConsistencyBounds {
  HestonCekfConsistencyBounds {
    max_abs_state_transition: (1.0 - parameters.kappa * delta).abs(),
    max_abs_kappa_theta: (parameters.kappa * parameters.theta).abs(),
    max_abs_sigma: parameters.sigma.abs(),
  }
}

/// Every coefficient within its prior bound, with the filter's `EPS` slack; false on a NaN.
fn within(coefficients: HestonCekfConsistencyBounds, prior: HestonCekfConsistencyBounds) -> bool {
  coefficients.max_abs_state_transition <= prior.max_abs_state_transition + EPS
    && coefficients.max_abs_kappa_theta <= prior.max_abs_kappa_theta + EPS
    && coefficients.max_abs_sigma <= prior.max_abs_sigma + EPS
}

fn blend_params(
  old: HestonNmleCekfParams,
  new: HestonNmleCekfParams,
  weight: f64,
) -> HestonNmleCekfParams {
  HestonNmleCekfParams {
    kappa: (1.0 - weight) * old.kappa + weight * new.kappa,
    theta: (1.0 - weight) * old.theta + weight * new.theta,
    sigma: (1.0 - weight) * old.sigma + weight * new.sigma,
    rho: (1.0 - weight) * old.rho + weight * new.rho,
  }
}

fn validate_batch_config(config: &HestonNmleCekfConfig) {
  assert_finite("r", config.r);
  assert_positive("delta", config.delta);
  assert_max_iters(config.max_iters);
  assert_positive("tol", config.tol);
  assert_param_damping(config.param_damping);
  assert_positive("initial_v0", config.initial_v0);
  assert_positive("initial_p0", config.initial_p0);
  let initial = config.initial_params;
  assert_initial_params(initial);
  assert_noise(config.q11, config.q12, config.q22);
  if let HestonNmleCekfCorrection::PriorBounds(bounds) = config.correction {
    bounds.assert_valid();
    validate_parameters(initial, &filter_config(initial, config));
  }
}

fn assert_max_iters(max_iters: usize) {
  assert!(
    max_iters > 0,
    "max_iters must satisfy `max_iters > 0`, got max_iters = {:?}",
    max_iters
  );
}

fn assert_param_damping(param_damping: f64) {
  assert_finite("param_damping", param_damping);
  assert!(
    (0.0..=1.0).contains(&param_damping),
    "param_damping must satisfy `0.0 <= param_damping <= 1.0`, got param_damping = {:?}",
    param_damping
  );
}

fn assert_initial_params(initial: HestonNmleCekfParams) {
  assert_positive("initial_params.kappa", initial.kappa);
  assert_positive("initial_params.theta", initial.theta);
  assert_positive("initial_params.sigma", initial.sigma);
  assert_finite("initial_params.rho", initial.rho);
  assert!(
    (-BATCH_RHO_MAX..=BATCH_RHO_MAX).contains(&initial.rho),
    "initial_params.rho must satisfy `-{BATCH_RHO_MAX:?} <= initial_params.rho <= {BATCH_RHO_MAX:?}`, got initial_params.rho = {:?}",
    initial.rho
  );
}
