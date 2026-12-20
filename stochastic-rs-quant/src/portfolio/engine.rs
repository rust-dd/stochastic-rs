//! High-level orchestration API for optimizer selection and momentum pipelines.
//!
//! $$
//! \mathbf{w}^\* = \operatorname{Optimize}(\mu, \Sigma, \rho)
//! $$

use super::momentum::DecileBucket;
use super::momentum::ModelEstimate;
use super::momentum::MomentumBuildConfig;
use super::momentum::MomentumPortfolio;
use super::momentum::MomentumScore;
use super::momentum::TargetInputs;
use super::momentum::build_portfolio;
use super::momentum::build_portfolio_target_internal;
use super::momentum::compute_scores;
use super::momentum::decile_analysis;
use super::optimizers::OptimizerConfig;
use super::optimizers::optimize_with_method;
use super::types::OptimizerMethod;
use super::types::PortfolioResult;
use crate::error::check_finite;

/// Runtime configuration for [`PortfolioEngine`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PortfolioEngineConfig {
  /// Optimizer used by [`PortfolioEngine::optimize`].
  pub optimizer: OptimizerMethod,
  /// Target return used by return-constrained optimizers.
  pub target_return: f64,
  /// Risk-free rate used in Sharpe computations and scoring.
  pub r: f64,
  /// Tail fraction of worst returns the CVaR optimizers average, below `0.5`; [`crate::risk`]
  /// takes the opposite convention, `confidence = 1 − tail`.
  pub cvar_alpha: f64,
  /// Enable long-short variants when supported.
  pub allow_short: bool,
  /// Optimizer-internal config: `periods_per_year` (annualization, default
  /// 252) and `lambda` (target-return penalty, default 10).
  pub optimizer_config: OptimizerConfig,
}

impl Default for PortfolioEngineConfig {
  fn default() -> Self {
    Self {
      optimizer: OptimizerMethod::Markowitz,
      target_return: 0.1,
      r: 0.0,
      cvar_alpha: 0.05,
      allow_short: false,
      optimizer_config: OptimizerConfig::default(),
    }
  }
}

impl PortfolioEngineConfig {
  /// Choose the optimization method for the portfolio.
  #[must_use]
  pub fn with_optimizer(mut self, optimizer: OptimizerMethod) -> Self {
    self.optimizer = optimizer;
    self
  }

  /// Set the return constraint. Panics on a non-finite target.
  #[must_use]
  pub fn with_target_return(mut self, target_return: f64) -> Self {
    check_finite("target_return", target_return);
    self.target_return = target_return;
    self
  }

  /// Set the risk-free rate used in scoring. Panics on a non-finite rate.
  #[must_use]
  pub fn with_r(mut self, r: f64) -> Self {
    check_finite("r", r);
    self.r = r;
    self
  }

  /// Set the share of worst returns averaged for CVaR. Panics outside `(0, 0.5)`.
  #[must_use]
  pub fn with_cvar_alpha(mut self, cvar_alpha: f64) -> Self {
    super::optimizers::check_cvar_alpha(cvar_alpha);
    self.cvar_alpha = cvar_alpha;
    self
  }

  /// Allow short positions for optimizers that support them.
  #[must_use]
  pub fn with_allow_short(mut self, allow_short: bool) -> Self {
    self.allow_short = allow_short;
    self
  }

  /// Use the supplied annualization and penalty parameters.
  #[must_use]
  pub fn with_optimizer_config(mut self, optimizer_config: OptimizerConfig) -> Self {
    self.optimizer_config = optimizer_config;
    self
  }
}

/// Single entry-point engine for portfolio and momentum workflows.
#[derive(Clone, Debug)]
pub struct PortfolioEngine {
  config: PortfolioEngineConfig,
}

impl PortfolioEngine {
  /// Construct a new engine with explicit configuration.
  pub fn new(config: PortfolioEngineConfig) -> Self {
    Self { config }
  }

  /// Borrow engine configuration.
  pub fn config(&self) -> &PortfolioEngineConfig {
    &self.config
  }

  /// Optimize portfolio weights for supplied expected returns and risk inputs.
  pub fn optimize(
    &self,
    mu: &[f64],
    cov: &[Vec<f64>],
    corr: Option<&[Vec<f64>]>,
    aligned_returns: Option<&[Vec<f64>]>,
  ) -> PortfolioResult {
    optimize_with_method(
      self.config.optimizer,
      mu,
      cov,
      corr,
      aligned_returns,
      self.config.target_return,
      self.config.r,
      self.config.cvar_alpha,
      self.config.allow_short,
      &self.config.optimizer_config,
    )
  }

  /// Compute momentum scores from arbitrary model estimates implementing [`ModelEstimate`].
  pub fn score_momentum<T: ModelEstimate>(&self, evaluations: &[T]) -> Vec<MomentumScore> {
    compute_scores(evaluations, self.config.r)
  }

  /// Build a momentum portfolio using either ranking or target-return optimization.
  pub fn build_momentum<T: ModelEstimate>(
    &self,
    evaluations: &[T],
    build: &MomentumBuildConfig,
    corr: Option<&[Vec<f64>]>,
    aligned_returns: Option<&[Vec<f64>]>,
  ) -> MomentumPortfolio {
    let scores = self.score_momentum(evaluations);

    if let Some(target_return) = build.target_return {
      let inputs = TargetInputs {
        target_return,
        risk_free: self.config.r,
        optimizer: self.config.optimizer,
        cvar_alpha: self.config.cvar_alpha,
        allow_short: self.config.allow_short,
        corr,
        aligned_returns,
      };
      build_portfolio_target_internal(&scores, &inputs)
    } else {
      build_portfolio(&scores, build.long_n, build.short_n, build.weighting, corr)
    }
  }

  /// Compute momentum decile buckets for diagnostics from generic model estimates.
  pub fn momentum_deciles<T: ModelEstimate>(&self, evaluations: &[T]) -> Vec<DecileBucket> {
    let scores = self.score_momentum(evaluations);
    decile_analysis(&scores)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::portfolio::momentum::AssetModelEstimate;
  use crate::portfolio::momentum::WeightScheme;

  fn dummy_evals() -> Vec<AssetModelEstimate> {
    vec![
      AssetModelEstimate {
        ticker: "AAA".to_string(),
        annualized_return: 0.12,
        implied_vol: 0.2,
        model_label: "gbm".to_string(),
        calibration_window: 63,
        rolling_error: 0.1,
      },
      AssetModelEstimate {
        ticker: "BBB".to_string(),
        annualized_return: 0.08,
        implied_vol: 0.15,
        model_label: "gbm".to_string(),
        calibration_window: 63,
        rolling_error: 0.1,
      },
      AssetModelEstimate {
        ticker: "CCC".to_string(),
        annualized_return: 0.03,
        implied_vol: 0.2,
        model_label: "gbm".to_string(),
        calibration_window: 63,
        rolling_error: 0.1,
      },
    ]
  }

  #[test]
  fn optimize_handles_empty_inputs() {
    let engine = PortfolioEngine::new(PortfolioEngineConfig::default());
    let result = engine.optimize(&[], &[], None, None);

    assert!(result.weights.is_empty());
    assert_eq!(result.expected_return, 0.0);
    assert_eq!(result.volatility, 0.0);
  }

  #[test]
  fn engine_runs_momentum_pipeline() {
    let engine = PortfolioEngine::new(PortfolioEngineConfig {
      optimizer: OptimizerMethod::Markowitz,
      target_return: 0.08,
      r: 0.02,
      cvar_alpha: 0.05,
      allow_short: true,
      optimizer_config: OptimizerConfig::default(),
    });

    let build = MomentumBuildConfig {
      long_n: 2,
      short_n: 1,
      weighting: WeightScheme::ScoreWeighted,
      target_return: Some(0.08),
    };

    let returns = vec![
      vec![0.01, -0.01, 0.02, 0.0],
      vec![0.005, 0.004, -0.002, 0.003],
      vec![-0.008, 0.006, 0.001, -0.001],
    ];

    let portfolio = engine.build_momentum(&dummy_evals(), &build, None, Some(&returns));
    assert!(portfolio.expected_vol >= 0.0);
  }
}
