//! Curve-fitted Hull-White trinomial-tree engine.
//!
//! Reference: Hull & White (1996), "Using Hull-White Interest Rate Trees", J. Deriv. 3(3), 26–36

use ndarray::Array1;

use super::OneFactorShortRateModel;
use super::common::OrnsteinUhlenbeckFactor;
use super::common::build_one_factor_trinomial_tree;
use super::common::price_one_factor_zcb;
use super::common::require_non_negative;
use crate::curves::DiscountCurve;
use crate::instruments::option::BermudanSwaption;
use crate::instruments::option::BermudanSwaptionValuation;
use crate::instruments::option::BermudanTree;
use crate::instruments::option::bermudan::one_factor_valuation;
use crate::lattice::tree::TrinomialTree;
use crate::traits::RealExt;

/// Hull-White with `θ(t)` fitted to an initial curve: `r(t) = x(t) + α(t)`, `x` a zero-mean OU
/// process and `α` the shift that reprices the market's zero-coupon bonds.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CurveFittedHullWhiteModel<T: RealExt> {
  mean_reversion: T,
  sigma: T,
  alpha: Array1<T>,
  dt: T,
}

impl<T: RealExt> CurveFittedHullWhiteModel<T> {
  /// A supplied shift schedule on a uniform grid. Panics if the schedule is empty.
  pub fn from_schedule(mean_reversion: T, sigma: T, alpha: Array1<T>, dt: T) -> Self {
    assert!(!alpha.is_empty(), "alpha schedule must be non-empty");
    Self {
      mean_reversion,
      sigma,
      alpha,
      dt,
    }
  }

  /// Mean reversion speed $a$.
  pub fn mean_reversion(&self) -> T {
    self.mean_reversion
  }

  /// Volatility $\sigma$.
  pub fn sigma(&self) -> T {
    self.sigma
  }

  /// Deterministic shift $\alpha(t_m)$ for $m = 0, 1, \dots$.
  pub fn alpha(&self) -> &Array1<T> {
    &self.alpha
  }

  /// Tree time step.
  pub fn dt(&self) -> T {
    self.dt
  }

  /// Replace the shifts and their time step together, keeping the factor dynamics fixed.
  #[must_use]
  pub fn with_schedule(self, alpha: Array1<T>, dt: T) -> Self {
    Self::from_schedule(self.mean_reversion, self.sigma, alpha, dt)
  }
}

impl<T: RealExt> OneFactorShortRateModel<T> for CurveFittedHullWhiteModel<T> {
  fn short_rate(&self, time: T, state: T) -> T {
    let raw_level = (time / self.dt).to_f64().unwrap_or(0.0).round();
    let level = raw_level.max(0.0) as usize;
    let alpha = self
      .alpha
      .get(level)
      .copied()
      .unwrap_or_else(|| *self.alpha.last().expect("alpha schedule must be non-empty"));
    alpha + state
  }
}

/// Curve-fitted Hull-White trinomial tree engine.
///
/// Reference: Hull & White (1996), "Using Hull-White Interest Rate Trees", J. Deriv. 3(3), 26–36
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CurveFittedHullWhiteTree<T: RealExt> {
  model: CurveFittedHullWhiteModel<T>,
  tree: TrinomialTree<T>,
  horizon: T,
  curve: DiscountCurve<T>,
}

impl<T: RealExt> CurveFittedHullWhiteTree<T> {
  /// A Hull–White tree fitted to `curve`, NaN-priced where its discount factor underflows; panics
  /// unless `mean_reversion`, `sigma` are finite `≥ 0`, `horizon` finite `> 0` and `steps > 0`.
  pub fn new(
    mean_reversion: T,
    sigma: T,
    curve: &DiscountCurve<T>,
    horizon: T,
    steps: usize,
  ) -> Self {
    Self::fit(mean_reversion, sigma, curve.clone(), horizon, steps)
  }

  fn fit(mean_reversion: T, sigma: T, curve: DiscountCurve<T>, horizon: T, steps: usize) -> Self {
    require_non_negative("mean_reversion", mean_reversion);
    require_non_negative("sigma", sigma);
    let factor = OrnsteinUhlenbeckFactor {
      initial_state: T::zero(),
      long_run_mean: T::zero(),
      mean_reversion,
      sigma,
    };
    let tree = build_one_factor_trinomial_tree(&factor, horizon, steps);
    let dt = horizon / T::from_usize_(steps);
    let alpha = fit_alpha_schedule(&tree, &curve, dt);
    Self {
      model: CurveFittedHullWhiteModel::from_schedule(mean_reversion, sigma, alpha, dt),
      tree,
      horizon,
      curve,
    }
  }

  /// Calibrated model.
  pub fn model(&self) -> &CurveFittedHullWhiteModel<T> {
    &self.model
  }

  /// Trinomial lattice of the zero-mean $x(t)$ process.
  pub fn tree(&self) -> &TrinomialTree<T> {
    &self.tree
  }

  /// Maturity horizon.
  pub fn horizon(&self) -> T {
    self.horizon
  }

  /// Market curve used to fit the shifts on each time grid.
  pub fn curve(&self) -> &DiscountCurve<T> {
    &self.curve
  }

  /// Number of time steps in the fitted lattice.
  pub fn steps(&self) -> usize {
    self.tree.branches.len()
  }

  /// Take the calibrated model without cloning its shift schedule.
  pub fn into_model(self) -> CurveFittedHullWhiteModel<T> {
    self.model
  }

  /// Refit the shifts to the new curve on the same factor lattice.
  #[must_use]
  pub fn with_curve(mut self, curve: &DiscountCurve<T>) -> Self {
    self.model.alpha = fit_alpha_schedule(&self.tree, curve, self.model.dt);
    self.curve = curve.clone();
    self
  }

  /// Rebuild the factor lattice and refit the shifts to the original curve.
  #[must_use]
  pub fn with_mean_reversion(self, mean_reversion: T) -> Self {
    let steps = self.steps();
    Self::fit(
      mean_reversion,
      self.model.sigma,
      self.curve,
      self.horizon,
      steps,
    )
  }

  /// Rebuild the factor lattice and refit the shifts to the original curve.
  #[must_use]
  pub fn with_sigma(self, sigma: T) -> Self {
    let steps = self.steps();
    Self::fit(
      self.model.mean_reversion,
      sigma,
      self.curve,
      self.horizon,
      steps,
    )
  }

  /// Fit the new grid to the same curve with the number of steps held fixed.
  #[must_use]
  pub fn with_horizon(self, horizon: T) -> Self {
    let steps = self.steps();
    Self::fit(
      self.model.mean_reversion,
      self.model.sigma,
      self.curve,
      horizon,
      steps,
    )
  }

  /// Fit the new grid to the same curve up to the same horizon.
  #[must_use]
  pub fn with_steps(self, steps: usize) -> Self {
    Self::fit(
      self.model.mean_reversion,
      self.model.sigma,
      self.curve,
      self.horizon,
      steps,
    )
  }

  /// Price a zero-coupon bond maturing at the tree horizon. Used as a
  /// calibration self-check — the price should match `curve.discount_factor(horizon)`.
  pub fn zero_coupon_bond_price(&self) -> T {
    price_one_factor_zcb(&self.tree, &self.model)
  }
}

fn fit_alpha_schedule<T: RealExt>(
  tree: &TrinomialTree<T>,
  curve: &DiscountCurve<T>,
  dt: T,
) -> Array1<T> {
  let n_levels = tree.states.len();
  let steps = n_levels - 1;
  let mut alpha = Array1::zeros(n_levels);

  let mut arrow_debreu: Vec<Array1<T>> = (0..n_levels)
    .map(|level| Array1::zeros(tree.states[level].len()))
    .collect();
  arrow_debreu[0][0] = T::one();

  for m in 0..steps {
    let p_next = curve.discount_factor(T::from_usize_(m + 1) * dt);

    let level = tree.states[m].iter().zip(arrow_debreu[m].iter());
    let weighted_sum = level
      .clone()
      .fold(T::zero(), |sum, (&x_j, &q_j)| sum + q_j * (-x_j * dt).exp());

    let alpha_m = -(p_next / weighted_sum).ln() / dt;
    alpha[m] = alpha_m;

    let width_next = tree.states[m + 1].len();
    let mut next = Array1::zeros(width_next);
    for (branch, (&x_j, &q_j)) in tree.branches[m].iter().zip(level) {
      let discount = (-(x_j + alpha_m) * dt).exp();
      let base = q_j * discount;
      next[branch.center_index - 1] += base * branch.down_probability;
      next[branch.center_index] += base * branch.middle_probability;
      next[branch.center_index + 1] += base * branch.up_probability;
    }
    arrow_debreu[m + 1] = next;
  }

  if steps > 0 {
    alpha[steps] = alpha[steps - 1];
  }

  alpha
}

impl<T: RealExt> BermudanTree<T> for CurveFittedHullWhiteTree<T> {
  fn bermudan_valuation(&self, swaption: &BermudanSwaption<T>) -> BermudanSwaptionValuation<T> {
    one_factor_valuation(swaption, &self.tree, &self.model)
  }
}
