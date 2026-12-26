//! Black-Karasinski log-short-rate trinomial-tree engine.

use super::OneFactorShortRateModel;
use super::common::OrnsteinUhlenbeckFactor;
use super::common::build_one_factor_trinomial_tree;
use super::common::price_one_factor_zcb;
use super::common::require_finite;
use super::common::require_non_negative;
use super::common::require_positive;
use crate::calibration::tree_swaption::BlackKarasinskiParams;
use crate::instruments::option::BermudanSwaption;
use crate::instruments::option::BermudanSwaptionValuation;
use crate::instruments::option::BermudanTree;
use crate::instruments::option::bermudan::one_factor_valuation;
use crate::lattice::tree::TrinomialTree;
use crate::traits::RealExt;

/// Black-Karasinski log-short-rate tree model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BlackKarasinskiTreeModel<T: RealExt> {
  pub(crate) initial_rate: T,
  pub(crate) mean_reversion: T,
  pub(crate) theta_log: T,
  pub(crate) sigma: T,
}

impl<T: RealExt> BlackKarasinskiTreeModel<T> {
  /// `theta_log` is the log of `params.long_run_rate`; panics unless both rates are finite and
  /// positive, and `mean_reversion` and `sigma` finite and `≥ 0`.
  pub fn new(params: BlackKarasinskiParams) -> Self {
    require_positive("long_run_rate", params.long_run_rate);
    let model = Self {
      initial_rate: T::from_f64_fast(params.initial_rate),
      mean_reversion: T::from_f64_fast(params.mean_reversion),
      theta_log: T::from_f64_fast(params.long_run_rate).ln(),
      sigma: T::from_f64_fast(params.sigma),
    };
    model.check();
    model
  }

  checked_inputs! {
    |p| { p.check(); p };
    /// Initial short rate.
    initial_rate: T => with_initial_rate,
    /// Mean reversion speed of the log-rate.
    mean_reversion: T => with_mean_reversion,
    /// Long-run level of the log-rate.
    theta_log: T => with_theta_log,
    /// Volatility of the log-rate.
    sigma: T => with_sigma,
  }

  fn check(&self) {
    require_non_negative("mean_reversion", self.mean_reversion);
    require_non_negative("sigma", self.sigma);
    require_positive("initial_rate", self.initial_rate);
    require_finite("theta_log", self.theta_log);
  }
}

impl<T: RealExt> OneFactorShortRateModel<T> for BlackKarasinskiTreeModel<T> {
  fn short_rate(&self, _time: T, state: T) -> T {
    state.exp()
  }
}

/// Black-Karasinski tree engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BlackKarasinskiTree<T: RealExt> {
  model: BlackKarasinskiTreeModel<T>,
  tree: TrinomialTree<T>,
  horizon: T,
}

impl<T: RealExt> BlackKarasinskiTree<T> {
  /// `steps` levels up to `horizon`; panics unless `horizon` is finite and positive, `steps > 0`
  /// and the model passes [`BlackKarasinskiTreeModel::new`]'s checks.
  pub fn new(model: BlackKarasinskiTreeModel<T>, horizon: T, steps: usize) -> Self {
    model.check();
    let factor = OrnsteinUhlenbeckFactor {
      initial_state: model.initial_rate.ln(),
      long_run_mean: model.theta_log,
      mean_reversion: model.mean_reversion,
      sigma: model.sigma,
    };
    let tree = build_one_factor_trinomial_tree(&factor, horizon, steps);
    Self {
      model,
      tree,
      horizon,
    }
  }

  /// Underlying model.
  pub fn model(&self) -> &BlackKarasinskiTreeModel<T> {
    &self.model
  }

  /// Trinomial lattice.
  pub fn tree(&self) -> &TrinomialTree<T> {
    &self.tree
  }

  /// Maturity horizon.
  pub fn horizon(&self) -> T {
    self.horizon
  }

  /// Take the lattice without cloning its levels.
  pub fn into_tree(self) -> TrinomialTree<T> {
    self.tree
  }

  /// Number of transitions between time zero and maturity.
  pub fn steps(&self) -> usize {
    self.tree.branches.len()
  }

  /// Rebuild the lattice with the new dynamics on the same time grid.
  #[must_use]
  pub fn with_model(self, model: BlackKarasinskiTreeModel<T>) -> Self {
    Self::new(model, self.horizon, self.steps())
  }

  /// Keep the number of steps and rescale the time grid.
  #[must_use]
  pub fn with_horizon(self, horizon: T) -> Self {
    let steps = self.steps();
    Self::new(self.model, horizon, steps)
  }

  /// Rediscretize the model up to the same maturity.
  #[must_use]
  pub fn with_steps(self, steps: usize) -> Self {
    Self::new(self.model, self.horizon, steps)
  }

  /// Price a zero-coupon bond maturing at the tree horizon.
  pub fn zero_coupon_bond_price(&self) -> T {
    price_one_factor_zcb(&self.tree, &self.model)
  }
}

impl<T: RealExt> BermudanTree<T> for BlackKarasinskiTree<T> {
  fn bermudan_valuation(&self, swaption: &BermudanSwaption<T>) -> BermudanSwaptionValuation<T> {
    one_factor_valuation(swaption, &self.tree, &self.model)
  }
}
