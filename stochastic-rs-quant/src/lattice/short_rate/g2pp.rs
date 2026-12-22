//! Two-factor Gaussian G2++ trinomial-tree engine.

use ndarray::Array1;
use ndarray::Array2;

use super::TwoFactorShortRateModel;
use super::common::OrnsteinUhlenbeckFactor;
use super::common::build_one_factor_trinomial_tree;
use super::common::correlated_joint_probabilities;
use super::common::require_finite;
use super::common::require_non_negative;
use crate::calibration::tree_swaption::G2ppParams;
use crate::instruments::option::BermudanSwaption;
use crate::instruments::option::BermudanSwaptionValuation;
use crate::instruments::option::BermudanTree;
use crate::instruments::option::bermudan::g2pp_valuation;
use crate::lattice::tree::TrinomialTree;
use crate::traits::RealExt;

/// Two-factor Gaussian G2++ tree model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct G2ppTreeModel<T: RealExt> {
  pub(crate) initial_x: T,
  pub(crate) initial_y: T,
  pub(crate) phi: T,
  pub(crate) mean_reversion_x: T,
  pub(crate) mean_reversion_y: T,
  pub(crate) sigma_x: T,
  pub(crate) sigma_y: T,
  pub(crate) rho: T,
}

impl<T: RealExt> G2ppTreeModel<T> {
  /// The two factors' time-0 values, then the calibrated parameters with their constant shift;
  /// panics unless every value is finite, both reversions and vols are `≥ 0` and `−1 ≤ ρ ≤ 1`.
  pub fn new(initial_x: T, initial_y: T, params: G2ppParams) -> Self {
    let model = Self {
      initial_x,
      initial_y,
      phi: T::from_f64_fast(params.phi),
      mean_reversion_x: T::from_f64_fast(params.mean_reversion_x),
      mean_reversion_y: T::from_f64_fast(params.mean_reversion_y),
      sigma_x: T::from_f64_fast(params.sigma_x),
      sigma_y: T::from_f64_fast(params.sigma_y),
      rho: T::from_f64_fast(params.rho),
    };
    model.check();
    model
  }

  checked_inputs! {
    |p| { p.check(); p };
    /// Initial first factor.
    initial_x: T => with_initial_x,
    /// Initial second factor.
    initial_y: T => with_initial_y,
    /// Constant deterministic shift.
    phi: T => with_phi,
    /// Mean reversion of the first factor.
    mean_reversion_x: T => with_mean_reversion_x,
    /// Mean reversion of the second factor.
    mean_reversion_y: T => with_mean_reversion_y,
    /// Volatility of the first factor.
    sigma_x: T => with_sigma_x,
    /// Volatility of the second factor.
    sigma_y: T => with_sigma_y,
    /// Correlation between the two Gaussian factors.
    rho: T => with_rho,
  }

  fn check(&self) {
    require_finite("initial_x", self.initial_x);
    require_finite("initial_y", self.initial_y);
    require_non_negative("mean_reversion_x", self.mean_reversion_x);
    require_non_negative("mean_reversion_y", self.mean_reversion_y);
    require_non_negative("sigma_x", self.sigma_x);
    require_non_negative("sigma_y", self.sigma_y);
    let rho = self.rho;
    assert!(
      (-T::one()..=T::one()).contains(&rho),
      "rho must satisfy `(-T::one()..=T::one()).contains(&rho)`, got rho = {rho:?}"
    );
    require_finite("phi", self.phi);
  }
}

impl<T: RealExt> TwoFactorShortRateModel<T> for G2ppTreeModel<T> {
  fn correlation(&self) -> T {
    self.rho
  }

  fn short_rate(&self, _time: T, x: T, y: T) -> T {
    x + y + self.phi
  }
}

/// OU factor trees joined by Brigo–Mercurio's `ρ/36` pattern, scaled where a branch lacks the mass;
/// so on 4 to 64 steps a year a 1y×2y payer is 8–22 % high at `ρ = −0.95`, 54–85 % at `−0.99`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct G2ppTree<T: RealExt> {
  model: G2ppTreeModel<T>,
  x_tree: TrinomialTree<T>,
  y_tree: TrinomialTree<T>,
  horizon: T,
  dt: T,
}

impl<T: RealExt> G2ppTree<T> {
  /// `steps` levels up to `horizon`; panics unless `horizon` is finite and positive, `steps > 0`
  /// and the model passes the checks of [`G2ppTreeModel::new`].
  pub fn new(model: G2ppTreeModel<T>, horizon: T, steps: usize) -> Self {
    model.check();
    let x_factor = OrnsteinUhlenbeckFactor {
      initial_state: model.initial_x,
      long_run_mean: T::zero(),
      mean_reversion: model.mean_reversion_x,
      sigma: model.sigma_x,
    };
    let y_factor = OrnsteinUhlenbeckFactor {
      initial_state: model.initial_y,
      long_run_mean: T::zero(),
      mean_reversion: model.mean_reversion_y,
      sigma: model.sigma_y,
    };
    let x_tree = build_one_factor_trinomial_tree(&x_factor, horizon, steps);
    let y_tree = build_one_factor_trinomial_tree(&y_factor, horizon, steps);
    Self {
      model,
      dt: horizon / T::from_usize_(steps),
      x_tree,
      y_tree,
      horizon,
    }
  }

  /// Underlying model.
  pub fn model(&self) -> &G2ppTreeModel<T> {
    &self.model
  }

  /// First-factor lattice.
  pub fn x_tree(&self) -> &TrinomialTree<T> {
    &self.x_tree
  }

  /// Second-factor lattice.
  pub fn y_tree(&self) -> &TrinomialTree<T> {
    &self.y_tree
  }

  /// Maturity horizon.
  pub fn horizon(&self) -> T {
    self.horizon
  }

  /// Time step.
  pub fn dt(&self) -> T {
    self.dt
  }

  /// Number of transitions between time zero and maturity.
  pub fn steps(&self) -> usize {
    self.x_tree.branches.len()
  }

  /// Rebuild the lattice with the new dynamics on the same time grid.
  #[must_use]
  pub fn with_model(self, model: G2ppTreeModel<T>) -> Self {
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
    let mut values = Array2::from_elem(
      (
        self.x_tree.states.last().map_or(0, Array1::len),
        self.y_tree.states.last().map_or(0, Array1::len),
      ),
      T::one(),
    );

    for level in (0..self.x_tree.branches.len()).rev() {
      let x_width = self.x_tree.states[level].len();
      let y_width = self.y_tree.states[level].len();
      let mut step_values = Array2::zeros((x_width, y_width));
      let time = T::from_usize_(level) * self.dt;

      for ix in 0..x_width {
        let x_branch = self.x_tree.branches[level][ix];
        let x_children = [
          x_branch.center_index - 1,
          x_branch.center_index,
          x_branch.center_index + 1,
        ];

        for iy in 0..y_width {
          let y_branch = self.y_tree.branches[level][iy];
          let y_children = [
            y_branch.center_index - 1,
            y_branch.center_index,
            y_branch.center_index + 1,
          ];
          let joint = correlated_joint_probabilities(x_branch, y_branch, self.model.correlation());

          let mut expected = T::zero();
          for ax in 0..3 {
            for ay in 0..3 {
              expected += joint[ax][ay] * values[[x_children[ax], y_children[ay]]];
            }
          }

          let rate = self.model.short_rate(
            time,
            self.x_tree.states[level][ix],
            self.y_tree.states[level][iy],
          );
          step_values[[ix, iy]] = (-rate * self.dt).exp() * expected;
        }
      }

      values = step_values;
    }

    values[[0, 0]]
  }
}

impl<T: RealExt> BermudanTree<T> for G2ppTree<T> {
  fn bermudan_valuation(&self, swaption: &BermudanSwaption<T>) -> BermudanSwaptionValuation<T> {
    g2pp_valuation(swaption, self)
  }
}

#[cfg(test)]
mod tests {
  use ndarray::Axis;

  use super::*;

  fn unit_vol_params(a: f64, b: f64, rho: f64) -> G2ppParams {
    G2ppParams {
      mean_reversion_x: a,
      mean_reversion_y: b,
      sigma_x: 1.0,
      sigma_y: 1.0,
      rho,
      phi: 0.0,
    }
  }

  /// `Corr(x_T, y_T)` of the tree: the root's unit mass carried forward through the joint tables.
  fn terminal_correlation(a: f64, b: f64, rho: f64, t: f64, steps: usize) -> f64 {
    let tree = G2ppTree::new(
      G2ppTreeModel::new(0.0, 0.0, unit_vol_params(a, b, rho)),
      t,
      steps,
    );
    let mut mass = Array2::from_elem((1, 1), 1.0);
    for level in 0..steps {
      let mut next = Array2::zeros((2 * level + 3, 2 * level + 3));
      for ((ix, iy), &m) in mass.indexed_iter() {
        let (bx, by) = (
          tree.x_tree.branches[level][ix],
          tree.y_tree.branches[level][iy],
        );
        let joint = correlated_joint_probabilities(bx, by, rho);
        for (u, row) in joint.iter().enumerate() {
          for (v, p) in row.iter().enumerate() {
            next[[bx.center_index + u - 1, by.center_index + v - 1]] += m * p;
          }
        }
      }
      mass = next;
    }
    let (x, y) = (&tree.x_tree.states[steps], &tree.y_tree.states[steps]);
    let (px, py) = (mass.sum_axis(Axis(1)), mass.sum_axis(Axis(0)));
    let (mx, my) = (px.dot(x), py.dot(y));
    let (dx, dy) = (x - mx, y - my);
    let cov = dx.dot(&mass.dot(&dy));
    cov / (px.dot(&(&dx * &dx)) * py.dot(&(&dy * &dy))).sqrt()
  }

  /// Auer (2009)'s `Corr_{x,y}(t)`: within 0.05 for `|ρ| < 1` and converging where `a ≠ b`.
  #[test]
  fn the_terminal_factor_correlation_converges_to_auers() {
    for (a, b, rho, t, auer) in [
      (0.5, 0.05, -0.7, 3.0, -0.655_250_231_639_761_1),
      (0.05, 0.05, -0.9, 1.0, -0.9),
      (0.5, 0.05, -0.7, 1.0, -0.694_215_295_961_855_3),
      (0.5, 0.05, -1.0, 3.0, -0.936_071_759_485_373),
    ] {
      let coarse = terminal_correlation(a, b, rho, t, 30);
      let fine = terminal_correlation(a, b, rho, t, 120);
      if rho.abs() < 1.0 {
        assert!(
          (fine - auer).abs() < 0.05,
          "a {a} b {b} t {t}: {fine} vs {auer}"
        );
      }
      if a != b {
        assert!(
          (fine - auer).abs() < (coarse - auer).abs(),
          "{coarse} -> {fine} vs {auer}"
        );
      }
    }
  }
}
