//! Bermudan swaption on a short-rate trinomial lattice, the swap reduced to zero-coupon bonds:
//!
//! $$
//! V_{\mathrm{float}}(t)=N\\,\bigl\[1-P(t,T_N)\bigr\],\qquad
//! V_{\mathrm{fixed}}(t)=N\\,K\\,\sum_{T_i\ge t}\delta_i\\,P(t,T_i)
//! $$
//! Here $T_i$ is the payment time snapped to the lattice. Exercise includes all coupons
//! at that level. The payer receives the floating leg and pays the fixed leg, and the
//! receiver takes the other side.
//! Reference: Hull & White (1994), J. Deriv. 2(1), 7–16, DOI 10.3905/jod.1994.407902
//! Reference: Brigo & Mercurio (2006), 2nd ed., §13, DOI 10.1007/978-3-540-34604-3

use jiff::civil::Date;
use ndarray::Array1;
use ndarray::Array2;

use super::types::BermudanSwaptionValuation;
use super::types::ExerciseSchedule;
use super::types::SwaptionDirection;
use super::types::TreeCouponSchedule;
use crate::calendar::DayCountConvention;
use crate::lattice::G2ppTree;
use crate::lattice::OneFactorShortRateModel;
use crate::lattice::TrinomialTree;
use crate::lattice::TwoFactorShortRateModel;
use crate::lattice::short_rate::correlated_joint_probabilities;
use crate::traits::RealExt;

/// Bermudan swaption on tree-level schedules, priced on any [`BermudanTree`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BermudanSwaption<T: RealExt> {
  /// Payoff direction.
  pub direction: SwaptionDirection,
  /// Fixed strike $K$.
  pub strike: T,
  /// Swap notional.
  pub notional: T,
  /// Tree levels at which the holder may exercise.
  pub exercise_schedule: ExerciseSchedule,
  /// Fixed-leg coupons. The built-in trees sum accruals at each payment level.
  pub coupon_schedule: TreeCouponSchedule<T>,
}

impl<T: RealExt> BermudanSwaption<T> {
  /// Build a Bermudan swaption tied to the tree-level schedules.
  pub fn new(
    direction: SwaptionDirection,
    strike: T,
    notional: T,
    exercise_schedule: ExerciseSchedule,
    coupon_schedule: TreeCouponSchedule<T>,
  ) -> Self {
    Self {
      direction,
      strike,
      notional,
      exercise_schedule,
      coupon_schedule,
    }
  }

  // Group by tree level once, in payment order. A missing coupon contributes zero
  // even when the strike is undefined. Coupons past the horizon are never paid.
  fn coupon_injection(&self, n_levels: usize) -> impl Fn(usize) -> T {
    let schedule = &self.coupon_schedule;
    let mut accruals = Array1::from_elem(n_levels, None);
    for (i, &level) in schedule.levels.iter().enumerate() {
      if let Some(total) = accruals.get_mut(level) {
        let factor = schedule.accrual_factors[i];
        *total = Some(total.map_or(factor, |sum| sum + factor));
      }
    }
    let amount = self.notional * self.strike;
    move |level| accruals[level].map_or(T::zero(), |factor| amount * factor)
  }

  /// Net present value and exercise count. On the built-in trees, a NaN exercise value
  /// or continuation value propagates to the price.
  pub fn valuation(&self, tree: &impl BermudanTree<T>) -> BermudanSwaptionValuation<T> {
    tree.bermudan_valuation(self)
  }

  /// Net present value from [`Self::valuation`], including NaN for an undefined exercise payoff.
  pub fn npv(&self, tree: &impl BermudanTree<T>) -> T {
    self.valuation(tree).npv
  }

  /// Snaps each date to the nearest level of a tree stepping by `dt` years from the valuation
  /// date. Coupons that snap to the same level all contribute to the fixed leg.
  /// Panics unless `coupon_dates` and `accrual_factors` have the same length.
  pub fn from_dates(
    direction: SwaptionDirection,
    strike: T,
    notional: T,
    dates: &BermudanDates<T>,
    dt: T,
  ) -> Self {
    let levels = |of: &[Date]| snap_to_levels(dates.valuation_date, dates.day_count, dt, of);
    Self::new(
      direction,
      strike,
      notional,
      ExerciseSchedule::new(levels(&dates.exercise_dates)),
      TreeCouponSchedule::new(levels(&dates.coupon_dates), dates.accrual_factors.clone()),
    )
  }
}

/// Calendar form of a Bermudan swaption's exercise and coupon schedule.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BermudanDates<T: RealExt> {
  /// Date at which the exercise opportunities are valued.
  pub valuation_date: Date,
  /// Converts each date to a year fraction from `valuation_date`.
  pub day_count: DayCountConvention,
  /// Permitted early exercise dates in chronological order.
  pub exercise_dates: Vec<Date>,
  pub(crate) coupon_dates: Vec<Date>,
  pub(crate) accrual_factors: Vec<T>,
}

impl<T: RealExt> BermudanDates<T> {
  /// Calendar schedule for [`BermudanSwaption::from_dates`].
  /// Panics unless each coupon date has one accrual factor.
  pub fn new(
    valuation_date: Date,
    day_count: DayCountConvention,
    exercise_dates: Vec<Date>,
    coupon_dates: Vec<Date>,
    accrual_factors: Vec<T>,
  ) -> Self {
    assert!(
      coupon_dates.len() == accrual_factors.len(),
      "accrual_factors must satisfy `coupon_dates.len() == accrual_factors.len()`, got \
       coupon_dates.len() = {}, accrual_factors.len() = {}",
      coupon_dates.len(),
      accrual_factors.len()
    );
    Self {
      valuation_date,
      day_count,
      exercise_dates,
      coupon_dates,
      accrual_factors,
    }
  }

  checked_inputs! {
    |p| Self::new(
      p.valuation_date,
      p.day_count,
      p.exercise_dates,
      p.coupon_dates,
      p.accrual_factors,
    );
    /// Dates on which the underlying swap exchanges coupons.
    coupon_dates: Vec<Date> => with_coupon_dates as [Date],
    /// One accrual factor per coupon date, in the same order.
    accrual_factors: Vec<T> => with_accrual_factors as [T],
  }
}

/// A lattice a [`BermudanSwaption`] prices on by backward induction; a custom one-factor tree
/// answers with [`one_factor_valuation`].
pub trait BermudanTree<T: RealExt> {
  /// Values the exercise opportunities on the supplied interest-rate model.
  fn bermudan_valuation(&self, swaption: &BermudanSwaption<T>) -> BermudanSwaptionValuation<T>;
}

/// Backward induction on any one-factor trinomial short-rate tree.
pub fn one_factor_valuation<T: RealExt, M: OneFactorShortRateModel<T>>(
  swaption: &BermudanSwaption<T>,
  tree: &TrinomialTree<T>,
  model: &M,
) -> BermudanSwaptionValuation<T> {
  BermudanSwaptionValuation {
    npv: price_on_one_factor_tree(swaption, tree, model),
    exercise_count: swaption.exercise_schedule.levels().len(),
  }
}

/// Joint `(x, y)` backward induction on a G2++ tree with correlated branches.
pub(crate) fn g2pp_valuation<T: RealExt>(
  swaption: &BermudanSwaption<T>,
  tree: &G2ppTree<T>,
) -> BermudanSwaptionValuation<T> {
  BermudanSwaptionValuation {
    npv: price_on_two_factor_tree(swaption, tree),
    exercise_count: swaption.exercise_schedule.levels().len(),
  }
}

fn snap_to_levels<T: RealExt>(
  valuation_date: Date,
  day_count: DayCountConvention,
  dt: T,
  dates: &[Date],
) -> Vec<usize> {
  dates
    .iter()
    .map(|&date| {
      let tau: T = day_count.year_fraction(valuation_date, date);

      (tau / dt).to_f64().unwrap_or(0.0).round().max(0.0) as usize
    })
    .collect()
}

fn price_on_one_factor_tree<T: RealExt, M: OneFactorShortRateModel<T>>(
  swaption: &BermudanSwaption<T>,
  tree: &TrinomialTree<T>,
  model: &M,
) -> T {
  let direction = swaption.direction;
  let notional = swaption.notional;
  let exercise_schedule = &swaption.exercise_schedule;
  let n_levels = tree.states.len();
  assert!(n_levels > 0, "tree must contain at least one level");
  let terminal = n_levels - 1;
  let dt = tree.dt;

  let zcb = backward_expectation(tree, model, |level, _| {
    if level == terminal {
      Array1::from_elem(tree.states[terminal].len(), T::one())
    } else {
      Array1::zeros(tree.states[level].len())
    }
  });

  let fixed_leg =
    backward_expectation_with_injection(tree, model, swaption.coupon_injection(n_levels));

  let direction_sign = match direction {
    SwaptionDirection::Payer => T::one(),
    SwaptionDirection::Receiver => -T::one(),
  };

  let intrinsic_at = |level: usize, node: usize| -> T {
    let p = zcb[level][node];
    let fixed = fixed_leg[level][node];
    let float = notional * (T::one() - p);
    direction_sign * (float - fixed)
  };

  let mut option = Array1::zeros(tree.states[terminal].len());
  if exercise_schedule.contains(terminal) {
    for node in 0..tree.states[terminal].len() {
      option[node] = intrinsic_at(terminal, node).max_or_nan(T::zero());
    }
  }

  for level in (0..terminal).rev() {
    let width = tree.states[level].len();
    let mut step = Array1::zeros(width);
    for node in 0..width {
      let branch = tree.branches[level][node];
      let expected = branch.down_probability * option[branch.center_index - 1]
        + branch.middle_probability * option[branch.center_index]
        + branch.up_probability * option[branch.center_index + 1];
      let time = T::from_usize_(level) * dt;
      let rate = model.short_rate(time, tree.states[level][node]);
      let discount = (-rate * dt).exp();
      step[node] = discount * expected;
    }

    if exercise_schedule.contains(level) {
      for node in 0..width {
        let intrinsic = intrinsic_at(level, node);
        step[node] = step[node].max_or_nan(intrinsic);
      }
    }

    option = step;
  }

  option[0]
}

fn backward_expectation<T: RealExt, M: OneFactorShortRateModel<T>>(
  tree: &TrinomialTree<T>,
  model: &M,
  seed: impl Fn(usize, &TrinomialTree<T>) -> Array1<T>,
) -> Vec<Array1<T>> {
  let n_levels = tree.states.len();
  let terminal = n_levels - 1;
  let dt = tree.dt;

  let mut storage: Vec<Array1<T>> = (0..n_levels)
    .map(|level| Array1::zeros(tree.states[level].len()))
    .collect();
  storage[terminal] = seed(terminal, tree);

  let mut values = storage[terminal].clone();
  for level in (0..terminal).rev() {
    let width = tree.states[level].len();
    let mut step = Array1::zeros(width);
    for node in 0..width {
      let branch = tree.branches[level][node];
      let expected = branch.down_probability * values[branch.center_index - 1]
        + branch.middle_probability * values[branch.center_index]
        + branch.up_probability * values[branch.center_index + 1];
      let time = T::from_usize_(level) * dt;
      let rate = model.short_rate(time, tree.states[level][node]);
      let discount = (-rate * dt).exp();
      step[node] = discount * expected;
    }
    values = step.clone();
    storage[level] = step;
  }

  storage
}

fn backward_expectation_with_injection<T: RealExt, M: OneFactorShortRateModel<T>>(
  tree: &TrinomialTree<T>,
  model: &M,
  injection: impl Fn(usize) -> T,
) -> Vec<Array1<T>> {
  let n_levels = tree.states.len();
  let terminal = n_levels - 1;
  let dt = tree.dt;

  let mut storage: Vec<Array1<T>> = (0..n_levels)
    .map(|level| Array1::zeros(tree.states[level].len()))
    .collect();

  let terminal_inject = injection(terminal);
  let mut values = Array1::from_elem(tree.states[terminal].len(), terminal_inject);
  storage[terminal] = values.clone();

  for level in (0..terminal).rev() {
    let width = tree.states[level].len();
    let mut step = Array1::zeros(width);
    for node in 0..width {
      let branch = tree.branches[level][node];
      let expected = branch.down_probability * values[branch.center_index - 1]
        + branch.middle_probability * values[branch.center_index]
        + branch.up_probability * values[branch.center_index + 1];
      let time = T::from_usize_(level) * dt;
      let rate = model.short_rate(time, tree.states[level][node]);
      let discount = (-rate * dt).exp();
      step[node] = discount * expected;
    }

    let inject = injection(level);
    if inject != T::zero() {
      step.mapv_inplace(|v| v + inject);
    }
    values = step.clone();
    storage[level] = step;
  }

  storage
}

fn price_on_two_factor_tree<T: RealExt>(swaption: &BermudanSwaption<T>, tree: &G2ppTree<T>) -> T {
  let direction = swaption.direction;
  let notional = swaption.notional;
  let exercise_schedule = &swaption.exercise_schedule;
  let (x_tree, y_tree, model) = (tree.x_tree(), tree.y_tree(), tree.model());
  let n_levels = x_tree.states.len();
  assert!(n_levels > 0, "G2++ tree must contain at least one level");
  let terminal = n_levels - 1;
  let dt = tree.dt();

  let zcb = backward_expectation_2d(tree, |level, _| {
    let x_width = x_tree.states[level].len();
    let y_width = y_tree.states[level].len();
    if level == terminal {
      Array2::from_elem((x_width, y_width), T::one())
    } else {
      Array2::zeros((x_width, y_width))
    }
  });

  let fixed_leg = backward_expectation_2d_with_injection(tree, swaption.coupon_injection(n_levels));

  let direction_sign = match direction {
    SwaptionDirection::Payer => T::one(),
    SwaptionDirection::Receiver => -T::one(),
  };

  let intrinsic = |level: usize, ix: usize, iy: usize| -> T {
    let p = zcb[level][[ix, iy]];
    let fixed = fixed_leg[level][[ix, iy]];
    let float = notional * (T::one() - p);
    direction_sign * (float - fixed)
  };

  let x_width_terminal = x_tree.states[terminal].len();
  let y_width_terminal = y_tree.states[terminal].len();
  let mut option = Array2::zeros((x_width_terminal, y_width_terminal));
  if exercise_schedule.contains(terminal) {
    for ix in 0..x_width_terminal {
      for iy in 0..y_width_terminal {
        option[[ix, iy]] = intrinsic(terminal, ix, iy).max_or_nan(T::zero());
      }
    }
  }

  for level in (0..terminal).rev() {
    let x_width = x_tree.states[level].len();
    let y_width = y_tree.states[level].len();
    let mut step = Array2::zeros((x_width, y_width));
    let time = T::from_usize_(level) * dt;
    let rho = model.correlation();
    for ix in 0..x_width {
      let x_branch = x_tree.branches[level][ix];
      let x_children = [
        x_branch.center_index - 1,
        x_branch.center_index,
        x_branch.center_index + 1,
      ];
      for iy in 0..y_width {
        let y_branch = y_tree.branches[level][iy];
        let y_children = [
          y_branch.center_index - 1,
          y_branch.center_index,
          y_branch.center_index + 1,
        ];
        let joint = correlated_joint_probabilities(x_branch, y_branch, rho);
        let mut expected = T::zero();
        for ax in 0..3 {
          for ay in 0..3 {
            expected += joint[ax][ay] * option[[x_children[ax], y_children[ay]]];
          }
        }
        let rate = model.short_rate(time, x_tree.states[level][ix], y_tree.states[level][iy]);
        step[[ix, iy]] = (-rate * dt).exp() * expected;
      }
    }

    if exercise_schedule.contains(level) {
      for ix in 0..x_width {
        for iy in 0..y_width {
          let ex = intrinsic(level, ix, iy);
          step[[ix, iy]] = step[[ix, iy]].max_or_nan(ex);
        }
      }
    }

    option = step;
  }

  option[[0, 0]]
}

fn backward_expectation_2d<T: RealExt>(
  tree: &G2ppTree<T>,
  seed: impl Fn(usize, &G2ppTree<T>) -> Array2<T>,
) -> Vec<Array2<T>> {
  let (x_tree, y_tree, model) = (tree.x_tree(), tree.y_tree(), tree.model());
  let n_levels = x_tree.states.len();
  let terminal = n_levels - 1;
  let dt = tree.dt();
  let rho = model.correlation();

  let mut storage: Vec<Array2<T>> = (0..n_levels)
    .map(|level| Array2::zeros((x_tree.states[level].len(), y_tree.states[level].len())))
    .collect();
  storage[terminal] = seed(terminal, tree);

  let mut values = storage[terminal].clone();
  for level in (0..terminal).rev() {
    let x_width = x_tree.states[level].len();
    let y_width = y_tree.states[level].len();
    let mut step = Array2::zeros((x_width, y_width));
    let time = T::from_usize_(level) * dt;
    for ix in 0..x_width {
      let x_branch = x_tree.branches[level][ix];
      let x_children = [
        x_branch.center_index - 1,
        x_branch.center_index,
        x_branch.center_index + 1,
      ];
      for iy in 0..y_width {
        let y_branch = y_tree.branches[level][iy];
        let y_children = [
          y_branch.center_index - 1,
          y_branch.center_index,
          y_branch.center_index + 1,
        ];
        let joint = correlated_joint_probabilities(x_branch, y_branch, rho);
        let mut expected = T::zero();
        for ax in 0..3 {
          for ay in 0..3 {
            expected += joint[ax][ay] * values[[x_children[ax], y_children[ay]]];
          }
        }
        let rate = model.short_rate(time, x_tree.states[level][ix], y_tree.states[level][iy]);
        step[[ix, iy]] = (-rate * dt).exp() * expected;
      }
    }
    values = step.clone();
    storage[level] = step;
  }

  storage
}

fn backward_expectation_2d_with_injection<T: RealExt>(
  tree: &G2ppTree<T>,
  injection: impl Fn(usize) -> T,
) -> Vec<Array2<T>> {
  let (x_tree, y_tree, model) = (tree.x_tree(), tree.y_tree(), tree.model());
  let n_levels = x_tree.states.len();
  let terminal = n_levels - 1;
  let dt = tree.dt();
  let rho = model.correlation();

  let mut storage: Vec<Array2<T>> = (0..n_levels)
    .map(|level| Array2::zeros((x_tree.states[level].len(), y_tree.states[level].len())))
    .collect();
  let terminal_inject = injection(terminal);
  let mut values = Array2::from_elem(
    (x_tree.states[terminal].len(), y_tree.states[terminal].len()),
    terminal_inject,
  );
  storage[terminal] = values.clone();

  for level in (0..terminal).rev() {
    let x_width = x_tree.states[level].len();
    let y_width = y_tree.states[level].len();
    let mut step = Array2::zeros((x_width, y_width));
    let time = T::from_usize_(level) * dt;
    for ix in 0..x_width {
      let x_branch = x_tree.branches[level][ix];
      let x_children = [
        x_branch.center_index - 1,
        x_branch.center_index,
        x_branch.center_index + 1,
      ];
      for iy in 0..y_width {
        let y_branch = y_tree.branches[level][iy];
        let y_children = [
          y_branch.center_index - 1,
          y_branch.center_index,
          y_branch.center_index + 1,
        ];
        let joint = correlated_joint_probabilities(x_branch, y_branch, rho);
        let mut expected = T::zero();
        for ax in 0..3 {
          for ay in 0..3 {
            expected += joint[ax][ay] * values[[x_children[ax], y_children[ay]]];
          }
        }
        let rate = model.short_rate(time, x_tree.states[level][ix], y_tree.states[level][iy]);
        step[[ix, iy]] = (-rate * dt).exp() * expected;
      }
    }

    let inject = injection(level);
    if inject != T::zero() {
      step.mapv_inplace(|v| v + inject);
    }
    values = step.clone();
    storage[level] = step;
  }

  storage
}
