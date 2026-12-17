//! Bermudan swaption on a short-rate trinomial lattice, the swap reduced to zero-coupon bonds:
//!
//! $$
//! V_{\mathrm{float}}(t)=N\\,\bigl\[1-P(t,T_N)\bigr\],\qquad
//! V_{\mathrm{fixed}}(t)=N\\,K\\,\sum_{T_i>t}\delta_i\\,P(t,T_i)
//! $$
//! so `V_swap = V_float ± V_fixed` at every node by backward induction, exercise at chosen levels.
//! Reference: Hull & White (1994), J. Deriv. 2(1), 7–16, DOI 10.3905/jod.1994.407902
//! Reference: Brigo & Mercurio (2006), 2nd ed., §13, DOI 10.1007/978-3-540-34604-3

use chrono::NaiveDate;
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
pub struct BermudanSwaption<T: RealExt> {
  /// Payoff direction.
  pub direction: SwaptionDirection,
  /// Fixed strike $K$.
  pub strike: T,
  /// Swap notional.
  pub notional: T,
  /// Tree levels at which the holder may exercise.
  pub exercise_schedule: ExerciseSchedule,
  /// Tree levels carrying fixed-leg coupon payments.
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

  /// Net present value and number of exercise opportunities on the tree.
  pub fn valuation(&self, tree: &impl BermudanTree<T>) -> BermudanSwaptionValuation<T> {
    tree.bermudan_valuation(self)
  }

  /// Discounted net cash flows from the position holder's perspective.
  pub fn npv(&self, tree: &impl BermudanTree<T>) -> T {
    self.valuation(tree).npv
  }

  /// Snaps each date to the nearest level of a tree stepping by `dt` years from the valuation
  /// date; panics unless `coupon_dates` and `accrual_factors` have one length.
  pub fn from_dates(
    direction: SwaptionDirection,
    strike: T,
    notional: T,
    dates: &BermudanDates<T>,
    dt: T,
  ) -> Self {
    let levels = |of: &[NaiveDate]| snap_to_levels(dates.valuation_date, dates.day_count, dt, of);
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
pub struct BermudanDates<T: RealExt> {
  /// Date at which the exercise opportunities are valued.
  pub valuation_date: NaiveDate,
  /// Converts each date to a year fraction from `valuation_date`.
  pub day_count: DayCountConvention,
  /// Permitted early exercise dates in chronological order.
  pub exercise_dates: Vec<NaiveDate>,
  /// Dates on which the underlying swap exchanges coupons.
  pub coupon_dates: Vec<NaiveDate>,
  /// One accrual factor per coupon date, in the same order.
  pub accrual_factors: Vec<T>,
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
    exercise_count: swaption.exercise_schedule.levels.len(),
  }
}

/// Joint `(x, y)` backward induction on a G2++ tree with correlated branches.
pub(crate) fn g2pp_valuation<T: RealExt>(
  swaption: &BermudanSwaption<T>,
  tree: &G2ppTree<T>,
) -> BermudanSwaptionValuation<T> {
  BermudanSwaptionValuation {
    npv: price_on_two_factor_tree(swaption, tree),
    exercise_count: swaption.exercise_schedule.levels.len(),
  }
}

fn snap_to_levels<T: RealExt>(
  valuation_date: NaiveDate,
  day_count: DayCountConvention,
  dt: T,
  dates: &[NaiveDate],
) -> Vec<usize> {
  dates
    .iter()
    .map(|&date| {
      let tau: T = day_count.year_fraction(valuation_date, date);

      (tau / dt).to_f64().unwrap_or(0.0).round().max(0.0) as usize
    })
    .collect()
}

// All three claims use the same discounted transition and only read the next level.
#[derive(Clone, Copy)]
struct Node<T> {
  bond: T,
  fixed: T,
  option: T,
}

impl<T: RealExt> BermudanSwaption<T> {
  fn coupon_at(&self, level: usize) -> T {
    let coupons = &self.coupon_schedule;
    coupons
      .levels
      .iter()
      .position(|&l| l == level)
      .map_or(T::zero(), |i| {
        self.notional * self.strike * coupons.accrual_factors[i]
      })
  }

  fn intrinsic(&self, bond: T, fixed: T) -> T {
    let sign = match self.direction {
      SwaptionDirection::Payer => T::one(),
      SwaptionDirection::Receiver => -T::one(),
    };
    sign * (self.notional * (T::one() - bond) - fixed)
  }

  fn terminal_node(&self, terminal: usize) -> Node<T> {
    let fixed = self.coupon_at(terminal);
    let option = if self.exercise_schedule.contains(terminal) {
      self.intrinsic(T::one(), fixed).max(T::zero())
    } else {
      T::zero()
    };
    Node {
      bond: T::one(),
      fixed,
      option,
    }
  }

  fn rollback(&self, expected: Node<T>, discount: T, coupon: T, exercise: bool) -> Node<T> {
    let bond = discount * expected.bond;
    let mut fixed = discount * expected.fixed;
    if coupon != T::zero() {
      fixed += coupon;
    }
    let mut option = discount * expected.option;
    if exercise {
      option = option.max(self.intrinsic(bond, fixed));
    }
    Node {
      bond,
      fixed,
      option,
    }
  }
}

fn price_on_one_factor_tree<T: RealExt, M: OneFactorShortRateModel<T>>(
  swaption: &BermudanSwaption<T>,
  tree: &TrinomialTree<T>,
  model: &M,
) -> T {
  let n_levels = tree.states.len();
  assert!(n_levels > 0, "tree must contain at least one level");
  let terminal = n_levels - 1;
  let dt = tree.dt;
  let mut values = Array1::from_elem(
    tree.states[terminal].len(),
    swaption.terminal_node(terminal),
  );
  let mut step = values.clone();
  for level in (0..terminal).rev() {
    let time = T::from_usize_(level) * dt;
    let coupon = swaption.coupon_at(level);
    let exercise = swaption.exercise_schedule.contains(level);
    for node in 0..tree.states[level].len() {
      let branch = tree.branches[level][node];
      let center = branch.center_index;
      let down = values[center - 1];
      let middle = values[center];
      let up = values[center + 1];
      let mean = |a, b, c| {
        branch.down_probability * a + branch.middle_probability * b + branch.up_probability * c
      };
      let expected = Node {
        bond: mean(down.bond, middle.bond, up.bond),
        fixed: mean(down.fixed, middle.fixed, up.fixed),
        option: mean(down.option, middle.option, up.option),
      };
      let rate = model.short_rate(time, tree.states[level][node]);
      step[node] = swaption.rollback(expected, (-rate * dt).exp(), coupon, exercise);
    }
    std::mem::swap(&mut values, &mut step);
  }
  values[0].option
}

fn price_on_two_factor_tree<T: RealExt>(swaption: &BermudanSwaption<T>, tree: &G2ppTree<T>) -> T {
  let n_levels = tree.x_tree.states.len();
  assert!(n_levels > 0, "G2++ tree must contain at least one level");
  let terminal = n_levels - 1;
  let dt = tree.dt;
  let rho = tree.model.correlation();
  let shape = (
    tree.x_tree.states[terminal].len(),
    tree.y_tree.states[terminal].len(),
  );
  let mut values = Array2::from_elem(shape, swaption.terminal_node(terminal));
  let mut step = values.clone();
  for level in (0..terminal).rev() {
    let time = T::from_usize_(level) * dt;
    let coupon = swaption.coupon_at(level);
    let exercise = swaption.exercise_schedule.contains(level);
    for (ix, &x) in tree.x_tree.states[level].iter().enumerate() {
      let bx = tree.x_tree.branches[level][ix];
      for (iy, &y) in tree.y_tree.states[level].iter().enumerate() {
        let by = tree.y_tree.branches[level][iy];
        let joint = correlated_joint_probabilities(bx, by, rho);
        let mut expected = Node {
          bond: T::zero(),
          fixed: T::zero(),
          option: T::zero(),
        };
        for (ax, row) in joint.iter().enumerate() {
          for (ay, &p) in row.iter().enumerate() {
            let child = values[[bx.center_index - 1 + ax, by.center_index - 1 + ay]];
            expected.bond += p * child.bond;
            expected.fixed += p * child.fixed;
            expected.option += p * child.option;
          }
        }
        let rate = tree.model.short_rate(time, x, y);
        step[[ix, iy]] = swaption.rollback(expected, (-rate * dt).exp(), coupon, exercise);
      }
    }
    std::mem::swap(&mut values, &mut step);
  }
  values[[0, 0]].option
}
