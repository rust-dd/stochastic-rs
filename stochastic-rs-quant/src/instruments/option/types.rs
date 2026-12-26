//! Common types shared by cap, floor, collar and swaption instruments.

use std::fmt::Display;

use crate::traits::RealExt;

/// Rate option payoff family.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterestRateOptionKind {
  /// Cap — call on the forward rate: payoff $(L-K)^+$ per caplet.
  #[default]
  Cap,
  /// Floor — put on the forward rate: payoff $(K-L)^+$ per floorlet.
  Floor,
}

impl Display for InterestRateOptionKind {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Cap => write!(f, "Cap"),
      Self::Floor => write!(f, "Floor"),
    }
  }
}

/// Payer or receiver of a swap, and of a swaption on one.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwaptionDirection {
  /// Pay fixed, receive floating — call on the forward swap rate.
  #[default]
  Payer,
  /// Receive fixed, pay floating — put on the forward swap rate.
  Receiver,
}

impl Display for SwaptionDirection {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Payer => write!(f, "Payer"),
      Self::Receiver => write!(f, "Receiver"),
    }
  }
}

/// Family a volatility quote belongs to.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VolatilityQuoteKind {
  /// Lognormal (Black-76) volatility.
  #[default]
  Lognormal,
  /// Normal (Bachelier) volatility.
  Normal,
}

impl Display for VolatilityQuoteKind {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Lognormal => write!(f, "Lognormal"),
      Self::Normal => write!(f, "Normal"),
    }
  }
}

/// Cap / Floor valuation summary.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CapFloorValuation<T: RealExt> {
  /// Total dirty present value.
  pub npv: T,
  /// Discounted cap/floor annuity $\sum_i P(t,t_i)\\,\alpha_i\\,N_i$.
  pub annuity: T,
  /// Per-caplet / per-floorlet prices in chronological order.
  pub caplet_prices: Vec<T>,
  /// Per-caplet forward rates in chronological order.
  pub forward_rates: Vec<T>,
  /// Per-caplet accrual factors in chronological order.
  pub accrual_factors: Vec<T>,
}

/// Collar valuation summary.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CollarValuation<T: RealExt> {
  /// Total net present value (long cap minus long floor, or vice versa).
  pub npv: T,
  /// Cap leg valuation.
  pub cap: CapFloorValuation<T>,
  /// Floor leg valuation.
  pub floor: CapFloorValuation<T>,
}

/// European swaption valuation summary.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SwaptionValuation<T: RealExt> {
  /// Present value at the valuation date.
  pub npv: T,
  /// Forward swap rate implied by the current curves.
  pub forward_swap_rate: T,
  /// Fixed-leg annuity $\sum_j D(t_j)\\,\delta_j\\,N_j$.
  pub annuity: T,
  /// Year fraction from valuation date to exercise.
  pub tau: T,
  /// Effective volatility used by the pricer.
  pub volatility: T,
  /// Quote family of the volatility above.
  pub volatility_quote: VolatilityQuoteKind,
}

/// Bermudan swaption valuation summary.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BermudanSwaptionValuation<T: RealExt> {
  /// Present value at the tree root.
  pub npv: T,
  /// Number of exercise dates considered.
  pub exercise_count: usize,
}

impl<T: RealExt> BermudanSwaptionValuation<T> {
  /// Report the root value and number of exercise dates evaluated by the tree.
  pub const fn new(npv: T, exercise_count: usize) -> Self {
    Self {
      npv,
      exercise_count,
    }
  }
}

/// Exercise schedule for a Bermudan swaption expressed as tree levels.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ExerciseSchedule {
  levels: Vec<usize>,
}

impl ExerciseSchedule {
  /// Sorts the exercise levels and keeps one occurrence of each level.
  pub fn new(mut levels: Vec<usize>) -> Self {
    levels.sort_unstable();
    levels.dedup();
    Self { levels }
  }

  /// Sorted, unique tree levels at which the holder may exercise.
  pub fn levels(&self) -> &[usize] {
    &self.levels
  }

  /// Replace the exercise levels, sorting them and dropping duplicates.
  #[must_use]
  pub fn with_levels(self, levels: Vec<usize>) -> Self {
    Self::new(levels)
  }

  /// True when the schedule contains the given level.
  pub fn contains(&self, level: usize) -> bool {
    self.levels.binary_search(&level).is_ok()
  }
}

/// Fixed coupon schedule for a tree-priced swaption expressed as tree levels.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TreeCouponSchedule<T: RealExt> {
  pub(crate) levels: Vec<usize>,
  pub(crate) accrual_factors: Vec<T>,
}

impl<T: RealExt> TreeCouponSchedule<T> {
  /// Preserves input order. Panics unless the number of coupon levels equals the number of accrual
  /// factors.
  pub fn new(levels: Vec<usize>, accrual_factors: Vec<T>) -> Self {
    assert!(
      levels.len() == accrual_factors.len(),
      "accrual_factors must satisfy `levels.len() == accrual_factors.len()`, got \
       levels.len() = {}, accrual_factors.len() = {}",
      levels.len(),
      accrual_factors.len()
    );
    Self {
      levels,
      accrual_factors,
    }
  }

  checked_inputs! {
    /// Tree levels at which fixed-leg coupons are paid.
    levels: Vec<usize> => with_levels as [usize],
    /// Accrual factors $\delta_j$ in the same order as the levels.
    accrual_factors: Vec<T> => with_accrual_factors as [T],
  }
}
