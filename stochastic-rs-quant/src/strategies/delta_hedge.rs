//! Delta hedge of one option position: its share count, cost, running profit and moneyness.
//!
//! $$
//! \Delta_t=\partial_S V(t,S_t),\quad d\Pi_t=dV_t-\Delta_t dS_t
//! $$
//!
use crate::Moneyness;
use crate::OptionType;
use crate::error::check_finite;
use crate::error::check_nonnegative;
use crate::error::check_positive;

/// The option being hedged and the moneyness thresholds that classify it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DeltaHedgeSpec {
  pub(crate) c: f64,
  pub(crate) c_premium: f64,
  pub(crate) c_delta: f64,
  pub(crate) k: f64,
  pub(crate) s: f64,
  pub(crate) s0: f64,
  pub(crate) contract_size: f64,
  /// Call or put being hedged.
  pub option_type: OptionType,
  pub(crate) dotm_threshold: f64,
  pub(crate) ditm_threshold: f64,
  pub(crate) atm_threshold: f64,
  pub(crate) itm_threshold: f64,
}

impl DeltaHedgeSpec {
  /// Open at spot `s` and premium `c` with deep OTM and deep ITM cutoffs of 0.9 and 1.1.
  /// The default ATM interval is `[0.99, 1]`. Ratios above 1 are classified as ITM first.
  /// Panics on non-finite inputs or non-positive strike, spot or contract size.
  pub fn new(
    option_type: OptionType,
    k: f64,
    contract_size: f64,
    s: f64,
    c: f64,
    c_delta: f64,
  ) -> Self {
    check_positive("k", k);
    check_positive("contract_size", contract_size);
    check_positive("s", s);
    check_finite("c", c);
    check_finite("c_delta", c_delta);
    Self {
      c,
      c_premium: c,
      c_delta,
      k,
      s,
      s0: s,
      contract_size,
      option_type,
      dotm_threshold: 0.9,
      ditm_threshold: 1.1,
      atm_threshold: 0.99,
      itm_threshold: 1.0,
    }
  }

  checked_inputs! {
    |p| Self {
      c_premium: p.c_premium,
      s0: p.s0,
      dotm_threshold: p.dotm_threshold,
      ditm_threshold: p.ditm_threshold,
      atm_threshold: p.atm_threshold,
      itm_threshold: p.itm_threshold,
      ..Self::new(p.option_type, p.k, p.contract_size, p.s, p.c, p.c_delta)
    };
    /// Current option value used by strategy/PnL routines.
    c: f64 => with_c,
    /// The option's delta
    c_delta: f64 => with_c_delta,
    /// Strike price
    k: f64 => with_k,
    /// Spot price.
    s: f64 => with_s,
    /// The size of the option contract
    contract_size: f64 => with_contract_size,
  }

  /// Initial spot price.
  pub fn s0(&self) -> f64 {
    self.s0
  }

  /// The option's premium
  pub fn c_premium(&self) -> f64 {
    self.c_premium
  }

  /// Deep out-of-the-money threshold
  pub fn dotm_threshold(&self) -> f64 {
    self.dotm_threshold
  }

  /// Deep in-the-money threshold
  pub fn ditm_threshold(&self) -> f64 {
    self.ditm_threshold
  }

  /// At-the-money threshold
  pub fn atm_threshold(&self) -> f64 {
    self.atm_threshold
  }

  /// Center of the ATM band, applied after the ITM checks.
  pub fn itm_threshold(&self) -> f64 {
    self.itm_threshold
  }

  /// Supply the original spot and premium for an existing position.
  /// Panics on non-finite inputs or a non-positive entry spot.
  #[must_use]
  pub fn with_entry(mut self, s0: f64, c_premium: f64) -> Self {
    check_positive("s0", s0);
    check_finite("c_premium", c_premium);
    self.s0 = s0;
    self.c_premium = c_premium;
    self
  }

  /// Set the deep out-of-the-money cutoff. Panics on a negative or non-finite ratio.
  #[must_use]
  pub fn with_dotm_threshold(mut self, dotm_threshold: f64) -> Self {
    check_nonnegative("dotm_threshold", dotm_threshold);
    self.dotm_threshold = dotm_threshold;
    self
  }

  /// Set the deep in-the-money cutoff. Panics on a negative or non-finite ratio.
  #[must_use]
  pub fn with_ditm_threshold(mut self, ditm_threshold: f64) -> Self {
    check_nonnegative("ditm_threshold", ditm_threshold);
    self.ditm_threshold = ditm_threshold;
    self
  }

  /// Set the ATM half-width to `1 - atm_threshold`. Panics outside `[0, 1]`.
  #[must_use]
  pub fn with_atm_threshold(mut self, atm_threshold: f64) -> Self {
    assert!(
      (0.0..=1.0).contains(&atm_threshold),
      "atm_threshold must satisfy `(0.0..=1.0).contains(&atm_threshold)`, got atm_threshold = {atm_threshold:?}"
    );
    self.atm_threshold = atm_threshold;
    self
  }

  /// Set the center of the ATM band. Ratios above 1 still count as ITM or deep ITM.
  /// Panics on a negative or non-finite ratio.
  #[must_use]
  pub fn with_itm_threshold(mut self, itm_threshold: f64) -> Self {
    check_nonnegative("itm_threshold", itm_threshold);
    self.itm_threshold = itm_threshold;
    self
  }
}

/// Delta hedge of one option position: `c_delta · contract_size` shares against the premium.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DeltaHedge {
  /// The hedged option and its thresholds.
  pub spec: DeltaHedgeSpec,
}

impl DeltaHedge {
  /// Stores the option and underlying inputs for the hedge.
  pub fn new(spec: DeltaHedgeSpec) -> Self {
    Self { spec }
  }

  /// Cost of the shares at the current spot less the premium on the full contract.
  pub fn hedge_cost(&self) -> f64 {
    self.hedge_shares() * self.spec.s - (self.spec.c_premium * self.spec.contract_size)
  }

  /// Mark-to-market profit of the current hedge position.
  pub fn current_hedge_profit(&self) -> f64 {
    let option_profit = (self.spec.c_premium - self.spec.c) * self.spec.contract_size;
    let stock_profit = (self.spec.s - self.spec.s0) * self.hedge_shares();
    option_profit + stock_profit
  }

  /// Signed number of underlying units held as a hedge.
  pub fn hedge_shares(&self) -> f64 {
    self.spec.c_delta * self.spec.contract_size
  }

  /// Bucket of the ratio `S/K` (call) or `K/S` (put): deep ITM above `ditm_threshold`, ITM above
  /// 1, ATM within `1 − atm_threshold` of `itm_threshold`, deep OTM below `dotm_threshold`.
  pub fn moneyness(&self) -> Moneyness {
    let spec = &self.spec;
    let moneyness_ratio = match spec.option_type {
      OptionType::Call => spec.s / spec.k,
      OptionType::Put => spec.k / spec.s,
    };

    if moneyness_ratio > spec.ditm_threshold {
      Moneyness::DeepInTheMoney
    } else if moneyness_ratio > 1.0 {
      Moneyness::InTheMoney
    } else if (moneyness_ratio - spec.itm_threshold).abs() <= (1.0 - spec.atm_threshold) {
      Moneyness::AtTheMoney
    } else if moneyness_ratio < spec.dotm_threshold {
      Moneyness::DeepOutOfTheMoney
    } else {
      Moneyness::OutOfTheMoney
    }
  }
}
