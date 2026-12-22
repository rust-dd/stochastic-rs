//! The exotic contracts: each option's terms, apart from the model that prices it and the query.

use ndarray::Array1;

use crate::OptionType;
use crate::error::check_finite;
use crate::error::check_nonnegative;
use crate::pricing::autocallable::KnockInStyle;
use crate::pricing::barrier::BarrierType;
use crate::pricing::compound::CompoundType;

/// A knock-out pays `rebate` when the barrier is hit; a knock-in pays it at expiry if it never
/// knocked in.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BarrierOption {
  /// Exercise price in units of the underlying.
  pub strike: f64,
  /// Underlying level that changes the option's activation state.
  pub barrier: f64,
  /// Amount returned when the barrier rule cancels the payoff.
  pub rebate: f64,
  /// Direction of the crossing and whether it activates or cancels the payoff.
  pub barrier_type: BarrierType,
  /// Direction of the exercise payoff.
  pub option_type: OptionType,
}

impl BarrierOption {
  /// The rebate is a cash amount, independent of the strike.
  pub const fn new(
    strike: f64,
    barrier: f64,
    rebate: f64,
    barrier_type: BarrierType,
    option_type: OptionType,
  ) -> Self {
    Self {
      strike,
      barrier,
      rebate,
      barrier_type,
      option_type,
    }
  }
}

/// A double knock-out, alive while the spot stays strictly between `lower` and `upper`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DoubleBarrierOption {
  /// Exercise price in units of the underlying.
  pub strike: f64,
  /// Lower monitoring barrier for the underlying price.
  pub lower: f64,
  /// Upper monitoring barrier for the underlying price.
  pub upper: f64,
  /// Direction of the exercise payoff.
  pub option_type: OptionType,
}

impl DoubleBarrierOption {
  /// Monitoring uses the open interval between the two barriers.
  pub const fn new(strike: f64, lower: f64, upper: f64, option_type: OptionType) -> Self {
    Self {
      strike,
      lower,
      upper,
      option_type,
    }
  }
}

/// Floating-strike when `strike` is `None`; a running extreme left `None` is the spot.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LookbackOption {
  /// Exercise price in units of the underlying.
  pub strike: Option<f64>,
  /// Lowest underlying price observed before valuation.
  pub running_min: Option<f64>,
  /// Highest underlying price observed before valuation.
  pub running_max: Option<f64>,
  /// Direction of the exercise payoff.
  pub option_type: OptionType,
}

impl LookbackOption {
  /// Supply a strike for a fixed-strike payoff and any extrema already observed.
  pub const fn new(
    strike: Option<f64>,
    running_min: Option<f64>,
    running_max: Option<f64>,
    option_type: OptionType,
  ) -> Self {
    Self {
      strike,
      running_min,
      running_max,
      option_type,
    }
  }
}

/// At `choice_time` the holder takes the call or the put at `strike`, both expiring at the query's
/// `tau`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ChooserOption {
  /// Exercise price in units of the underlying.
  pub strike: f64,
  /// Time at which the holder chooses between the two contracts.
  pub choice_time: f64,
}

impl ChooserOption {
  /// Choice time is in years from valuation. Both options share a strike.
  pub const fn new(strike: f64, choice_time: f64) -> Self {
    Self {
      strike,
      choice_time,
    }
  }
}

/// At `choice_time` the holder takes the call or the put, each with its own strike and maturity.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ComplexChooserOption {
  /// Exercise price of the call selected by the holder.
  pub call_strike: f64,
  /// Time to expiry of the call alternative, in years.
  pub call_tau: f64,
  /// Exercise price of the put selected by the holder.
  pub put_strike: f64,
  /// Time to expiry of the put alternative in years.
  pub put_tau: f64,
  /// Time at which the holder chooses between the two contracts.
  pub choice_time: f64,
}

impl ComplexChooserOption {
  /// The two expiries and the choice time are measured from valuation in years.
  pub const fn new(
    call_strike: f64,
    call_tau: f64,
    put_strike: f64,
    put_tau: f64,
    choice_time: f64,
  ) -> Self {
    Self {
      call_strike,
      call_tau,
      put_strike,
      put_tau,
      choice_time,
    }
  }
}

/// The strike is `moneyness` times the spot at `start_time`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ForwardStartOption {
  /// Strike expressed relative to the reference asset level.
  pub moneyness: f64,
  /// First time at which the payoff starts accumulating.
  pub start_time: f64,
  /// Direction of the exercise payoff.
  pub option_type: OptionType,
}

impl ForwardStartOption {
  /// Moneyness multiplies the spot observed at the start time.
  pub const fn new(moneyness: f64, start_time: f64, option_type: OptionType) -> Self {
    Self {
      moneyness,
      start_time,
      option_type,
    }
  }
}

/// The outer option expires at `outer_tau` on the inner one, which expires at the query's `tau`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CompoundOption {
  /// Price paid to exercise the option on the underlying contract.
  pub outer_strike: f64,
  /// Time in years to the first exercise decision.
  pub outer_tau: f64,
  /// Strike of the underlying option.
  pub inner_strike: f64,
  /// Specifies the option on each of the two exercise dates.
  pub compound_type: CompoundType,
}

impl CompoundOption {
  /// The compound type specifies both the outer and inner exercise directions.
  pub const fn new(
    outer_strike: f64,
    outer_tau: f64,
    inner_strike: f64,
    compound_type: CompoundType,
  ) -> Self {
    Self {
      outer_strike,
      outer_tau,
      inner_strike,
      compound_type,
    }
  }
}

/// Each of `periods` equal returns is floored and capped locally, and their sum globally.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CliquetOption {
  /// Principal used to scale the cash flows.
  pub notional: f64,
  /// Number of accrual periods in the schedule.
  pub periods: usize,
  /// Lower bound on each period's credited return.
  pub local_floor: Option<f64>,
  /// Upper bound on each period's credited return.
  pub local_cap: Option<f64>,
  /// Lower bound on the aggregate payoff.
  pub global_floor: Option<f64>,
  /// Upper bound on the aggregate payoff.
  pub global_cap: Option<f64>,
}

impl CliquetOption {
  /// A missing cap or floor leaves the corresponding return unbounded on that side.
  pub const fn new(
    notional: f64,
    periods: usize,
    local_floor: Option<f64>,
    local_cap: Option<f64>,
    global_floor: Option<f64>,
    global_cap: Option<f64>,
  ) -> Self {
    Self {
      notional,
      periods,
      local_floor,
      local_cap,
      global_floor,
      global_cap,
    }
  }
}

/// The long side receives `notional` times the realised variance less `strike_variance`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VarianceSwapTerms {
  strike_variance: f64,
  notional: f64,
}

impl VarianceSwapTerms {
  /// Set the fixed variance and signed exposure. Panics on a negative strike or non-finite input.
  pub fn new(strike_variance: f64, notional: f64) -> Self {
    check_nonnegative("strike_variance", strike_variance);
    check_finite("notional", notional);
    Self {
      strike_variance,
      notional,
    }
  }

  checked_inputs! {
    /// Fixed variance strike used to settle the swap.
    strike_variance: f64 => with_strike_variance,
    /// Principal used to scale the cash flows.
    notional: f64 => with_notional,
  }
}

/// The barriers are fractions of the spot at inception; `coupon` is paid per period.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AutocallableNote {
  /// Principal used to scale the cash flows.
  pub notional: f64,
  /// Grid times at which the contract conditions are checked.
  pub observation_times: Array1<f64>,
  /// Observation level triggering an early redemption.
  pub autocall_barrier: f64,
  /// Observation threshold required for a coupon payment.
  pub coupon_barrier: f64,
  /// Fraction of notional paid at each observation that meets the coupon condition.
  pub coupon: f64,
  /// Level that activates the contingent payoff.
  pub knock_in_barrier: f64,
  /// Monitoring rule for the knock-in condition.
  pub knock_in_style: KnockInStyle,
  /// Missed coupons accumulate and are paid on the next date that pays one.
  pub memory: bool,
}

impl AutocallableNote {
  /// The barrier levels are fractions of initial spot. Coupon is per observation.
  #[allow(clippy::too_many_arguments)]
  pub const fn new(
    notional: f64,
    observation_times: Array1<f64>,
    autocall_barrier: f64,
    coupon_barrier: f64,
    coupon: f64,
    knock_in_barrier: f64,
    knock_in_style: KnockInStyle,
    memory: bool,
  ) -> Self {
    Self {
      notional,
      observation_times,
      autocall_barrier,
      coupon_barrier,
      coupon,
      knock_in_barrier,
      knock_in_style,
      memory,
    }
  }
}

/// The single-volatility rule; at `sigma = 0` a closed form answers its deterministic limit or NaN.
#[track_caller]
pub(crate) fn assert_sigma(sigma: f64) {
  check_nonnegative("sigma", sigma);
}
