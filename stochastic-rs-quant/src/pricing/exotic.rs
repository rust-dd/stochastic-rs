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

/// A double knock-out, alive while the spot stays strictly between `lower` and `upper`.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Floating-strike when `strike` is `None`; a running extreme left `None` is the spot.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// At `choice_time` the holder takes the call or the put at `strike`, both expiring at the query's
/// `tau`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChooserOption {
  /// Exercise price in units of the underlying.
  pub strike: f64,
  /// Time at which the holder chooses between the two contracts.
  pub choice_time: f64,
}

/// At `choice_time` the holder takes the call or the put, each with its own strike and maturity.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// The strike is `moneyness` times the spot at `start_time`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForwardStartOption {
  /// Strike expressed relative to the reference asset level.
  pub moneyness: f64,
  /// First time at which the payoff starts accumulating.
  pub start_time: f64,
  /// Direction of the exercise payoff.
  pub option_type: OptionType,
}

/// The outer option expires at `outer_tau` on the inner one, which expires at the query's `tau`.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Each of `periods` equal returns is floored and capped locally, and their sum globally.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// The long side receives `notional` times the realised variance less `strike_variance`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VarianceSwapTerms {
  /// Fixed variance strike used to settle the swap.
  pub strike_variance: f64,
  /// Principal used to scale the cash flows.
  pub notional: f64,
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
}

/// The barriers are fractions of the spot at inception; `coupon` is paid per period.
#[derive(Debug, Clone, PartialEq)]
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

/// The single-volatility rule; at `sigma = 0` a closed form answers its deterministic limit or NaN.
#[track_caller]
pub(crate) fn assert_sigma(sigma: f64) {
  check_nonnegative("sigma", sigma);
}
