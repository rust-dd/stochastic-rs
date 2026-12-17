//! An instrument's maturity: a year fraction, or a date pair a day count resolves.

use chrono::NaiveDate;

use super::DayCountConvention;

/// Time to maturity, given in years or as the evaluation and expiry dates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Maturity {
  /// Time to expiry supplied directly in years.
  Tau(f64),
  /// Year fraction computed from an evaluation and an expiry date.
  Dates {
    /// Date from which the year fraction is measured.
    eval: NaiveDate,
    /// Last date on which the contract can be exercised.
    expiry: NaiveDate,
  },
}

impl Maturity {
  /// `Tau(t)` is `t` under any day count; a date pair is its year fraction, negative when
  /// `expiry` precedes `eval`.
  pub fn tau(&self, dcc: DayCountConvention) -> f64 {
    match *self {
      Self::Tau(tau) => tau,
      Self::Dates { eval, expiry } => dcc.year_fraction(eval, expiry),
    }
  }
}
