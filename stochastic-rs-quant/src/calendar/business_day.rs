//! Business-day conventions that roll a date falling on a holiday or a weekend.
//!
//! Reference: ISDA 2006 Definitions, Section 4.12

use jiff::ToSpan;
use jiff::civil::Date;

use super::CalendarExt;

/// Business day adjustment convention.
///
/// Determines how a non-business day is adjusted to a valid business day.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BusinessDayConvention {
  /// No adjustment; use the date as-is.
  Unadjusted,
  /// Move to the next business day.
  Following,
  /// Move to the next business day unless it crosses a month boundary,
  /// in which case move to the preceding business day.
  #[default]
  ModifiedFollowing,
  /// Move to the preceding business day.
  Preceding,
  /// Move to the preceding business day unless it crosses a month boundary,
  /// in which case move to the following business day.
  ModifiedPreceding,
  /// Move to the nearest business day; on a tie (equal distance forward and
  /// backward) prefer the following business day. ISDA 2006 §4.12.
  Nearest,
}

impl std::fmt::Display for BusinessDayConvention {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Unadjusted => write!(f, "Unadjusted"),
      Self::Following => write!(f, "Following"),
      Self::ModifiedFollowing => write!(f, "Modified Following"),
      Self::Preceding => write!(f, "Preceding"),
      Self::ModifiedPreceding => write!(f, "Modified Preceding"),
      Self::Nearest => write!(f, "Nearest"),
    }
  }
}

impl BusinessDayConvention {
  /// `date` adjusted under this convention on any [`CalendarExt`] calendar.
  pub fn adjust(&self, date: Date, calendar: &(impl CalendarExt + ?Sized)) -> Date {
    match self {
      Self::Unadjusted => date,
      Self::Following => advance_to_business_day(date, 1, calendar),
      Self::Preceding => advance_to_business_day(date, -1, calendar),
      Self::ModifiedFollowing => {
        let adjusted = advance_to_business_day(date, 1, calendar);
        if adjusted.month() != date.month() {
          advance_to_business_day(date, -1, calendar)
        } else {
          adjusted
        }
      }
      Self::ModifiedPreceding => {
        let adjusted = advance_to_business_day(date, -1, calendar);
        if adjusted.month() != date.month() {
          advance_to_business_day(date, 1, calendar)
        } else {
          adjusted
        }
      }
      Self::Nearest => {
        if calendar.is_business_day(date) {
          return date;
        }
        let fwd = advance_to_business_day(date, 1, calendar);
        let bwd = advance_to_business_day(date, -1, calendar);
        let fwd_dist = (fwd - date).get_days();
        let bwd_dist = (date - bwd).get_days();
        if fwd_dist <= bwd_dist { fwd } else { bwd }
      }
    }
  }
}

fn advance_to_business_day(
  mut date: Date,
  step: i64,
  calendar: &(impl CalendarExt + ?Sized),
) -> Date {
  let delta = step.days();
  while !calendar.is_business_day(date) {
    date += delta;
  }
  date
}

#[cfg(test)]
mod tests {
  use jiff::civil::Date;

  use super::super::holiday::Calendar;
  use super::super::holiday::HolidayCalendar;
  use super::*;

  #[test]
  fn following_skips_weekend() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    // 2024-01-06 is Saturday; Following should give 2024-01-08 (Monday)
    let saturday = Date::constant(2024, 1, 6);
    let monday = Date::constant(2024, 1, 8);
    assert_eq!(
      BusinessDayConvention::Following.adjust(saturday, &cal),
      monday
    );
  }

  #[test]
  fn preceding_skips_weekend() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    let sunday = Date::constant(2024, 1, 7);
    let friday = Date::constant(2024, 1, 5);
    assert_eq!(
      BusinessDayConvention::Preceding.adjust(sunday, &cal),
      friday
    );
  }

  #[test]
  fn modified_following_stays_in_month() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    // 2024-03-30 is Saturday, 2024-03-31 is Sunday — Following would jump to April 1
    // ModifiedFollowing must roll back to March 29 (Friday)
    let saturday = Date::constant(2024, 3, 30);
    let friday = Date::constant(2024, 3, 29);
    assert_eq!(
      BusinessDayConvention::ModifiedFollowing.adjust(saturday, &cal),
      friday
    );
  }

  #[test]
  fn unadjusted_returns_same_date() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    let saturday = Date::constant(2024, 1, 6);
    assert_eq!(
      BusinessDayConvention::Unadjusted.adjust(saturday, &cal),
      saturday
    );
  }

  #[test]
  fn nearest_picks_closer_business_day() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    // 2024-01-06 (Sat) — Friday 5th (bwd, 1 day) vs Monday 8th (fwd, 2 days)
    // → Preceding (Friday) is closer.
    let sat = Date::constant(2024, 1, 6);
    let fri = Date::constant(2024, 1, 5);
    assert_eq!(BusinessDayConvention::Nearest.adjust(sat, &cal), fri);
    // 2024-01-07 (Sun) — Friday 5th (bwd, 2) vs Monday 8th (fwd, 1)
    // → Following (Monday) is closer.
    let sun = Date::constant(2024, 1, 7);
    let mon = Date::constant(2024, 1, 8);
    assert_eq!(BusinessDayConvention::Nearest.adjust(sun, &cal), mon);
  }

  #[test]
  fn nearest_on_business_day_is_identity() {
    let cal = Calendar::new(HolidayCalendar::UnitedStates);
    let wed = Date::constant(2024, 1, 10);
    assert_eq!(BusinessDayConvention::Nearest.adjust(wed, &cal), wed);
  }

  #[test]
  fn nearest_breaks_tie_with_following() {
    // A tie needs business days exactly one day away on both sides: a Wednesday holiday on a
    // custom calendar.
    let mut cal = Calendar::new(HolidayCalendar::UnitedStates);
    let wed = Date::constant(2024, 1, 10);
    cal.add_holiday(wed);
    // Tue Jan-9 (bwd, 1) vs Thu Jan-11 (fwd, 1) — tie, prefer Following.
    let thu = Date::constant(2024, 1, 11);
    assert_eq!(BusinessDayConvention::Nearest.adjust(wed, &cal), thu);
  }
}
