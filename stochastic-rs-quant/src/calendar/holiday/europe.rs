//! The UK exchange and ECB TARGET2 calendars.

use jiff::ToSpan;
use jiff::civil::Date;
use jiff::civil::Weekday;

use super::easter_sunday;

// UK Exchange holidays.
pub(super) fn is_uk_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());
  let w = date.weekday();
  use Weekday::*;

  // New Year's Day (observed: if Sat/Sun → next Monday)
  if (m == 1 && d == 1 && w != Saturday && w != Sunday)
    || (m == 1 && d == 2 && w == Monday)
    || (m == 1 && d == 3 && w == Monday)
  {
    return true;
  }

  let easter = easter_sunday(i32::from(y));

  // Good Friday (Easter − 2 days)
  if date == easter - 2.days() {
    return true;
  }

  // Easter Monday
  if date == easter + 1.day() {
    return true;
  }

  // Early May Bank Holiday: 1st Monday in May
  if m == 5 && w == Monday && d <= 7 {
    return true;
  }

  // Spring Bank Holiday: last Monday in May
  if m == 5 && w == Monday && d >= 25 {
    return true;
  }

  // Summer Bank Holiday: last Monday in August
  if m == 8 && w == Monday && d >= 25 {
    return true;
  }

  // Christmas Day (Dec 25, or Dec 27 Mon/Tue when 25th falls on weekend)
  if (d == 25 || (d == 27 && matches!(w, Monday | Tuesday))) && m == 12 {
    return true;
  }

  // Boxing Day (Dec 26, or Dec 28 Mon/Tue when 26th falls on weekend)
  if (d == 26 || (d == 28 && matches!(w, Monday | Tuesday))) && m == 12 {
    return true;
  }

  false
}

// ECB TARGET2 calendar (in effect since 1999).
pub(super) fn is_target_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());

  // New Year's Day
  if m == 1 && d == 1 {
    return true;
  }

  let easter = easter_sunday(i32::from(y));

  // Good Friday
  if date == easter - 2.days() {
    return true;
  }

  // Easter Monday
  if date == easter + 1.day() {
    return true;
  }

  // Labour Day (May 1)
  if m == 5 && d == 1 {
    return true;
  }

  // Christmas Day
  if m == 12 && d == 25 {
    return true;
  }

  // St. Stephen's Day / Boxing Day
  if m == 12 && d == 26 {
    return true;
  }

  false
}
