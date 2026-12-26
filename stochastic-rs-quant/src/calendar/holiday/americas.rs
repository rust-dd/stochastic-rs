//! The United States settlement calendar, Brazil's national holidays and B3's.

use jiff::ToSpan;
use jiff::civil::Date;
use jiff::civil::Weekday;

use super::easter_sunday;

// US Settlement (Federal Reserve) holidays.
pub(super) fn is_us_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());
  let w = date.weekday();
  use Weekday::*;

  // New Year's Day (Jan 1, observed)
  if (m == 1 && d == 1 && w != Saturday && w != Sunday)
    || (m == 12 && d == 31 && w == Friday)
    || (m == 1 && d == 2 && w == Monday)
  {
    return true;
  }

  // MLK Day: 3rd Monday in January (since 1983)
  if y >= 1983 && m == 1 && w == Monday && (15..=21).contains(&d) {
    return true;
  }

  // Presidents' Day: 3rd Monday in February
  if m == 2 && w == Monday && (15..=21).contains(&d) {
    return true;
  }

  // Memorial Day: last Monday in May
  if m == 5 && w == Monday && d >= 25 {
    return true;
  }

  // Juneteenth: June 19 (since 2021, observed)
  if y >= 2021
    && ((m == 6 && d == 19 && w != Saturday && w != Sunday)
      || (m == 6 && d == 18 && w == Friday)
      || (m == 6 && d == 20 && w == Monday))
  {
    return true;
  }

  // Independence Day: July 4 (observed)
  if (m == 7 && d == 4 && w != Saturday && w != Sunday)
    || (m == 7 && d == 3 && w == Friday)
    || (m == 7 && d == 5 && w == Monday)
  {
    return true;
  }

  // Labor Day: 1st Monday in September
  if m == 9 && w == Monday && d <= 7 {
    return true;
  }

  // Columbus Day: 2nd Monday in October
  if m == 10 && w == Monday && (8..=14).contains(&d) {
    return true;
  }

  // Veterans Day: November 11 (observed)
  if (m == 11 && d == 11 && w != Saturday && w != Sunday)
    || (m == 11 && d == 10 && w == Friday)
    || (m == 11 && d == 12 && w == Monday)
  {
    return true;
  }

  // Thanksgiving: 4th Thursday in November
  if m == 11 && w == Thursday && (22..=28).contains(&d) {
    return true;
  }

  // Christmas: December 25 (observed)
  if (m == 12 && d == 25 && w != Saturday && w != Sunday)
    || (m == 12 && d == 24 && w == Friday)
    || (m == 12 && d == 26 && w == Monday)
  {
    return true;
  }

  false
}

/// Brazil's national holidays. A fixed-date holiday on a weekend stays on that day: Brazil has no
/// substitute days.
pub(super) fn is_brazil_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());

  // New Year's Day.
  if m == 1 && d == 1 {
    return true;
  }

  let easter = easter_sunday(i32::from(y));

  // Carnival Monday + Tuesday (48 + 47 days before Easter).
  if date == easter - 48.days() || date == easter - 47.days() {
    return true;
  }

  // Good Friday.
  if date == easter - 2.days() {
    return true;
  }

  // Tiradentes Day (Apr 21).
  if m == 4 && d == 21 {
    return true;
  }

  // Labour Day.
  if m == 5 && d == 1 {
    return true;
  }

  // Corpus Christi (Easter + 60 days).
  if date == easter + 60.days() {
    return true;
  }

  // Independence Day.
  if m == 9 && d == 7 {
    return true;
  }

  // Our Lady of Aparecida.
  if m == 10 && d == 12 {
    return true;
  }

  // All Souls' Day.
  if m == 11 && d == 2 {
    return true;
  }

  // Republic Day.
  if m == 11 && d == 15 {
    return true;
  }

  // Black Awareness Day (Nov 20, national holiday from 2024 onwards).
  if y >= 2024 && m == 11 && d == 20 {
    return true;
  }

  // Christmas Day.
  m == 12 && d == 25
}

pub(super) fn is_b3_holiday(date: Date) -> bool {
  is_brazil_holiday(date) || (date.month() == 12 && matches!(date.day(), 24 | 31))
}
