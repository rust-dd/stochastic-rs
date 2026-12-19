//! The Tokyo and ASX calendars; HKEX and SGX, whose holidays follow lunar tables, are in `lunar`.

use jiff::ToSpan;
use jiff::civil::Date;
use jiff::civil::Weekday;

use super::easter_sunday;

// Japan vernal equinox day (March).
// Source: National Astronomical Observatory of Japan, Rika Nenpyo.
fn vernal_equinox_day(year: i16) -> i8 {
  let y = year as f64;
  let base = if year <= 1979 {
    20.8357
  } else if year <= 2099 {
    20.8431
  } else {
    21.851
  };
  (base + 0.242194 * (y - 1980.0) - ((y - 1980.0) / 4.0).floor()) as i8
}

// Japan autumnal equinox day (September).
fn autumnal_equinox_day(year: i16) -> i8 {
  let y = year as f64;
  let base = if year <= 1979 {
    23.2588
  } else if year <= 2099 {
    23.2488
  } else {
    24.2488
  };
  (base + 0.242194 * (y - 1980.0) - ((y - 1980.0) / 4.0).floor()) as i8
}

// Tokyo Stock Exchange holidays.
pub(super) fn is_tokyo_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());
  let w = date.weekday();
  use Weekday::*;

  // New Year's holidays (Jan 1–3)
  if m == 1 && d <= 3 {
    return true;
  }

  // Coming of Age Day: 2nd Monday in January
  if m == 1 && w == Monday && (8..=14).contains(&d) {
    return true;
  }

  // National Foundation Day (Feb 11, observed)
  if is_observed_jp(date, m, d, 2, 11) {
    return true;
  }

  // Emperor's Birthday
  if y >= 2020 && is_observed_jp(date, m, d, 2, 23) {
    return true;
  }
  if (1989..=2018).contains(&y) && is_observed_jp(date, m, d, 12, 23) {
    return true;
  }

  let ve = vernal_equinox_day(y);
  if is_observed_jp(date, m, d, 3, ve) {
    return true;
  }

  // Showa Day (Apr 29)
  if is_observed_jp(date, m, d, 4, 29) {
    return true;
  }

  // Constitution Memorial Day (May 3)
  if m == 5 && d == 3 && w != Saturday && w != Sunday {
    return true;
  }

  // Greenery Day (May 4, since 2007; also covers sandwiched day before 2007)
  if m == 5 && d == 4 && w != Saturday && w != Sunday {
    return true;
  }

  // Children's Day (May 5, observed)
  if is_observed_jp(date, m, d, 5, 5) {
    return true;
  }

  // Substitute holiday for Constitution Memorial Day / Greenery Day
  // when May 3 is Sun → May 6 is substitute; May 4 is Sun → May 6 is substitute
  if m == 5 && d == 6 && matches!(w, Monday | Tuesday | Wednesday) {
    return true;
  }

  // Marine Day: 3rd Monday in July
  if m == 7 && w == Monday && (15..=21).contains(&d) {
    return true;
  }

  // Mountain Day (Aug 11, since 2016, observed)
  if y >= 2016 && is_observed_jp(date, m, d, 8, 11) {
    return true;
  }

  // Respect for the Aged Day: 3rd Monday in September
  if m == 9 && w == Monday && (15..=21).contains(&d) {
    return true;
  }

  let ae = autumnal_equinox_day(y);
  if is_observed_jp(date, m, d, 9, ae) {
    return true;
  }

  // Sandwiched day between Respect for the Aged Day and Autumnal Equinox
  if m == 9 && w == Tuesday {
    let prev = date - 1.day();
    let next = date + 1.day();
    if prev.weekday() == Monday
      && (15..=21).contains(&prev.day())
      && next.month() == 9
      && next.day() == ae
    {
      return true;
    }
  }

  // Sports Day: 2nd Monday in October
  if m == 10 && w == Monday && (8..=14).contains(&d) {
    return true;
  }

  // Culture Day (Nov 3, observed)
  if is_observed_jp(date, m, d, 11, 3) {
    return true;
  }

  // Labour Thanksgiving Day (Nov 23, observed)
  if is_observed_jp(date, m, d, 11, 23) {
    return true;
  }

  false
}

// Japanese observed-holiday rule: if the holiday falls on Sunday, the next
// Monday is a substitute holiday.
fn is_observed_jp(date: Date, m: i8, d: i8, hol_month: i8, hol_day: i8) -> bool {
  if m == hol_month && d == hol_day && date.weekday() != Weekday::Sunday {
    return true;
  }
  if m == hol_month
    && d == hol_day + 1
    && date.weekday() == Weekday::Monday
    && Date::new(date.year(), hol_month, hol_day).is_ok_and(|h| h.weekday() == Weekday::Sunday)
  {
    return true;
  }
  false
}

/// ASX: the national market holidays; state public holidays are not observed at the exchange.
pub(super) fn is_asx_holiday(date: Date) -> bool {
  let (y, m, d) = (date.year(), date.month(), date.day());
  let w = date.weekday();
  use Weekday::*;

  // New Year's Day (Jan 1, observed: Sat → Mon, Sun → Mon).
  if (m == 1 && d == 1 && w != Saturday && w != Sunday)
    || (m == 1 && d == 2 && w == Monday)
    || (m == 1 && d == 3 && w == Monday)
  {
    return true;
  }

  // Australia Day (Jan 26, observed Mon if weekend).
  if (m == 1 && d == 26 && w != Saturday && w != Sunday)
    || (m == 1 && d == 27 && w == Monday)
    || (m == 1 && d == 28 && w == Monday)
  {
    return true;
  }

  let easter = easter_sunday(i32::from(y));

  // Good Friday + Easter Monday.
  if date == easter - 2.days() || date == easter + 1.day() {
    return true;
  }

  // ANZAC Day (Apr 25, observed Mon if weekend).
  if (m == 4 && d == 25 && w != Saturday && w != Sunday)
    || (m == 4 && d == 26 && w == Monday)
    || (m == 4 && d == 27 && w == Monday)
  {
    return true;
  }

  // King's Birthday: 2nd Monday in June (national ASX convention).
  if m == 6 && w == Monday && (8..=14).contains(&d) {
    return true;
  }

  // Christmas Day (Dec 25, observed Mon/Tue if weekend).
  if (m == 12 && d == 25 && w != Saturday && w != Sunday)
    || (m == 12 && d == 27 && matches!(w, Monday | Tuesday))
  {
    return true;
  }

  // Boxing Day (Dec 26, observed Mon/Tue if weekend).
  if (m == 12 && d == 26 && w != Saturday && w != Sunday)
    || (m == 12 && d == 28 && matches!(w, Monday | Tuesday))
  {
    return true;
  }

  false
}
