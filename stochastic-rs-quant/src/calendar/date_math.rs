//! Calendar arithmetic shared by the day counts, schedules, business-day rules and cashflows:
//! leap years, month lengths, month and day shifts, weekdays, IMM dates.

use jiff::SignedDuration;
use jiff::ToSpan;
use jiff::civil::Date;
use jiff::civil::Weekday;

/// Gregorian leap-year predicate: `year` is divisible by 4 and not by 100,
/// or divisible by 400.
pub fn is_leap_year(year: i32) -> bool {
  (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Days in `month` of `year`; panics unless `month ∈ 1..=12`.
pub fn days_in_month(year: i32, month: u32) -> u32 {
  match month {
    1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
    4 | 6 | 9 | 11 => 30,
    2 => {
      if is_leap_year(year) {
        29
      } else {
        28
      }
    }
    _ => panic!("days_in_month: invalid month {month}; expected 1..=12"),
  }
}

/// `date` plus `months`. With `eom`, a month-end input maps to the target month's end (the ISDA
/// EOM rule); otherwise the day is clamped to the target month's length.
///
/// ```
/// use jiff::civil::Date;
/// use stochastic_rs_quant::calendar::date_math::add_months;
///
/// let feb_28 = Date::constant(2023, 2, 28);
/// // EOM=false: 28 → 28 (not month-end, just clamp).
/// assert_eq!(
///   add_months(feb_28, 1, false),
///   Date::constant(2023, 3, 28)
/// );
/// // EOM=true: 28 is February's last day → map to March's last day (31).
/// assert_eq!(
///   add_months(feb_28, 1, true),
///   Date::constant(2023, 3, 31)
/// );
///
/// // Clamp on day-of-month overflow (Jan 31 → Feb has 28 days).
/// let jan_31 = Date::constant(2023, 1, 31);
/// assert_eq!(
///   add_months(jan_31, 1, false),
///   Date::constant(2023, 2, 28)
/// );
/// ```
pub fn add_months(date: Date, months: i32, eom: bool) -> Date {
  let shifted = date + months.months();
  if eom && date.day() == date.days_in_month() {
    shifted.last_of_month()
  } else {
    shifted
  }
}

/// Saturates at the first or last representable civil date.
pub fn add_days(date: Date, days: i32) -> Date {
  // A span cannot represent every i32 day count.
  date.saturating_add(SignedDuration::from_hours(i64::from(days) * 24))
}

/// ISO weekday of `date`.
pub fn weekday(date: Date) -> Weekday {
  date.weekday()
}

/// The IMM date, the third Wednesday, of `quarter_month` in `year`; panics unless
/// `quarter_month ∈ {3, 6, 9, 12}`.
pub fn imm_date(year: i32, quarter_month: u32) -> Date {
  assert!(
    matches!(quarter_month, 3 | 6 | 9 | 12),
    "IMM quarter_month must be one of 3, 6, 9, 12; got {quarter_month}"
  );
  let year = i16::try_from(year).expect("IMM year outside the civil date range");
  Date::new(year, quarter_month as i8, 1)
    .and_then(|first| first.nth_weekday_of_month(3, Weekday::Wednesday))
    .expect("an IMM month must contain a third Wednesday")
}

/// Snap `date` to the IMM date in the *same* quarter (March, June, September,
/// December buckets — months `1..=3` map to March, `4..=6` to June, etc.).
pub fn snap_to_imm(date: Date) -> Date {
  let qmonth = match date.month() {
    1..=3 => 3,
    4..=6 => 6,
    7..=9 => 9,
    _ => 12,
  };
  imm_date(i32::from(date.year()), qmonth)
}

/// The CDS roll date (20 March, June, September or December, unadjusted) on or before `date`.
pub fn cds_roll_on_or_before(date: Date) -> Date {
  let month = date.month();
  let mut roll_month = month - month % 3;
  if roll_month == month && date.day() < 20 {
    roll_month -= 3;
  }
  let (year, roll_month) = if roll_month == 0 {
    (date.year() - 1, 12)
  } else {
    (date.year(), roll_month)
  };
  Date::new(year, roll_month, 20).expect("the 20th of a quarter month exists")
}

/// The first CDS roll date after `date`.
pub fn next_cds_roll(date: Date) -> Date {
  add_months(cds_roll_on_or_before(date), 3, false)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn is_leap_year_gregorian_rule() {
    assert!(is_leap_year(2024));
    assert!(!is_leap_year(2023));
    assert!(!is_leap_year(1900));
    assert!(is_leap_year(2000));
  }

  #[test]
  fn days_in_month_february_branches_on_leap() {
    assert_eq!(days_in_month(2024, 2), 29);
    assert_eq!(days_in_month(2023, 2), 28);
    assert_eq!(days_in_month(2024, 1), 31);
    assert_eq!(days_in_month(2024, 4), 30);
  }

  #[test]
  #[should_panic(expected = "invalid month")]
  fn days_in_month_panics_on_invalid_month() {
    let _ = days_in_month(2024, 13);
  }

  #[test]
  fn add_months_eom_false_clamps() {
    let jan_31 = Date::constant(2024, 1, 31);
    assert_eq!(add_months(jan_31, 1, false), Date::constant(2024, 2, 29));
    assert_eq!(add_months(jan_31, 13, false), Date::constant(2025, 2, 28));
  }

  #[test]
  fn add_months_eom_true_preserves_month_end() {
    let feb_29 = Date::constant(2024, 2, 29);
    assert_eq!(add_months(feb_29, 1, true), Date::constant(2024, 3, 31));
    assert_eq!(add_months(feb_29, 6, true), Date::constant(2024, 8, 31));
    // Non month-end input is not EOM-promoted.
    let feb_28 = Date::constant(2023, 2, 28);
    assert_eq!(
      add_months(feb_28, 1, true),
      Date::constant(2023, 3, 31),
      "Feb-28 in non-leap year is month-end and should EOM-promote"
    );
  }

  #[test]
  fn add_months_backward() {
    let mar_31 = Date::constant(2024, 3, 31);
    assert_eq!(add_months(mar_31, -1, false), Date::constant(2024, 2, 29));
    assert_eq!(add_months(mar_31, -12, false), Date::constant(2023, 3, 31));
  }

  #[test]
  fn add_days_basic() {
    let d = Date::constant(2024, 2, 28);
    assert_eq!(add_days(d, 1), Date::constant(2024, 2, 29));
    assert_eq!(add_days(d, -28), Date::constant(2024, 1, 31));
  }

  #[test]
  fn day_offsets_saturate_even_when_the_offset_exceeds_the_civil_range() {
    assert_eq!(add_days(Date::MIN, i32::MAX), Date::MAX);
    assert_eq!(add_days(Date::MAX, i32::MIN), Date::MIN);
    assert_eq!(add_days(Date::MAX, 1), Date::MAX);
    assert_eq!(add_days(Date::MIN, -1), Date::MIN);
  }

  #[test]
  fn weekday_known_value() {
    let mon = Date::constant(2024, 1, 1);
    assert_eq!(weekday(mon), Weekday::Monday);
  }

  #[test]
  fn imm_date_matches_cme_calendar() {
    // CME's 2024 roll dates: 20 March, 19 June, 18 September, 18 December.
    assert_eq!(imm_date(2024, 3), Date::constant(2024, 3, 20));
    assert_eq!(imm_date(2024, 6), Date::constant(2024, 6, 19));
    assert_eq!(imm_date(2024, 9), Date::constant(2024, 9, 18));
    assert_eq!(imm_date(2024, 12), Date::constant(2024, 12, 18));
  }

  #[test]
  fn imm_date_always_lands_on_wednesday() {
    for year in 2020..=2030 {
      for qm in [3, 6, 9, 12] {
        let d = imm_date(year, qm);
        assert_eq!(
          d.weekday(),
          Weekday::Wednesday,
          "{year}-{qm} imm not Wednesday"
        );
        assert!((15..=21).contains(&d.day()), "{year}-{qm} out of 3rd-week");
      }
    }
  }

  #[test]
  fn snap_to_imm_buckets_by_quarter() {
    // 2024-01-15 should snap to IMM-Mar 2024.
    let d = Date::constant(2024, 1, 15);
    assert_eq!(snap_to_imm(d), imm_date(2024, 3));
    // 2024-07-01 → IMM-Sep 2024.
    let d = Date::constant(2024, 7, 1);
    assert_eq!(snap_to_imm(d), imm_date(2024, 9));
    // 2024-12-31 → IMM-Dec 2024.
    let d = Date::constant(2024, 12, 31);
    assert_eq!(snap_to_imm(d), imm_date(2024, 12));
  }

  #[test]
  #[should_panic(expected = "IMM quarter_month must be one of")]
  fn imm_date_rejects_non_quarter_month() {
    let _ = imm_date(2024, 4);
  }
}
