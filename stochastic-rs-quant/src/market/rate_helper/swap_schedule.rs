//! Dated fixed-leg payments reused across swap quote changes.

use std::sync::Arc;
use std::sync::Mutex;

use jiff::civil::Date;

use super::FixedLeg;
use super::SwapRateHelper;
use super::fixed_leg;
use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::calendar::ScheduleBuilder;
use crate::traits::RealExt;

pub(super) type SwapCache<T> = Arc<Mutex<Option<Arc<SwapSchedule<T>>>>>;

#[derive(Debug)]
pub(super) struct SwapSchedule<T> {
  terms: (Date, Date, Frequency),
  raw: Arc<[Date]>,
  adjusted: Option<Vec<Date>>,
  valuation: Option<(Date, DayCountConvention, DayCountConvention)>,
  pub(super) leg: Option<FixedLeg<T>>,
}

impl<T> SwapSchedule<T> {
  pub(super) fn dates(&self) -> &[Date] {
    self.adjusted.as_deref().unwrap_or(&self.raw)
  }
}

impl<T: RealExt> SwapRateHelper<T> {
  // CalendarExt has no revision. The same shared calendar can change its holidays in place.
  fn adjusted_dates(&self, raw: &[Date]) -> Option<Vec<Date>> {
    let calendar = self.calendar.as_ref()?;
    let convention = self.convention.unwrap_or_default();
    let adjusted = raw
      .iter()
      .map(|&date| convention.adjust(date, calendar.as_ref()));
    Some(adjusted.collect())
  }

  pub(super) fn schedule(
    &self,
    valuation: Option<(Date, DayCountConvention)>,
  ) -> Arc<SwapSchedule<T>> {
    let terms = (
      self.settlement_date,
      self.maturity_date,
      self.fixed_frequency,
    );
    let valuation = valuation.map(|(date, axis)| (date, axis, self.day_count));
    // Release the lock before invoking a caller's calendar or computing any day counts.
    let previous = self.cache.lock().expect("swap cache poisoned").clone();
    let (raw, adjusted) = match previous.filter(|s| s.terms == terms) {
      Some(schedule) => {
        let adjusted = self.adjusted_dates(&schedule.raw);
        if schedule.adjusted == adjusted && (valuation.is_none() || schedule.valuation == valuation)
        {
          return schedule;
        }
        (Arc::clone(&schedule.raw), adjusted)
      }
      None => {
        #[cfg(test)]
        super::swap_tests::SCHEDULE_BUILDS.set(super::swap_tests::SCHEDULE_BUILDS.get() + 1);
        let raw = ScheduleBuilder::new(self.settlement_date, self.maturity_date)
          .frequency(self.fixed_frequency)
          .build()
          .dates;
        let adjusted = self.adjusted_dates(&raw);
        (raw.into(), adjusted)
      }
    };
    let leg = valuation.and_then(|(date, axis, day_count)| {
      let (&start, payments) = adjusted.as_deref().unwrap_or(&raw).split_first()?;
      fixed_leg((start, payments), date, axis, day_count)
    });
    let schedule = Arc::new(SwapSchedule {
      terms,
      raw,
      adjusted,
      valuation,
      leg,
    });
    *self.cache.lock().expect("swap cache poisoned") = Some(Arc::clone(&schedule));
    schedule
  }
}
