//! Python bindings for day counts, business-day conventions, holiday calendars and schedules; every
//! Rust enum is chosen by a string, so Python imports no foreign enum type.

use jiff::civil::Date;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDate;
use stochastic_rs_distributions::python::value_error_on_panic;

use crate::calendar::business_day::BusinessDayConvention;
use crate::calendar::day_count::DayCountConvention;
use crate::calendar::day_count::days_between;
use crate::calendar::holiday::Calendar;
use crate::calendar::holiday::HolidayCalendar;
use crate::calendar::holiday::JointMode;
use crate::calendar::schedule::DateGenerationRule;
use crate::calendar::schedule::Frequency;
use crate::calendar::schedule::Schedule;
use crate::calendar::schedule::ScheduleBuilder;
use crate::calendar::schedule::StubConvention;

fn civil_date(date: &Bound<'_, PyDate>) -> PyResult<Date> {
  Date::new(
    date.getattr("year")?.extract()?,
    date.getattr("month")?.extract()?,
    date.getattr("day")?.extract()?,
  )
  .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn python_date(py: Python<'_>, date: Date) -> PyResult<Bound<'_, PyDate>> {
  PyDate::new(py, date.year().into(), date.month() as u8, date.day() as u8)
}

fn map_date<'py>(
  date: &Bound<'py, PyDate>,
  f: impl FnOnce(Date) -> Date,
) -> PyResult<Bound<'py, PyDate>> {
  let input = civil_date(date)?;
  python_date(date.py(), value_error_on_panic(|| f(input))?)
}

fn parse_day_count(name: &str) -> PyResult<DayCountConvention> {
  match name {
    "Act360" | "Actual360" | "ACT/360" => Ok(DayCountConvention::Actual360),
    "Act365F" | "Actual365Fixed" | "ACT/365F" => Ok(DayCountConvention::Actual365Fixed),
    "Thirty360" | "30/360" => Ok(DayCountConvention::Thirty360),
    "Thirty360E" | "Thirty360European" | "30E/360" => Ok(DayCountConvention::Thirty360European),
    "Thirty360EIsda" | "Thirty360EuropeanISDA" | "30E/360 ISDA" => {
      Ok(DayCountConvention::Thirty360EuropeanIsda)
    }
    "ActActIsda" | "ActualActualISDA" | "ACT/ACT ISDA" => Ok(DayCountConvention::ActualActualIsda),
    "ActActAfb" | "ActualActualAFB" | "ACT/ACT AFB" => Ok(DayCountConvention::ActualActualAfb),
    "ActActIcma" | "ActualActualICMA" | "ACT/ACT ICMA" | "ActualActualISMA" => {
      Ok(DayCountConvention::ActualActualIcma)
    }
    "Act364" | "Actual364" | "ACT/364" => Ok(DayCountConvention::Actual364),
    "NoLeap365" | "NL/365" => Ok(DayCountConvention::NoLeap365),
    "Act365L" | "Actual365Leap" | "ACT/365L" => Ok(DayCountConvention::Actual365Leap),
    other => {
      let unknown = || PyValueError::new_err(format!("unknown DayCount: {other}"));
      let prefix = ["Business252", "Bus252", "BUS/252"]
        .into_iter()
        .find(|prefix| other.starts_with(prefix))
        .ok_or_else(unknown)?;
      let calendar = match &other[prefix.len()..] {
        "" => HolidayCalendar::Brazil,
        rest => parse_holiday_calendar(rest.strip_prefix('/').ok_or_else(unknown)?)?,
      };
      Ok(DayCountConvention::Business252(calendar))
    }
  }
}

/// Convention for computing the year fraction between two dates.
#[pyclass(dict, module = "stochastic_rs", name = "DayCount", from_py_object)]
#[derive(Clone)]
pub struct PyDayCount {
  inner: DayCountConvention,
}

#[pymethods]
impl PyDayCount {
  #[new]
  fn new(name: &str) -> PyResult<Self> {
    value_error_on_panic(|| -> PyResult<Self> {
      Ok(Self {
        inner: parse_day_count(name)?,
      })
    })?
  }

  fn year_fraction(&self, d1: &Bound<'_, PyDate>, d2: &Bound<'_, PyDate>) -> PyResult<f64> {
    Ok(
      self
        .inner
        .year_fraction::<f64>(civil_date(d1)?, civil_date(d2)?),
    )
  }

  fn day_count(&self, d1: &Bound<'_, PyDate>, d2: &Bound<'_, PyDate>) -> PyResult<i64> {
    Ok(self.inner.day_count(civil_date(d1)?, civil_date(d2)?))
  }

  fn __repr__(&self) -> String {
    format!("DayCount({})", self.inner)
  }
}

fn parse_bdc(name: &str) -> PyResult<BusinessDayConvention> {
  match name {
    "Unadjusted" => Ok(BusinessDayConvention::Unadjusted),
    "Following" => Ok(BusinessDayConvention::Following),
    "ModifiedFollowing" => Ok(BusinessDayConvention::ModifiedFollowing),
    "Preceding" => Ok(BusinessDayConvention::Preceding),
    "ModifiedPreceding" => Ok(BusinessDayConvention::ModifiedPreceding),
    "Nearest" => Ok(BusinessDayConvention::Nearest),
    other => Err(PyValueError::new_err(format!(
      "unknown BusinessDayConvention: {other}"
    ))),
  }
}

/// Adjustment rule for a payment date that falls on a non-business day.
#[pyclass(
  dict,
  module = "stochastic_rs",
  name = "BusinessDayConvention",
  from_py_object
)]
#[derive(Clone)]
pub struct PyBusinessDayConvention {
  inner: BusinessDayConvention,
}

#[pymethods]
impl PyBusinessDayConvention {
  #[new]
  fn new(name: &str) -> PyResult<Self> {
    value_error_on_panic(|| -> PyResult<Self> {
      Ok(Self {
        inner: parse_bdc(name)?,
      })
    })?
  }

  fn adjust<'py>(
    &self,
    date: &Bound<'py, PyDate>,
    calendar: &PyCalendar,
  ) -> PyResult<Bound<'py, PyDate>> {
    map_date(date, |d| self.inner.adjust(d, &calendar.inner))
  }

  fn __repr__(&self) -> String {
    format!("BusinessDayConvention({})", self.inner)
  }
}

fn parse_holiday_calendar(name: &str) -> PyResult<HolidayCalendar> {
  match name {
    "UnitedStates" | "US" => Ok(HolidayCalendar::UnitedStates),
    "UnitedKingdom" | "UK" => Ok(HolidayCalendar::UnitedKingdom),
    "Target" | "TARGET" => Ok(HolidayCalendar::Target),
    "Tokyo" => Ok(HolidayCalendar::Tokyo),
    "Hkex" | "HKEX" => Ok(HolidayCalendar::Hkex),
    "Asx" | "ASX" => Ok(HolidayCalendar::Asx),
    "Sgx" | "SGX" => Ok(HolidayCalendar::Sgx),
    "Brazil" => Ok(HolidayCalendar::Brazil),
    "B3" => Ok(HolidayCalendar::B3),
    other => Err(PyValueError::new_err(format!(
      "unknown HolidayCalendar: {other}"
    ))),
  }
}

fn parse_joint_mode(name: &str) -> PyResult<JointMode> {
  match name {
    "AnyHoliday" | "Any" | "Union" => Ok(JointMode::AnyHoliday),
    "AllHolidays" | "All" | "Intersection" => Ok(JointMode::AllHolidays),
    other => Err(PyValueError::new_err(format!("unknown JointMode: {other}"))),
  }
}

/// Business-day calendar for a market, including its holidays.
#[pyclass(dict, module = "stochastic_rs", name = "Calendar", from_py_object)]
#[derive(Clone)]
pub struct PyCalendar {
  inner: Calendar,
}

#[pymethods]
impl PyCalendar {
  #[new]
  fn new(name: &str) -> PyResult<Self> {
    value_error_on_panic(|| -> PyResult<Self> {
      Ok(Self {
        inner: Calendar::new(parse_holiday_calendar(name)?),
      })
    })?
  }

  #[staticmethod]
  fn us_settlement() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::UnitedStates),
    }
  }

  #[staticmethod]
  fn united_kingdom() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::UnitedKingdom),
    }
  }

  #[staticmethod]
  fn target() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Target),
    }
  }

  #[staticmethod]
  fn tokyo() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Tokyo),
    }
  }

  #[staticmethod]
  fn hkex() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Hkex),
    }
  }

  #[staticmethod]
  fn asx() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Asx),
    }
  }

  #[staticmethod]
  fn sgx() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Sgx),
    }
  }

  #[staticmethod]
  fn brazil() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::Brazil),
    }
  }

  #[staticmethod]
  fn b3() -> Self {
    Self {
      inner: Calendar::new(HolidayCalendar::B3),
    }
  }

  #[staticmethod]
  #[pyo3(signature = (names, mode = "AnyHoliday"))]
  fn joint(names: Vec<String>, mode: &str) -> PyResult<Self> {
    let cals: Result<Vec<_>, _> = names.iter().map(|n| parse_holiday_calendar(n)).collect();
    Ok(Self {
      inner: Calendar::joint_with_mode(cals?, parse_joint_mode(mode)?),
    })
  }

  fn is_weekend(&self, date: &Bound<'_, PyDate>) -> PyResult<bool> {
    Ok(self.inner.is_weekend(civil_date(date)?))
  }

  fn is_holiday(&self, date: &Bound<'_, PyDate>) -> PyResult<bool> {
    Ok(self.inner.is_holiday(civil_date(date)?))
  }

  fn is_business_day(&self, date: &Bound<'_, PyDate>) -> PyResult<bool> {
    Ok(self.inner.is_business_day(civil_date(date)?))
  }

  fn next_business_day<'py>(&self, date: &Bound<'py, PyDate>) -> PyResult<Bound<'py, PyDate>> {
    map_date(date, |d| self.inner.next_business_day(d))
  }

  fn previous_business_day<'py>(&self, date: &Bound<'py, PyDate>) -> PyResult<Bound<'py, PyDate>> {
    map_date(date, |d| self.inner.previous_business_day(d))
  }

  fn advance<'py>(
    &self,
    date: &Bound<'py, PyDate>,
    business_days: i32,
  ) -> PyResult<Bound<'py, PyDate>> {
    map_date(date, |d| self.inner.advance(d, business_days))
  }

  fn business_days_between(&self, d1: &Bound<'_, PyDate>, d2: &Bound<'_, PyDate>) -> PyResult<i64> {
    Ok(
      self
        .inner
        .business_days_between(civil_date(d1)?, civil_date(d2)?),
    )
  }

  fn add_holiday(&mut self, date: &Bound<'_, PyDate>) -> PyResult<()> {
    self.inner.add_holiday(civil_date(date)?);
    Ok(())
  }

  fn remove_holiday(&mut self, date: &Bound<'_, PyDate>) -> PyResult<()> {
    self.inner.remove_holiday(civil_date(date)?);
    Ok(())
  }
}

fn parse_frequency(name: &str) -> PyResult<Frequency> {
  match name {
    "Annual" => Ok(Frequency::Annual),
    "SemiAnnual" => Ok(Frequency::SemiAnnual),
    "Quarterly" => Ok(Frequency::Quarterly),
    "Monthly" => Ok(Frequency::Monthly),
    other => Err(PyValueError::new_err(format!("unknown Frequency: {other}"))),
  }
}

fn parse_stub(name: &str) -> PyResult<StubConvention> {
  match name {
    "ShortFirst" => Ok(StubConvention::ShortFirst),
    "LongFirst" => Ok(StubConvention::LongFirst),
    "ShortLast" => Ok(StubConvention::ShortLast),
    "LongLast" => Ok(StubConvention::LongLast),
    other => Err(PyValueError::new_err(format!(
      "unknown StubConvention: {other}"
    ))),
  }
}

/// Payment schedule generator with calendar and business-day adjustments.
#[pyclass(dict, module = "stochastic_rs", name = "ScheduleBuilder")]
pub struct PyScheduleBuilder {
  inner: Option<ScheduleBuilder>,
  direction: DateGenerationRule,
  imm: bool,
}

#[pymethods]
impl PyScheduleBuilder {
  #[new]
  fn new(effective: &Bound<'_, PyDate>, termination: &Bound<'_, PyDate>) -> PyResult<Self> {
    let effective = civil_date(effective)?;
    let termination = civil_date(termination)?;
    value_error_on_panic(|| Self {
      inner: Some(ScheduleBuilder::new(effective, termination)),
      direction: DateGenerationRule::Backward,
      imm: false,
    })
  }

  fn frequency(&mut self, name: &str) -> PyResult<()> {
    let frequency = parse_frequency(name)?;
    let b = self
      .inner
      .take()
      .ok_or_else(|| PyValueError::new_err("ScheduleBuilder already consumed"))?;
    self.inner = Some(b.frequency(frequency));
    Ok(())
  }

  fn calendar(&mut self, calendar: PyCalendar) -> PyResult<()> {
    let b = self
      .inner
      .take()
      .ok_or_else(|| PyValueError::new_err("ScheduleBuilder already consumed"))?;
    self.inner = Some(b.calendar(std::sync::Arc::new(calendar.inner)));
    Ok(())
  }

  fn convention(&mut self, bdc: PyBusinessDayConvention) -> PyResult<()> {
    let b = self
      .inner
      .take()
      .ok_or_else(|| PyValueError::new_err("ScheduleBuilder already consumed"))?;
    self.inner = Some(b.convention(bdc.inner));
    Ok(())
  }

  fn stub(&mut self, name: &str) -> PyResult<()> {
    let stub = parse_stub(name)?;
    let b = self
      .inner
      .take()
      .ok_or_else(|| PyValueError::new_err("ScheduleBuilder already consumed"))?;
    self.inner = Some(b.stub(stub));
    Ok(())
  }

  fn end_of_month(&mut self, flag: bool) -> PyResult<()> {
    let b = self
      .inner
      .take()
      .ok_or_else(|| PyValueError::new_err("ScheduleBuilder already consumed"))?;
    self.inner = Some(b.end_of_month(flag));
    Ok(())
  }

  fn forward(&mut self) -> PyResult<()> {
    self.live()?;
    self.direction = DateGenerationRule::Forward;
    Ok(())
  }

  fn backward(&mut self) -> PyResult<()> {
    self.live()?;
    self.direction = DateGenerationRule::Backward;
    Ok(())
  }

  fn imm(&mut self, flag: bool) -> PyResult<()> {
    self.live()?;
    self.imm = flag;
    Ok(())
  }

  fn build(&mut self) -> PyResult<PySchedule> {
    self.live()?;
    let rule = match (self.imm, self.direction) {
      (true, DateGenerationRule::Forward) => {
        return Err(PyValueError::new_err(
          "IMM schedules generate backward: drop forward() or imm(True)",
        ));
      }
      (true, _) => DateGenerationRule::Imm,
      (false, direction) => direction,
    };
    let b = self.inner.take().expect("live builder");
    Ok(PySchedule {
      inner: value_error_on_panic(|| b.rule(rule).build())?,
    })
  }
}

impl PyScheduleBuilder {
  fn live(&self) -> PyResult<()> {
    match self.inner {
      Some(_) => Ok(()),
      None => Err(PyValueError::new_err("ScheduleBuilder already consumed")),
    }
  }
}

/// Payment dates and accrual periods produced by a schedule builder.
#[pyclass(dict, module = "stochastic_rs", name = "Schedule")]
pub struct PySchedule {
  inner: Schedule,
}

#[pymethods]
impl PySchedule {
  #[getter]
  fn dates<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDate>>> {
    self
      .inner
      .dates
      .iter()
      .map(|&date| python_date(py, date))
      .collect()
  }

  #[getter]
  fn adjusted_dates<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDate>>> {
    self
      .inner
      .adjusted_dates
      .iter()
      .map(|&date| python_date(py, date))
      .collect()
  }

  fn year_fractions(&self, dcc: PyDayCount) -> Vec<f64> {
    self.inner.year_fractions::<f64>(dcc.inner)
  }
}

/// Return the signed number of calendar days between two dates.
#[pyfunction]
#[pyo3(name = "days_between")]
pub fn py_days_between(
  d1: &Bound<'_, PyDate>,
  d2: &Bound<'_, PyDate>,
  dcc: PyDayCount,
) -> PyResult<i64> {
  Ok(days_between(civil_date(d1)?, civil_date(d2)?, dcc.inner))
}

/// Return the Gregorian date of Easter Sunday in the requested year.
#[pyfunction]
#[pyo3(name = "easter_sunday")]
pub fn py_easter_sunday(py: Python<'_>, year: i32) -> PyResult<Bound<'_, PyDate>> {
  python_date(
    py,
    value_error_on_panic(|| crate::calendar::holiday::easter_sunday(year))?,
  )
}

/// Return the third Wednesday of a quarterly IMM month.
#[pyfunction]
#[pyo3(name = "imm_date")]
pub fn py_imm_date(py: Python<'_>, year: i32, quarter_month: u32) -> PyResult<Bound<'_, PyDate>> {
  python_date(
    py,
    value_error_on_panic(|| crate::calendar::date_math::imm_date(year, quarter_month))?,
  )
}
