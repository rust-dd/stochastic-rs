//! A curve built from the crate's own helpers holds one time axis, the pricer's: each helper
//! places its pillar at its date's time on that axis and accrues from its start on its day count.

use std::sync::Arc;

use chrono::NaiveDate;
use stochastic_rs_quant::QuantError;
use stochastic_rs_quant::calendar::DayCountConvention;
use stochastic_rs_quant::calendar::Frequency;
use stochastic_rs_quant::calendar::ScheduleBuilder;
use stochastic_rs_quant::cashflows::FloatingIndex;
use stochastic_rs_quant::cashflows::IborIndex;
use stochastic_rs_quant::cashflows::RateTenor;
use stochastic_rs_quant::curves::BootstrapInstrument;
use stochastic_rs_quant::curves::BootstrapSpec;
use stochastic_rs_quant::curves::DiscountCurve;
use stochastic_rs_quant::curves::InterpolationMethod;
use stochastic_rs_quant::curves::bootstrap;
use stochastic_rs_quant::instruments::ForwardRateAgreement;
use stochastic_rs_quant::instruments::FraPosition;
use stochastic_rs_quant::instruments::SwaptionDirection;
use stochastic_rs_quant::instruments::VanillaInterestRateSwap;
use stochastic_rs_quant::market::DepositRateHelper;
use stochastic_rs_quant::market::FraRateHelper;
use stochastic_rs_quant::market::FuturesRateHelper;
use stochastic_rs_quant::market::Handle;
use stochastic_rs_quant::market::Quote;
use stochastic_rs_quant::market::RateHelper;
use stochastic_rs_quant::market::SimpleQuote;
use stochastic_rs_quant::market::SwapRateHelper;
use stochastic_rs_quant::market::build_curve;

const ACT360: DayCountConvention = DayCountConvention::Actual360;
const AXIS: DayCountConvention = DayCountConvention::Actual365Fixed;
const THIRTY360: DayCountConvention = DayCountConvention::Thirty360;
const METHODS: [InterpolationMethod; 3] = [
  InterpolationMethod::LogLinearOnDiscountFactors,
  InterpolationMethod::CubicSplineOnZeroRates,
  InterpolationMethod::MonotoneConvex,
];
const EVERY_METHOD: [InterpolationMethod; 4] = [
  InterpolationMethod::LogLinearOnDiscountFactors,
  InterpolationMethod::LinearOnZeroRates,
  InterpolationMethod::CubicSplineOnZeroRates,
  InterpolationMethod::MonotoneConvex,
];

fn d(year: i32, month: u32, day: u32) -> NaiveDate {
  NaiveDate::from_ymd_opt(year, month, day).unwrap()
}

fn quote(rate: f64) -> Handle<dyn Quote<f64>> {
  Handle::new(Arc::new(SimpleQuote::new(rate)) as Arc<dyn Quote<f64>>)
}

/// The FRA's forward on `curve` read on the ACT/365F axis.
fn forward(
  curve: &DiscountCurve<f64>,
  valuation: NaiveDate,
  start: NaiveDate,
  end: NaiveDate,
) -> f64 {
  let index = IborIndex::new("EUR-6M", RateTenor::SixMonths, ACT360);
  let fra = ForwardRateAgreement::new(FraPosition::Long, 1.0, 0.03, start, end, ACT360, index);
  fra.valuation(valuation, AXIS, curve).forward_rate
}

/// The `market` bench's mix: ACT/360 money market, ACT/365F swaps. rc.6's first cut read the 3.5 %
/// FRA 5.5 bp low and the 3 % deposit 4.1 bp low here.
#[test]
fn act360_deposit_and_fra_helpers_reprice_on_an_act365f_axis() {
  let valuation = d(2025, 1, 1);
  let deposit = DepositRateHelper::new(quote(0.03), valuation, d(2025, 7, 1), ACT360);
  let fra = FraRateHelper::new(quote(0.035), d(2025, 7, 1), d(2026, 1, 1), ACT360);
  let swaps = [(2, 0.038), (5, 0.04), (10, 0.042)].map(|(y, r)| {
    SwapRateHelper::new(
      quote(r),
      valuation,
      d(2025 + y, 1, 1),
      Frequency::SemiAnnual,
      AXIS,
    )
  });
  let mut helpers: Vec<&dyn RateHelper<f64>> = vec![&deposit, &fra];
  helpers.extend(swaps.iter().map(|h| h as &dyn RateHelper<f64>));
  for method in METHODS {
    let curve = build_curve(&helpers, valuation, AXIS, method).unwrap();
    let fra_rate = forward(&curve, valuation, d(2025, 7, 1), d(2026, 1, 1));
    let deposit_rate = forward(&curve, valuation, valuation, d(2025, 7, 1));
    assert!(
      (fra_rate - 0.035).abs() < 1e-14,
      "{method:?}: FRA {fra_rate}"
    );
    assert!(
      (deposit_rate - 0.03).abs() < 1e-14,
      "{method:?}: deposit {deposit_rate}"
    );
  }
}

/// Each swap helper's curve gives its own dated swap, fixed leg on its day count and ACT/360
/// floating leg, its quote as the fair rate; 40y and 50y quarterly and 20y monthly included.
#[test]
fn a_swap_helpers_curve_reprices_the_dated_swap_it_quotes() {
  let valuation = d(2025, 1, 1);
  let deposit = DepositRateHelper::new(quote(0.03), valuation, d(2025, 7, 1), ACT360);
  let index = FloatingIndex::Ibor(IborIndex::new("X-6M", RateTenor::SixMonths, ACT360));
  for fixed_day_count in [AXIS, DayCountConvention::Thirty360] {
    let swaps = [
      (2, 0.038, Frequency::SemiAnnual),
      (5, 0.04, Frequency::SemiAnnual),
      (10, 0.042, Frequency::SemiAnnual),
      (20, 0.0425, Frequency::Monthly),
      (30, 0.043, Frequency::SemiAnnual),
      (40, 0.0435, Frequency::Quarterly),
      (50, 0.044, Frequency::Quarterly),
    ]
    .map(|(years, rate, frequency)| {
      let maturity = d(2025 + years, 1, 1);
      let helper =
        SwapRateHelper::new(quote(rate), valuation, maturity, frequency, fixed_day_count);
      (maturity, rate, frequency, helper)
    });
    let mut helpers: Vec<&dyn RateHelper<f64>> = vec![&deposit];
    helpers.extend(swaps.iter().map(|(.., h)| h as &dyn RateHelper<f64>));
    for method in METHODS {
      let curve = build_curve(&helpers, valuation, AXIS, method).unwrap();
      for (maturity, rate, frequency, _) in &swaps {
        let schedule = |frequency| {
          ScheduleBuilder::new(valuation, *maturity)
            .frequency(frequency)
            .build()
        };
        let swap = VanillaInterestRateSwap::new(
          SwaptionDirection::Payer,
          &schedule(*frequency),
          &schedule(Frequency::SemiAnnual),
          1.0,
          *rate,
          fixed_day_count,
          index.clone(),
          0.0,
          ACT360,
        );
        let fair = swap.valuation(valuation, AXIS, &curve).fair_rate;
        assert!(
          (fair - rate).abs() < 1e-13,
          "{fixed_day_count:?} {method:?} {maturity}: {fair} against {rate}"
        );
      }
    }
  }
}

/// A futures helper's convexity-adjusted rate, `σ²·t₁·t₂/2` on the axis' times, is the ACT/360
/// forward its period reads on the ACT/365F axis.
#[test]
fn a_futures_helper_reprices_its_adjusted_forward_on_the_axis() {
  let valuation = d(2025, 1, 1);
  let (start, end) = (d(2025, 3, 19), d(2025, 6, 18));
  let deposit = DepositRateHelper::new(quote(0.03), valuation, start, ACT360);
  let future = FuturesRateHelper::new(quote(96.5), start, end, ACT360, 0.01);
  let helpers: [&dyn RateHelper<f64>; 2] = [&deposit, &future];
  let (t1, t2) = (
    AXIS.year_fraction::<f64>(valuation, start),
    AXIS.year_fraction::<f64>(valuation, end),
  );
  let adjusted = 0.035 - 0.5 * 0.01 * 0.01 * t1 * t2;
  for method in METHODS {
    let curve = build_curve(&helpers, valuation, AXIS, method).unwrap();
    let rate = forward(&curve, valuation, start, end);
    assert!(
      (rate - adjusted).abs() < 1e-14,
      "{method:?}: {rate} against {adjusted}"
    );
  }
}

/// A T+2 deposit, the first pillar, is `D(t_s)/D(t_e) = 1 + rate·α` on its curve; where the short
/// end is a flat zero rate its node is `(1 + rate·α)^(−t_e/(t_e − t_s))`, sweep or not.
#[test]
fn a_t2_deposit_helper_prices_its_period_from_its_start() {
  let valuation = d(2025, 1, 1);
  let (spot, end) = (d(2025, 1, 3), d(2025, 7, 3));
  let deposit = DepositRateHelper::new(quote(0.03), spot, end, ACT360);
  let swaps = [(2, 0.034), (5, 0.037)].map(|(years, rate)| {
    let maturity = d(2025 + years, 1, 3);
    SwapRateHelper::new(quote(rate), spot, maturity, Frequency::SemiAnnual, AXIS)
  });
  let mut helpers: Vec<&dyn RateHelper<f64>> = vec![&deposit];
  helpers.extend(swaps.iter().map(|h| h as &dyn RateHelper<f64>));
  let (ts, te) = (
    AXIS.year_fraction::<f64>(valuation, spot),
    AXIS.year_fraction::<f64>(valuation, end),
  );
  let ratio = 1.0 + 0.03 * ACT360.year_fraction::<f64>(spot, end);
  for method in EVERY_METHOD {
    let curve = build_curve(&helpers, valuation, AXIS, method).unwrap();
    let (start, stop) = (curve.discount_factor(ts), curve.discount_factor(te));
    assert!(
      (start / stop - ratio).abs() < 1e-14,
      "{method:?}: {} against {ratio}",
      start / stop
    );
    if method != InterpolationMethod::MonotoneConvex {
      let node = ratio.powf(-te / (te - ts));
      assert!(
        (stop - node).abs() < 1e-14,
        "{method:?}: {stop} against {node}"
      );
    }
  }
}

/// A deposit that started before the valuation date reprices on no curve from it, and the bootstrap
/// names it by the helper's position.
#[test]
fn a_deposit_that_started_before_the_valuation_date_is_an_invalid_quote() {
  let valuation = d(2025, 1, 6);
  let deposit = DepositRateHelper::new(quote(0.03), d(2025, 1, 3), d(2025, 7, 3), ACT360);
  let swap = SwapRateHelper::new(
    quote(0.035),
    valuation,
    d(2030, 1, 6),
    Frequency::SemiAnnual,
    AXIS,
  );
  let helpers: [&dyn RateHelper<f64>; 2] = [&swap, &deposit];
  match build_curve(&helpers, valuation, AXIS, METHODS[0]) {
    Err(QuantError::InvalidQuote { index: 1, reason }) => {
      assert!(
        reason.starts_with("start must satisfy `start >= T::zero()"),
        "{reason}"
      )
    }
    other => panic!("{other:?}"),
  }
}

#[test]
#[should_panic(
  expected = "start_date must satisfy `start_date < maturity_date`, got start_date = 2025-07-03, maturity_date = 2025-07-03"
)]
fn a_deposit_helper_starting_at_its_maturity_is_a_precondition() {
  let date = d(2025, 7, 3);
  let _ = DepositRateHelper::<f64>::new(quote(0.03), date, date, ACT360);
}

#[test]
#[should_panic(
  expected = "start_date must satisfy `start_date < end_date`, got start_date = 2025-07-01, end_date = 2025-07-01"
)]
fn a_fra_helper_starting_at_its_end_is_a_precondition() {
  let date = d(2025, 7, 1);
  let _ = FraRateHelper::<f64>::new(quote(0.035), date, date, ACT360);
}

#[test]
#[should_panic(
  expected = "start_date must satisfy `start_date < end_date`, got start_date = 2025-06-18, end_date = 2025-03-19"
)]
fn a_futures_helper_starting_after_its_end_is_a_precondition() {
  let (start, end) = (d(2025, 6, 18), d(2025, 3, 19));
  let _ = FuturesRateHelper::<f64>::new(quote(96.5), start, end, ACT360, 0.01);
}

/// `(D(t_s) − D(t_n)) / Σ αᵢ·D(tᵢ)`, the par rate of the swap from `start` to `maturity` on its
/// unadjusted schedule, `df` the discount factor at a date.
fn par_rate(
  (start, maturity): (NaiveDate, NaiveDate),
  frequency: Frequency,
  day_count: DayCountConvention,
  df: impl Fn(NaiveDate) -> f64,
) -> f64 {
  let dates = ScheduleBuilder::new(start, maturity)
    .frequency(frequency)
    .build()
    .dates;
  let annuity = dates
    .windows(2)
    .map(|w| day_count.year_fraction::<f64>(w[0], w[1]) * df(w[1]))
    .sum::<f64>();
  (df(start) - df(maturity)) / annuity
}

/// The times and accruals of the fixed leg a swap helper builds.
fn fixed_leg(
  helper: &dyn RateHelper<f64>,
  valuation: NaiveDate,
  axis: DayCountConvention,
) -> (Vec<f64>, Vec<f64>) {
  match helper.to_instrument(valuation, axis) {
    Some(BootstrapInstrument::SwapWithSchedule {
      fixed_times,
      fixed_accruals,
      ..
    }) => (fixed_times, fixed_accruals),
    other => panic!("expected a scheduled swap, got {other:?}"),
  }
}

/// A T+2 5y swap accrues its first coupon from settlement, `0.5` on 30/360 where the valuation date
/// gave `182/360`; quoted off a flat curve, its helpers give back that curve and its par rate.
#[test]
fn a_t2_swap_helper_starts_both_legs_at_settlement() {
  let valuation = d(2025, 1, 1);
  let (spot, end) = (d(2025, 1, 3), d(2025, 7, 3));
  let known = |date: NaiveDate| (-0.03 * AXIS.year_fraction::<f64>(valuation, date)).exp();
  let deposit_rate = (known(spot) / known(end) - 1.0) / ACT360.year_fraction::<f64>(spot, end);
  let deposit = DepositRateHelper::new(quote(deposit_rate), spot, end, ACT360);
  let swaps = [2, 5, 10].map(|years| {
    let maturity = d(2025 + years, 1, 3);
    let rate = par_rate((spot, maturity), Frequency::SemiAnnual, THIRTY360, known);
    let helper = SwapRateHelper::new(
      quote(rate),
      spot,
      maturity,
      Frequency::SemiAnnual,
      THIRTY360,
    );
    (maturity, rate, helper)
  });
  assert_eq!(fixed_leg(&swaps[1].2, valuation, AXIS).1, [0.5; 10]);
  let mut helpers: Vec<&dyn RateHelper<f64>> = vec![&deposit];
  helpers.extend(swaps.iter().map(|(.., h)| h as &dyn RateHelper<f64>));
  let (maturity, quoted, _) = &swaps[1];
  for method in EVERY_METHOD {
    let curve = build_curve(&helpers, valuation, AXIS, method).unwrap();
    for p in curve.points() {
      let want = (-0.03 * p.time).exp();
      assert!(
        (p.discount_factor - want).abs() < 1e-14,
        "{method:?} at {}: {} against {want}",
        p.time,
        p.discount_factor
      );
    }
    let df = |date| curve.discount_factor(AXIS.year_fraction(valuation, date));
    let rate = par_rate((spot, *maturity), Frequency::SemiAnnual, THIRTY360, df);
    assert!(
      (rate - quoted).abs() < 1e-14,
      "{method:?}: {rate} against {quoted}"
    );
  }
}

/// A swap settling a year forward accrues `[1, 1, 1, 1, 1]` on 30/360 where the valuation date gave
/// `[2, 1, 1, 1, 1]`; its curve solves `D(1) − D(6) = S·Σ αᵢD(tᵢ)`, the local nodes by mpmath.
#[test]
fn a_forward_starting_swap_helper_solves_its_own_equation() {
  let valuation = d(2025, 1, 1);
  let deposit = DepositRateHelper::new(quote(0.03), valuation, d(2026, 1, 1), THIRTY360);
  let forward = SwapRateHelper::new(
    quote(0.035),
    d(2026, 1, 1),
    d(2031, 1, 1),
    Frequency::Annual,
    THIRTY360,
  );
  let times = [2.0, 3.0, 4.0, 5.0, 6.0];
  let leg = fixed_leg(&forward, valuation, THIRTY360);
  assert_eq!(leg, (times.to_vec(), vec![1.0; 5]));
  let helpers: [&dyn RateHelper<f64>; 2] = [&deposit, &forward];
  for method in EVERY_METHOD {
    let curve = build_curve(&helpers, valuation, THIRTY360, method).unwrap();
    let df = |t: f64| curve.discount_factor(t);
    let miss = df(1.0) - df(6.0) - 0.035 * times.map(df).iter().sum::<f64>();
    assert!(miss.abs() < 1e-14, "{method:?}: {miss:e}");
  }
  for (method, node) in [
    (
      InterpolationMethod::LogLinearOnDiscountFactors,
      0.8174496765616736,
    ),
    (InterpolationMethod::LinearOnZeroRates, 0.8169844386434004),
  ] {
    let curve = build_curve(&helpers, valuation, THIRTY360, method).unwrap();
    let got = curve.discount_factor(6.0);
    assert!(
      (got - node).abs() < 1e-14,
      "{method:?}: {got} against {node}"
    );
  }
}

/// A swap that settled before the valuation date reprices on no curve from it, and the bootstrap
/// names it by the helper's position; one whose last payment is past has matured and gives none.
#[test]
fn a_swap_that_settled_before_the_valuation_date_is_an_invalid_quote() {
  let valuation = d(2025, 1, 6);
  let deposit = DepositRateHelper::new(quote(0.03), valuation, d(2025, 7, 6), ACT360);
  let seasoned = SwapRateHelper::new(
    quote(0.035),
    d(2025, 1, 3),
    d(2030, 1, 3),
    Frequency::SemiAnnual,
    AXIS,
  );
  let helpers: [&dyn RateHelper<f64>; 2] = [&deposit, &seasoned];
  match build_curve(&helpers, valuation, AXIS, METHODS[0]) {
    Err(QuantError::InvalidQuote { index: 1, reason }) => {
      assert!(
        reason.starts_with("start must satisfy `start >= T::zero()"),
        "{reason}"
      )
    }
    other => panic!("{other:?}"),
  }
  let matured = SwapRateHelper::new(
    quote(0.035),
    d(2020, 1, 3),
    d(2025, 1, 3),
    Frequency::SemiAnnual,
    AXIS,
  );
  assert!(matured.to_instrument(valuation, AXIS).is_none());
}

#[test]
#[should_panic(
  expected = "settlement_date must satisfy `settlement_date < maturity_date`, got settlement_date = 2030-01-03, maturity_date = 2030-01-03"
)]
fn a_swap_helper_settling_at_its_maturity_is_a_precondition() {
  let date = d(2030, 1, 3);
  let _ = SwapRateHelper::<f64>::new(quote(0.03), date, date, Frequency::Annual, AXIS);
}

/// The `market` bench's seven helpers, starting on the valuation date, build bit for bit the curve
/// of the instruments they built before their start dates were read.
#[test]
fn helpers_starting_on_the_valuation_date_build_the_curve_they_built_before() {
  let valuation = d(2025, 1, 1);
  let m = |months| valuation + chrono::Months::new(months);
  let t = |date| AXIS.year_fraction::<f64>(valuation, date);
  let deposit = DepositRateHelper::new(quote(0.03), valuation, m(1), ACT360);
  let fras = [(1, 6, 0.032), (6, 12, 0.035)];
  let fra_helpers = fras.map(|(a, b, rate)| FraRateHelper::new(quote(rate), m(a), m(b), ACT360));
  let swaps = [(2, 0.038), (5, 0.04), (10, 0.042), (30, 0.043)].map(|(years, rate)| {
    let maturity = m(12 * years);
    let helper = SwapRateHelper::new(
      quote(rate),
      valuation,
      maturity,
      Frequency::SemiAnnual,
      AXIS,
    );
    (maturity, rate, helper)
  });
  let mut helpers: Vec<&dyn RateHelper<f64>> = vec![&deposit];
  helpers.extend(fra_helpers.iter().map(|h| h as &dyn RateHelper<f64>));
  helpers.extend(swaps.iter().map(|(.., h)| h as &dyn RateHelper<f64>));
  let mut before = vec![BootstrapInstrument::Deposit {
    maturity: t(m(1)),
    rate: 0.03 * ACT360.year_fraction::<f64>(valuation, m(1)) / t(m(1)),
  }];
  before.extend(fras.map(|(a, b, rate)| BootstrapInstrument::Fra {
    start: t(m(a)),
    end: t(m(b)),
    rate: rate * ACT360.year_fraction::<f64>(m(a), m(b)) / (t(m(b)) - t(m(a))),
  }));
  for (maturity, rate, _) in &swaps {
    let dates = ScheduleBuilder::new(valuation, *maturity)
      .frequency(Frequency::SemiAnnual)
      .build()
      .dates;
    before.push(BootstrapInstrument::SwapWithSchedule {
      rate: *rate,
      start: 0.0,
      fixed_times: dates[1..].iter().map(|&date| t(date)).collect(),
      fixed_accruals: dates
        .windows(2)
        .map(|w| AXIS.year_fraction::<f64>(w[0], w[1]))
        .collect(),
      float_times: Vec::new(),
    });
  }
  let bits = |curve: DiscountCurve<f64>| {
    let points = curve.points().iter();
    points
      .map(|p| (p.time.to_bits(), p.discount_factor.to_bits()))
      .collect::<Vec<_>>()
  };
  for method in EVERY_METHOD {
    let now = build_curve(&helpers, valuation, AXIS, method).unwrap();
    let then = bootstrap(BootstrapSpec::new(&before, method)).unwrap();
    assert_eq!(bits(now), bits(then), "{method:?}");
  }
}
