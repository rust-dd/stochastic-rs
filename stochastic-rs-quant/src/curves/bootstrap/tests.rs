//! The single-curve bootstrap on its smallest inputs.

use super::ladders::PAIRED;
use super::ladders::UNEVEN;
use super::ladders::assert_semiannual_pv;
use super::ladders::deposit_then_swaps;
use super::ladders::worst_miss;
use super::*;
use crate::calendar::Frequency;
use crate::curves::interpolation::interpolate_discount_factor;

#[test]
fn a_single_deposit_is_one_pillar() {
  let inst: Vec<BootstrapInstrument<f64>> = vec![BootstrapInstrument::Deposit {
    maturity: 1.0,
    rate: 0.05,
  }];
  let curve = bootstrap(BootstrapSpec::new(
    &inst,
    InterpolationMethod::LinearOnZeroRates,
  ))
  .unwrap();
  assert_eq!(curve.len(), 1);
  assert_eq!(curve.discount_factor(1.0), 1.0 / 1.05);
}

/// A zero par rate is a root at one, on the edge of `(0, 1)`: the node is `1` exactly.
#[test]
fn a_zero_par_rate_prices_its_node_at_one() {
  let inst: Vec<BootstrapInstrument<f64>> = vec![
    BootstrapInstrument::Deposit {
      maturity: 0.5,
      rate: 0.04,
    },
    BootstrapInstrument::Swap {
      maturity: 1.0,
      rate: 0.0,
      frequency: Frequency::SemiAnnual,
    },
  ];
  let spec = BootstrapSpec::new(&inst, InterpolationMethod::LinearOnZeroRates);
  assert_eq!(bootstrap(spec).unwrap().discount_factor(1.0), 1.0);
}

const LOG_LINEAR: InterpolationMethod = InterpolationMethod::LogLinearOnDiscountFactors;

const LINEAR_ZERO: InterpolationMethod = InterpolationMethod::LinearOnZeroRates;

fn six_month_deposit(rate: f64) -> BootstrapInstrument<f64> {
  BootstrapInstrument::Deposit {
    maturity: 0.5,
    rate,
  }
}

fn annual_swap(maturity: f64, rate: f64) -> BootstrapInstrument<f64> {
  BootstrapInstrument::Swap {
    maturity,
    rate,
    frequency: Frequency::Annual,
  }
}

fn built(inst: &[BootstrapInstrument<f64>], method: InterpolationMethod) -> DiscountCurve<f64> {
  bootstrap(BootstrapSpec::new(inst, method)).unwrap()
}

/// The node by mpmath on the same interpolation, a 6M deposit and one annual swap; the deposit's
/// flat zero rate would miss the par rate by 1 to 118 bp.
#[test]
fn a_swap_with_payments_past_the_last_pillar_reprices_on_the_built_curve() {
  let rows = [
    (0.03, 5.0, 0.04, LOG_LINEAR, 0.8215788082556382),
    (0.03, 5.0, 0.04, LINEAR_ZERO, 0.8205191839738211),
    (0.03, 10.0, 0.04, LOG_LINEAR, 0.6749343861014856),
    (0.03, 10.0, 0.04, LINEAR_ZERO, 0.6708761735232842),
    (0.01, 10.0, 0.05, LOG_LINEAR, 0.610934988718196),
    (0.01, 10.0, 0.05, LINEAR_ZERO, 0.591267015972375),
    (0.05, 5.0, 0.02, LOG_LINEAR, 0.9063259439727934),
    (0.05, 5.0, 0.02, LINEAR_ZERO, 0.9080919453093967),
    (0.03, 2.0, 0.04, LOG_LINEAR, 0.9244411548013117),
    (0.03, 2.0, 0.04, LINEAR_ZERO, 0.9243242075920116),
    (-0.002, 5.0, -0.001, LOG_LINEAR, 1.0050161522500663),
    (-0.002, 5.0, -0.001, LINEAR_ZERO, 1.0050195048883834),
  ];
  for (deposit, maturity, rate, method, node) in rows {
    let curve = built(
      &[six_month_deposit(deposit), annual_swap(maturity, rate)],
      method,
    );
    let (got, par) = (
      curve.discount_factor(maturity),
      curve.par_rate(maturity, Frequency::Annual),
    );
    let row = format!("{deposit}, {maturity}y at {rate}, {method:?}");
    assert!((got - node).abs() < 1e-14, "{row}: D = {got}");
    assert!((par - rate).abs() < 1e-14, "{row}: par = {par}");
  }
}

#[test]
fn every_interpolation_reprices_a_swap_past_the_last_pillar() {
  let methods = [
    LOG_LINEAR,
    LINEAR_ZERO,
    InterpolationMethod::CubicSplineOnZeroRates,
    InterpolationMethod::MonotoneConvex,
  ];
  for method in methods {
    let inst = [
      six_month_deposit(0.03),
      annual_swap(1.0, 0.032),
      annual_swap(4.0, 0.04),
    ];
    let par = built(&inst, method).par_rate(4.0, Frequency::Annual);
    assert!((par - 0.04).abs() < 1e-14, "{method:?}: par = {par}");
  }
}

#[test]
fn a_schedule_swap_past_the_last_pillar_takes_the_same_node() {
  let schedule = BootstrapInstrument::swap_on_times(0.04, vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5.0]);
  for method in [LOG_LINEAR, LINEAR_ZERO] {
    let by_schedule = built(&[six_month_deposit(0.03), schedule.clone()], method);
    let by_frequency = built(&[six_month_deposit(0.03), annual_swap(5.0, 0.04)], method);
    let (a, b) = (
      by_schedule.discount_factor(5.0),
      by_frequency.discount_factor(5.0),
    );
    assert!((a - b).abs() < 1e-15, "{method:?}: {a} against {b}");
    let par = by_schedule.par_rate(5.0, Frequency::Annual);
    assert!((par - 0.04).abs() < 1e-14, "{method:?}: par = {par}");
  }
}

/// The node by mpmath: `D(0.5) / 1.02²` log-linearly, a root on the zero rates.
#[test]
fn an_fra_or_a_future_starting_past_the_last_pillar_reprices_on_the_built_curve() {
  let fra = BootstrapInstrument::Fra {
    start: 1.0,
    end: 1.5,
    rate: 0.04,
  };
  let future = BootstrapInstrument::Future {
    start: 1.0,
    end: 1.5,
    price: 96.0,
    sigma: 0.0,
  };
  for (method, node) in [
    (LOG_LINEAR, 0.946964316490626),
    (LINEAR_ZERO, 0.949293875524884),
  ] {
    for quote in [fra.clone(), future.clone()] {
      let curve = built(&[six_month_deposit(0.03), quote], method);
      let (got, forward) = (
        curve.discount_factor(1.5),
        curve.simple_forward_rate(1.0, 1.5),
      );
      assert!((got - node).abs() < 1e-14, "{method:?}: D = {got}");
      assert!((forward - 0.04).abs() < 1e-13, "{method:?}: F = {forward}");
    }
  }
}

#[test]
fn a_ladder_with_a_pillar_at_every_payment_keeps_the_direct_formula() {
  let inst = [
    BootstrapInstrument::Deposit {
      maturity: 1.0,
      rate: 0.03,
    },
    BootstrapInstrument::Fra {
      start: 1.0,
      end: 1.5,
      rate: 0.033,
    },
    annual_swap(2.0, 0.035),
    annual_swap(3.0, 0.04),
  ];
  let d1 = 1.0 / 1.03;
  let d2 = (1.0 - 0.035 * d1) / (1.0 + 0.035);
  let d3 = (1.0 - 0.04 * (d1 + d2)) / (1.0 + 0.04);
  for method in [LOG_LINEAR, LINEAR_ZERO, InterpolationMethod::MonotoneConvex] {
    let curve = built(&inst, method);
    let nodes: Vec<f64> = curve.points().iter().map(|p| p.discount_factor).collect();
    assert_eq!(nodes[..3], [d1, d1 / (1.0 + 0.033 * 0.5), d2]);
    // `D(2)` is read at the last pillar through `exp` and `ln`.
    assert!(
      (nodes[3] - d3).abs() <= 1e-15,
      "{method:?}: {} against {d3}",
      nodes[3]
    );
  }
}

#[test]
fn a_segment_reads_what_the_curve_reads_between_its_pillars() {
  let p0 = CurvePoint {
    time: 0.75,
    discount_factor: 0.981,
  };
  for method in [LOG_LINEAR, LINEAR_ZERO] {
    for x in [0.893, 0.91, 1.02] {
      let p1 = CurvePoint {
        time: 3.5,
        discount_factor: x,
      };
      let start = CurvePoint {
        discount_factor: 0.5,
        ..p1
      };
      let segment = Segment::new(&p0, &start, method).unwrap().ending_at(x);
      for k in 1..100 {
        let t = 0.75 + 2.75 * k as f64 / 100.0;
        let curve = interpolate_discount_factor(&[p0, p1], t, method);
        assert_eq!(segment.read(t).0, curve, "{method:?}, x = {x}, t = {t}");
      }
    }
  }
}

/// From the origin the local methods hold the first zero rate flat: the segment reads `D₁^(t/t₁)`,
/// bit for bit with the curve's short end.
#[test]
fn a_segment_from_the_origin_reads_the_flat_short_end() {
  let origin = CurvePoint {
    time: 0.0,
    discount_factor: 1.0,
  };
  for method in [LOG_LINEAR, LINEAR_ZERO] {
    for x in [0.893, 0.97, 1.02] {
      let p1 = CurvePoint {
        time: 0.75,
        discount_factor: x,
      };
      let start = CurvePoint {
        discount_factor: 0.5,
        ..p1
      };
      let segment = Segment::new(&origin, &start, method).unwrap().ending_at(x);
      for k in 1..100 {
        let t = 0.75 * k as f64 / 100.0;
        let curve = interpolate_discount_factor(&[p1], t, method);
        assert_eq!(segment.read(t).0, curve, "{method:?}, x = {x}, t = {t}");
      }
    }
  }
}

const EVERY_METHOD: [InterpolationMethod; 4] = [
  LOG_LINEAR,
  LINEAR_ZERO,
  InterpolationMethod::CubicSplineOnZeroRates,
  InterpolationMethod::MonotoneConvex,
];

/// A FRA or a future with no pillar before it reads its start between the origin and its own
/// pillar, where one pillar holds the zero rate flat: `D(0.25) = x^½`; the nodes by mpmath.
#[test]
fn a_lone_fra_or_future_reads_its_start_between_the_origin_and_its_pillar() {
  let fra = BootstrapInstrument::Fra {
    start: 0.25,
    end: 0.5,
    rate: 0.03,
  };
  let future = BootstrapInstrument::Future {
    start: 0.25,
    end: 0.5,
    price: 97.0,
    sigma: 0.01,
  };
  let convexity = 0.5 * 0.01 * 0.01 * 0.25 * 0.5;
  for (quote, ratio, node) in [
    (fra, 1.0075, 0.9851670781791649),
    (future, 1.0 + 0.25 * (0.03 - convexity), 0.9851701339154242),
  ] {
    for method in EVERY_METHOD {
      let curve = built(std::slice::from_ref(&quote), method);
      let (start, end) = (curve.discount_factor(0.25), curve.discount_factor(0.5));
      assert!(
        (start / end - ratio).abs() < 1e-14,
        "{method:?}, {quote:?}: {start} / {end}"
      );
      assert!((end - node).abs() < 1e-15, "{method:?}, {quote:?}: {end}");
    }
  }
}

/// A two-coupon swap with no pillar before it: `D(1) = y`, `D(2) = y²` with
/// `1.04·y² + 0.04·y − 1 = 0`, whichever form names it.
#[test]
fn a_swap_with_no_pillar_before_it_reads_its_coupons_from_the_origin() {
  let y = (-0.04 + (0.04_f64 * 0.04 + 4.0 * 1.04).sqrt()) / (2.0 * 1.04);
  let forms = [
    annual_swap(2.0, 0.04),
    BootstrapInstrument::swap_on_times(0.04, vec![1.0, 2.0], Vec::new()),
  ];
  for method in EVERY_METHOD {
    for form in &forms {
      let curve = built(std::slice::from_ref(form), method);
      let node = curve.discount_factor(2.0);
      assert!((node - y * y).abs() < 1e-15, "{method:?}, {form:?}: {node}");
      let par = curve.par_rate(2.0, Frequency::Annual);
      assert!(
        (par - 0.04).abs() < 1e-14,
        "{method:?}, {form:?}: par = {par}"
      );
    }
  }
}

#[test]
fn a_swap_start_outside_the_origin_and_its_first_payment_is_an_invalid_quote() {
  let swap = |start: f64| BootstrapInstrument::SwapWithSchedule {
    rate: 0.03,
    start,
    fixed_times: vec![1.0, 2.0],
    fixed_accruals: vec![1.0, 1.0],
    float_times: Vec::new(),
  };
  for start in [f64::NAN, -0.25, 1.0, 1.5] {
    let quotes = [six_month_deposit(0.03), swap(start)];
    match bootstrap(BootstrapSpec::new(&quotes, LOG_LINEAR)) {
      Err(QuantError::InvalidQuote { index: 1, reason }) => {
        assert!(
          reason.starts_with("start must satisfy"),
          "{start}: {reason}"
        )
      }
      other => panic!("{start}: {other:?}"),
    }
  }
}

/// `swap_on_times` puts the start at the origin: a payment there or before names `fixed_times`.
#[test]
fn a_swap_paying_at_or_before_the_origin_names_its_fixed_times() {
  for first in [-1.0, 0.0] {
    let swap = BootstrapInstrument::swap_on_times(0.03, vec![first, 1.0], Vec::new());
    let quotes = [six_month_deposit(0.03), swap];
    match bootstrap(BootstrapSpec::new(&quotes, LOG_LINEAR)) {
      Err(QuantError::InvalidQuote { index: 1, reason }) => assert_eq!(
        reason,
        format!(
          "fixed_times must be positive and strictly increasing, got fixed_times = [{first:?}, 1.0]"
        )
      ),
      other => panic!("{first}: {other:?}"),
    }
  }
}

fn check_uneven_swaps(times: &[f64], rates: &[f64]) {
  let mut quotes = deposit_then_swaps::<f64>(times, rates);
  quotes.reverse();
  let method = InterpolationMethod::MonotoneConvex;
  let curve = bootstrap(BootstrapSpec::new(&quotes, method)).unwrap();
  assert_eq!(curve.method(), method);
  assert!(worst_miss(&curve, &quotes) < 1e-13);
  assert_semiannual_pv(&curve, times, rates);
}

const HIGH_LONG_RATES: [f64; 8] = [
  0.02978860912207537,
  0.08933329628603683,
  0.15293390091754996,
  0.15894734365669974,
  0.19668387015311425,
  0.19720812401152538,
  0.19916424573599914,
  0.19916653408727789,
];

/// All three ladders were priced on positive curves. A pillar using only earlier
/// maturities can still be negative or have no root before the last swap is added.
#[test]
fn uneven_swaps_reprice_after_an_unsuccessful_first_pass() {
  check_uneven_swaps(
    &PAIRED,
    &[
      0.018387835475495606,
      0.055155807456085594,
      0.1007372609853867,
      0.10501193302777569,
      0.14395460678566557,
      0.1446940824305321,
      0.1509112862992505,
      0.1509153970291189,
    ],
  );
  check_uneven_swaps(
    &UNEVEN,
    &[
      0.009455140660238115,
      0.009925076245221733,
      0.007776202532984191,
      0.00644841694503149,
      0.11226103030824175,
      0.11229503123330369,
    ],
  );
  check_uneven_swaps(&PAIRED, &HIGH_LONG_RATES);
}

#[test]
fn failed_recovery_preserves_the_original_quote_number() {
  let mut rates = HIGH_LONG_RATES;
  // The first coupon alone exceeds the notional. The original solve fails one swap earlier.
  rates[7] = 3.0;
  let mut quotes = deposit_then_swaps::<f64>(&PAIRED, &rates);
  quotes.reverse();
  let numbers = [17, 41, 12, 9, 8, 77, 62, 53];
  let spec = BootstrapSpec::new(&quotes, InterpolationMethod::MonotoneConvex);
  let error = bootstrap_numbered(spec, Some(&numbers)).unwrap_err();
  assert_eq!(error.to_string(), no_root(41).to_string());

  // Input validation still runs before any attempt at solving the partial curve.
  quotes[0] = annual_swap(30.0, f64::NAN);
  let invalid = BootstrapSpec::new(&quotes, InterpolationMethod::MonotoneConvex);
  assert!(matches!(
    bootstrap_numbered(invalid, Some(&numbers)),
    Err(QuantError::InvalidQuote { index: 17, .. })
  ));
}

#[test]
fn nearly_flat_swaps_reprice_even_when_the_sweep_barely_moves() {
  check_uneven_swaps(
    &UNEVEN,
    &[
      0.010221136486734395,
      0.010221136486891,
      0.01022113648673837,
      0.010221136486579149,
      0.010221136486628618,
      0.010221136486640968,
    ],
  );
  check_uneven_swaps(
    &UNEVEN,
    &[
      0.025231261015137285,
      0.025231261014809225,
      0.02523126101499064,
      0.025231261014601075,
      0.02523126101435401,
      0.025231261014374062,
    ],
  );
}

#[test]
fn duplicate_maturities_keep_both_original_quote_numbers() {
  let quotes = [
    annual_swap(2.0, 0.02),
    six_month_deposit(0.01),
    annual_swap(2.0, 0.03),
  ];
  let spec = BootstrapSpec::new(&quotes, InterpolationMethod::MonotoneConvex);
  let error = bootstrap_numbered(spec, Some(&[41, 12, 17])).unwrap_err();
  let QuantError::InvalidQuote { index, reason } = error else {
    panic!("{error}");
  };
  assert_eq!(index, 17);
  assert_eq!(
    reason,
    "maturity must differ from quote 41's, got maturity = 2.0 for both"
  );
}

/// Each new trial changes every spline coefficient. All coupons at that trial share one solve.
#[test]
fn one_spline_solve_per_curve_and_per_trial() {
  use crate::curves::interpolation::SOLVES;

  let method = InterpolationMethod::CubicSplineOnZeroRates;
  let instruments = deposit_then_swaps::<f64>(&PAIRED, &[0.04; 8]);
  let spec = BootstrapSpec::new(&instruments, method);
  let quotes = ordered_quotes(spec, None).unwrap();
  let mut points = first_pass(&quotes, None, method).unwrap();
  SOLVES.set(0);
  let curve = DiscountCurve::new(points.clone(), method);
  for step in 1..120 {
    let t = step as f64 * 0.25;
    assert!(curve.discount_factor(t).is_finite());
  }
  assert_eq!(SOLVES.get(), 1);
  for discount in [None, Some(&curve)] {
    let mut previous = None;
    for value in [0.85, 0.90] {
      points[2].discount_factor = value;
      SOLVES.set(0);
      let misses = residuals(&points, &quotes, discount, method)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
      assert_eq!(SOLVES.get(), 1);
      assert_ne!(previous.as_ref(), Some(&misses));
      previous = Some(misses);
    }
  }
}
