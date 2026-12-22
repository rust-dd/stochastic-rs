//! The global solve where Gauss–Seidel sweeps stop halving: a curve it returns reprices every
//! quote, and where Newton reaches none the error names the solve, not a quote.

use ndarray::array;

use super::super::bootstrap;
use super::super::first_pass;
use super::super::ladders::GLOBAL;
use super::super::ladders::Ladder;
use super::super::ladders::Lcg;
use super::super::ladders::ladder;
use super::super::ladders::worst_miss;
use super::super::sweep::settles;
use super::reprice_together;
use crate::QuantError;
use crate::calendar::Frequency;
use crate::curves::bootstrap::BootstrapSpec;
use crate::curves::discount_curve::DiscountCurve;
use crate::curves::types::BootstrapInstrument;
use crate::curves::types::InterpolationMethod;
use crate::traits::RealExt;

/// `2^10·ε` bounds a relative node step and the final Newton error per unit notional.
const TOLERANCE: f64 = 1024.0 * f64::EPSILON;

const UNEVEN: [f64; 6] = [0.5, 1.0, 1.5, 2.0, 29.5, 30.0];

const PAIRED: [f64; 8] = [0.5, 1.0, 4.5, 5.0, 14.5, 15.0, 29.5, 30.0];

fn deposit_then_swaps<T: RealExt>(times: &[f64], rates: &[f64]) -> Vec<BootstrapInstrument<T>> {
  let deposit = BootstrapInstrument::Deposit {
    maturity: T::from_f64_fast(times[0]),
    rate: T::from_f64_fast(rates[0]),
  };
  let swaps = times
    .iter()
    .zip(rates)
    .skip(1)
    .map(|(&maturity, &rate)| BootstrapInstrument::Swap {
      maturity: T::from_f64_fast(maturity),
      rate: T::from_f64_fast(rate),
      frequency: Frequency::SemiAnnual,
    });
  std::iter::once(deposit).chain(swaps).collect()
}

/// The uneven ladders the first pass builds under `method`, with their case numbers.
fn uneven(method: InterpolationMethod) -> Vec<(usize, Ladder)> {
  let mut rng = Lcg(7);
  (0..1800)
    .map(|case| (case, ladder(&mut rng, case)))
    .filter(|(_, ladder)| {
      ladder.uneven && first_pass(BootstrapSpec::new(&ladder.quotes, method), None).is_ok()
    })
    .collect()
}

/// At 2 bp of noise each of the 36 ladders has a curve; the first pass misses a quote by up to
/// 20.5 bp there, and the sweeps settle on 4 (cubic) and 25 (monotone convex).
#[test]
fn every_uneven_ladder_at_two_basis_points_builds_and_reprices() {
  for method in GLOBAL {
    let ladders = uneven(method)
      .into_iter()
      .filter(|(_, ladder)| ladder.noise == 0.0002)
      .collect::<Vec<_>>();
    assert_eq!(ladders.len(), 36, "{method:?}");
    let failures = ladders
      .iter()
      .filter_map(
        |(case, ladder)| match bootstrap(BootstrapSpec::new(&ladder.quotes, method)) {
          Ok(curve) => {
            let miss = worst_miss(&curve, &ladder.quotes);
            let off = || format!("case {case}: a quote is {miss:e} off");
            if miss < 1e-13 { None } else { Some(off()) }
          }
          Err(error) => Some(format!("case {case}: {error}")),
        },
      )
      .collect::<Vec<_>>();
    assert!(
      failures.is_empty(),
      "{method:?}: {} of 36 fail: {:#?}",
      failures.len(),
      &failures[..failures.len().min(4)]
    );
  }
}

/// Up to 100 bp of noise, where some ladders have no curve: one that builds reprices, and one
/// that does not is refused by the solve, never as a quote without a discount factor.
#[test]
fn an_uneven_ladder_at_any_noise_reprices_or_names_the_solve() {
  for method in GLOBAL {
    for (case, ladder) in uneven(method) {
      match bootstrap(BootstrapSpec::new(&ladder.quotes, method)) {
        Ok(curve) => {
          let miss = worst_miss(&curve, &ladder.quotes);
          assert!(miss < 1e-13, "{method:?} case {case}: {miss:e}");
        }
        Err(QuantError::Optimizer { what, reason }) => assert!(
          what == "bootstrap" && reason.starts_with(NO_CURVE),
          "{method:?} case {case}: {reason}"
        ),
        Err(other) => panic!("{method:?} case {case}: {other}"),
      }
    }
  }
}

const NO_CURVE: &str = "Newton on every node found no curve that reprices the quotes together";

/// A 10 bp step between the 29.5 and 30 year swaps: least squares from 80 starts leaves a quote
/// `1.9e-3` of a unit notional off under the cubic spline, which has no curve; monotone convex has.
#[test]
fn a_ladder_with_no_curve_names_the_solve_and_not_a_quote() {
  let rates = [0.0735, 0.0724, 0.0722, 0.0714, 0.0717, 0.0727];
  let quotes = deposit_then_swaps::<f64>(&UNEVEN, &rates);
  let cubic = BootstrapSpec::new(&quotes, InterpolationMethod::CubicSplineOnZeroRates);
  assert!(first_pass(cubic, None).is_ok());
  match bootstrap(cubic) {
    Err(QuantError::Optimizer { what, reason }) => {
      assert!(
        what == "bootstrap" && reason.starts_with(NO_CURVE),
        "{reason}"
      )
    }
    other => panic!("{other:?}"),
  }
  let convex = bootstrap(BootstrapSpec::new(
    &quotes,
    InterpolationMethod::MonotoneConvex,
  ))
  .unwrap();
  assert!(worst_miss(&convex, &quotes) < 1e-13);
}

/// Equal par quotes across a gap make two discrete forwards equal, which puts monotone convex's
/// curve where the four regions of Hagan & West's `g` meet.
const FLAT: [(&[f64], &[f64]); 9] = [
  (&UNEVEN, &[0.03, 0.03, 0.03, 0.031, 0.031, 0.031]),
  (&UNEVEN, &[0.03, 0.03, 0.03, 0.0301, 0.0301, 0.0301]),
  (&UNEVEN, &[0.05, 0.05, 0.05, 0.0525, 0.0525, 0.0525]),
  (&UNEVEN, &[0.02, 0.025, 0.03, 0.035, 0.035, 0.035]),
  (&UNEVEN, &[0.04, 0.04, 0.039, 0.038, 0.038, 0.038]),
  (&UNEVEN, &[0.03, 0.03, 0.03, 0.03, 0.0300001, 0.0300001]),
  (
    &[0.5, 1.0, 2.0, 9.5, 10.0],
    &[0.03, 0.03, 0.031, 0.031, 0.031],
  ),
  (&[0.5, 1.0, 10.0, 10.5], &[0.03, 0.031, 0.031, 0.031]),
  (
    &[0.5, 1.0, 2.0, 19.5, 20.0],
    &[0.03, 0.03, 0.031, 0.031, 0.031],
  ),
];

/// The par quotes of monotone-convex curves whose node forwards sit on a bound of Hagan & West's
/// (60)–(62), `0` or `2·f_d`, or on a flat stretch, exactly or within a relative `1e-7`.
const KINKS: [(&[f64], &[f64]); 9] = [
  (
    &PAIRED,
    &[
      0.01977076899073582,
      0.023107276301193854,
      0.031420348911258084,
      0.03158157971434928,
      0.038751815491125906,
      0.037848467951053,
      0.044117089722940456,
      0.04465191129012899,
    ],
  ),
  (
    &UNEVEN,
    &[
      0.018214374872909556,
      0.019688058208815733,
      0.03416516674214164,
      0.044265961808775865,
      0.04423572707903498,
      0.043768448723500684,
    ],
  ),
  (
    &UNEVEN,
    &[
      0.02955136324101737,
      0.029551363375427086,
      0.02955136374939396,
      0.029551364278427358,
      0.029551363151437058,
      0.029551363181979973,
    ],
  ),
  (
    &UNEVEN,
    &[
      0.02968034133788633,
      0.027356122906456854,
      0.02895124539065659,
      0.03229307760551173,
      0.04402878545959909,
      0.04441290565416543,
    ],
  ),
  (
    &PAIRED,
    &[
      0.01517473396456337,
      0.04551986752302976,
      0.0724886492060949,
      0.07530473622124916,
      0.09971130806718817,
      0.10040117170831722,
      0.10569545794997365,
      0.10552480311431757,
    ],
  ),
  (
    &PAIRED,
    &[
      0.009562987968541492,
      0.006375327998714184,
      0.004319453704914267,
      0.004198320846985585,
      0.03782346107351351,
      0.039767873532503835,
      0.059716294269640494,
      0.05985394155841503,
    ],
  ),
  (
    &PAIRED,
    &[
      0.02945447492475939,
      0.08833196372041632,
      0.10906393869790677,
      0.10732376175867625,
      0.07138550120523976,
      0.07083276638894877,
      0.05471607579957252,
      0.054145893017917175,
    ],
  ),
  (
    &UNEVEN,
    &[
      0.028706814921600543,
      0.03434783087804736,
      0.03446177132237536,
      0.03545741006414879,
      0.04585340549693538,
      0.04623722892281548,
    ],
  ),
  (
    &UNEVEN,
    &[
      0.005917279896661132,
      0.017751581473791512,
      0.02465336553745556,
      0.026921595367326405,
      0.04043945019075233,
      0.04082147873343818,
    ],
  ),
];

fn monotone_convex_failures(ladders: &[(&[f64], &[f64])]) -> Vec<String> {
  ladders
    .iter()
    .filter_map(|&(times, rates)| {
      let quotes = deposit_then_swaps::<f64>(times, rates);
      match bootstrap(BootstrapSpec::new(
        &quotes,
        InterpolationMethod::MonotoneConvex,
      )) {
        Ok(curve) => {
          let miss = worst_miss(&curve, &quotes);
          (miss.is_nan() || miss >= 1e-13).then(|| format!("{rates:?}: {miss:e}"))
        }
        Err(error) => Some(format!("{rates:?}: {error}")),
      }
    })
    .collect()
}

#[test]
fn a_flat_stretch_under_monotone_convex_builds_and_reprices() {
  let failures = monotone_convex_failures(&FLAT);
  assert!(
    failures.is_empty(),
    "{} of 9: {failures:#?}",
    failures.len()
  );
}

#[test]
fn a_curve_on_monotone_convex_bounds_builds_and_reprices() {
  let failures = monotone_convex_failures(&KINKS);
  assert!(
    failures.is_empty(),
    "{} of 9: {failures:#?}",
    failures.len()
  );
}

/// The sweeps' nodes and Newton's from one first pass, where the sweeps settle: how far apart the
/// two leave a node, relative to itself.
fn apart(
  quotes: &[BootstrapInstrument<f64>],
  discount: Option<&DiscountCurve<f64>>,
  method: InterpolationMethod,
) -> Option<f64> {
  let mut spec = BootstrapSpec::new(quotes, method);
  spec.discount = discount;
  let (first, order) = first_pass(spec, None).ok()?;
  let numbered = order
    .iter()
    .map(|&index| (&quotes[index], index))
    .collect::<Vec<_>>();
  let mut swept = first.clone();
  if !settles(&mut swept, &numbered, discount, method, TOLERANCE) {
    return None;
  }
  let mut solved = first;
  reprice_together(&mut solved, &numbered, discount, method, TOLERANCE).unwrap();
  let moves = swept
    .iter()
    .zip(&solved)
    .map(|(a, b)| (a.discount_factor / b.discount_factor - 1.0).abs());
  Some(f64::max_or_nan_fold(moves))
}

/// Sweeps that halve their moves stop within `2^10·ε` of the root and Newton's last step is no
/// longer, so the two curves are within twice that of each other.
#[test]
fn newton_lands_on_the_sweeps_curve_where_they_settle() {
  for method in GLOBAL {
    let mut rng = Lcg(7);
    let mut compared = 0;
    for case in 0..120 {
      let ladder = ladder(&mut rng, case);
      if let Some(apart) = apart(&ladder.quotes, None, method) {
        assert!(
          apart <= 2.0 * TOLERANCE,
          "{method:?} case {case}: {apart:e}"
        );
        compared += 1;
      }
    }
    assert!(compared >= 60, "{method:?}: {compared} ladders compared");
  }
}

/// The same against an exogenous discount curve, where a swap's miss is its floating leg on the
/// forecast curve less its fixed leg.
#[test]
fn newton_lands_on_the_sweeps_forecast_curve() {
  let ois = DiscountCurve::from_zero_rates(
    array![0.25, 1.0, 5.0, 10.0, 30.0].view(),
    array![0.02, 0.022, 0.026, 0.029, 0.03].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let mut quotes = vec![BootstrapInstrument::Deposit {
    maturity: 0.5,
    rate: 0.031,
  }];
  for (years, rate) in [(2_u32, 0.033), (5, 0.036), (10, 0.039), (30, 0.041)] {
    let fixed = (1..=years).map(f64::from).collect::<Vec<_>>();
    let float = (1..=2 * years)
      .map(|i| 0.5 * f64::from(i))
      .collect::<Vec<_>>();
    quotes.push(BootstrapInstrument::swap_on_times(rate, fixed, float));
  }
  for method in GLOBAL {
    let apart = apart(&quotes, Some(&ois), method).expect("the sweeps settle");
    assert!(apart <= 2.0 * TOLERANCE, "{method:?}: {apart:e}");
  }
}

/// In `f32` too the sweeps stop halving on these ladders and Newton reprices them; its floor,
/// `2^10·ε` of a unit notional, leaves a long swap under `1e-5` off.
#[test]
fn newton_reprices_uneven_ladders_in_f32() {
  let example = [0.05, 0.0501, 0.0501, 0.0499, 0.0498, 0.0496];
  for (rates, method) in [
    (&example[..], InterpolationMethod::CubicSplineOnZeroRates),
    (FLAT[0].1, InterpolationMethod::MonotoneConvex),
  ] {
    let quotes = deposit_then_swaps::<f32>(&UNEVEN, rates);
    let spec = BootstrapSpec::new(&quotes, method);
    let (mut points, order) = first_pass(spec, None).unwrap();
    let numbered = order
      .iter()
      .map(|&index| (&quotes[index], index))
      .collect::<Vec<_>>();
    let tolerance = 1024.0 * f32::EPSILON;
    assert!(
      !settles(&mut points, &numbered, None, method, tolerance),
      "{method:?}"
    );
    let curve = bootstrap(spec).unwrap_or_else(|error| panic!("{method:?}: {error}"));
    let miss = worst_miss(&curve, &quotes);
    assert!(miss < 1e-5, "{method:?}: {miss:e}");
  }
}

fn forecast_ladder(rates: &[f64]) -> Vec<BootstrapInstrument<f64>> {
  let deposit = BootstrapInstrument::Deposit {
    maturity: UNEVEN[0],
    rate: rates[0],
  };
  let swaps = UNEVEN[1..]
    .iter()
    .zip(&rates[1..])
    .map(|(&maturity, &rate)| {
      let times = (1..=(2.0 * maturity) as u32)
        .map(|i| 0.5 * f64::from(i))
        .collect::<Vec<_>>();
      BootstrapInstrument::swap_on_times(rate, times.clone(), times)
    });
  std::iter::once(deposit).chain(swaps).collect()
}

/// The par rate of a schedule swap's floating leg forecast on `curve` and discounted on `ois`, less
/// its quote.
fn forecast_miss(
  curve: &DiscountCurve<f64>,
  ois: &DiscountCurve<f64>,
  quote: &BootstrapInstrument<f64>,
) -> f64 {
  let BootstrapInstrument::SwapWithSchedule {
    rate,
    start,
    fixed_times,
    fixed_accruals,
    float_times,
  } = quote
  else {
    unreachable!("a forecast ladder's swaps carry their schedules");
  };
  let (mut floating, mut previous) = (0.0, curve.discount_factor(*start));
  for &time in float_times {
    let next = curve.discount_factor(time);
    floating += ois.discount_factor(time) * (previous / next - 1.0);
    previous = next;
  }
  let annuity = fixed_times
    .iter()
    .zip(fixed_accruals)
    .map(|(&time, &accrual)| accrual * ois.discount_factor(time))
    .sum::<f64>();
  floating / annuity - rate
}

/// Against a discount curve too the uneven pillars' sweeps stop halving: `bootstrap` hands the
/// forecast curve to Newton, and each swap's floating leg comes back to its fixed leg.
#[test]
fn a_forecast_ladder_whose_sweeps_stop_halving_builds_through_newton() {
  let ois = DiscountCurve::from_zero_rates(
    array![0.25, 1.0, 5.0, 10.0, 30.0].view(),
    array![0.045, 0.046, 0.047, 0.048, 0.048].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let quotes = forecast_ladder(&[0.05, 0.0501, 0.0501, 0.0499, 0.0498, 0.0496]);
  let method = InterpolationMethod::CubicSplineOnZeroRates;
  let spec = BootstrapSpec::new(&quotes, method).discounting_with(&ois);
  let (mut points, order) = first_pass(spec, None).unwrap();
  let numbered = order
    .iter()
    .map(|&index| (&quotes[index], index))
    .collect::<Vec<_>>();
  assert!(!settles(
    &mut points,
    &numbered,
    Some(&ois),
    method,
    TOLERANCE
  ));
  assert_forecast_reprices(spec, &ois);
}

fn assert_forecast_reprices(spec: BootstrapSpec<'_, f64>, ois: &DiscountCurve<f64>) {
  let quotes = spec.instruments;
  let curve = bootstrap(spec).unwrap();
  assert_eq!(curve.method(), spec.method);
  assert!(worst_miss(&curve, &quotes[..1]) < 1e-13);
  for quote in &quotes[1..] {
    let miss = forecast_miss(&curve, ois, quote).abs();
    assert!(miss < 1e-13, "{quote:?}: {miss:e}");
  }
}

/// The long swaps share their floating periods to 29.5 years, which fixes `P(29.5)/P(30)` at
/// `1 + (S(30)·A(30) − S(29.5)·A(29.5)) / D(30)`: negative here, so no forecast curve exists.
#[test]
fn a_forecast_ladder_with_no_curve_names_the_solve() {
  let ois = DiscountCurve::from_zero_rates(
    array![0.25, 1.0, 5.0, 10.0, 30.0].view(),
    array![0.0785, 0.0786, 0.0792, 0.0799, 0.0827].view(),
    InterpolationMethod::LogLinearOnDiscountFactors,
  );
  let quotes = forecast_ladder(&[0.075, 0.0709, 0.0661, 0.0705, 0.0756, 0.067]);
  let annuity = |maturity: f64| {
    (1..=(2.0 * maturity) as u32)
      .map(|i| 0.5 * ois.discount_factor(0.5 * f64::from(i)))
      .sum::<f64>()
  };
  let ratio = 1.0 + (0.067 * annuity(30.0) - 0.0756 * annuity(29.5)) / ois.discount_factor(30.0);
  assert!(ratio < -0.05, "{ratio}");
  let spec =
    BootstrapSpec::new(&quotes, InterpolationMethod::CubicSplineOnZeroRates).discounting_with(&ois);
  assert!(first_pass(spec, None).is_ok());
  match bootstrap(spec) {
    Err(QuantError::Optimizer { what, reason }) => assert!(
      what == "bootstrap" && reason.starts_with(NO_CURVE),
      "{reason}"
    ),
    other => panic!("{other:?}"),
  }
}

#[test]
fn a_small_step_across_a_kink_must_still_reprice_the_quote() {
  let mut points = [super::CurvePoint {
    time: 1.0,
    discount_factor: 1.0,
  }];
  // The right derivative suggests a tiny left step, but the left branch never reaches zero.
  let misses = |p: &[super::CurvePoint<f64>]| {
    Ok(array![
      8.0 * TOLERANCE + 64.0 * (p[0].discount_factor - 1.0).max_or_nan(0.0)
    ])
  };
  let mut miss = misses(&points).unwrap();
  assert!(!super::steps(&mut points, &mut miss, misses, false, TOLERANCE).unwrap());
  assert_eq!(miss, misses(&points).unwrap());
}

#[test]
fn a_monotone_convex_forecast_reprices_both_long_swaps() {
  let cases = [
    (
      [0.074935, 0.074820, 0.074206, 0.073439, 0.070371],
      [0.074630, 0.047973, 0.073490, 0.102488, 0.116330, 0.107383],
    ),
    (
      [0.065080, 0.065213, 0.065924, 0.066812, 0.070365],
      [0.065450, 0.059270, 0.055074, 0.045917, 0.052445, 0.058462],
    ),
  ];
  for (zeros, rates) in cases {
    let ois = DiscountCurve::from_zero_rates(
      array![0.25, 1.0, 5.0, 10.0, 30.0].view(),
      ndarray::aview1(&zeros),
      InterpolationMethod::LogLinearOnDiscountFactors,
    );
    let quotes = forecast_ladder(&rates);
    let spec =
      BootstrapSpec::new(&quotes, InterpolationMethod::MonotoneConvex).discounting_with(&ois);
    assert_forecast_reprices(spec, &ois);
  }
}

/// The two swaps after the long gap share 59 coupons. More than one pair of final
/// discounts can fit the quotes, so check the cash flows rather than a particular root.
#[test]
fn two_nearby_swaps_across_a_long_gap_reprice_in_notional() {
  let rates = [
    0.02182642965717463,
    0.06546643577256012,
    0.09184708957065102,
    0.1152093422504977,
    0.1907129584669526,
    0.19071983098637707,
  ];
  let factors = array![
    0.9892045977157023,
    0.9369507377222874,
    0.8715207949321124,
    0.7931515522738554,
    0.0013219607038578362,
    0.0011740181383252046,
  ];
  let method = InterpolationMethod::MonotoneConvex;
  let quotes = deposit_then_swaps::<f64>(&UNEVEN, &rates);
  let check = |curve: &DiscountCurve<f64>| {
    assert_eq!(curve.method(), method);
    assert!(worst_miss(curve, &quotes) < 1e-13);
    for (maturity, rate) in UNEVEN.into_iter().zip(rates) {
      let annuity = (1..=(2.0 * maturity) as usize)
        .map(|i| 0.5 * curve.discount_factor(i as f64 * 0.5))
        .sum::<f64>();
      let discount = curve.discount_factor(maturity);
      assert!(discount > 0.0);
      let miss = 1.0 - discount - rate * annuity;
      assert!(miss.abs() <= TOLERANCE, "maturity {maturity}: {miss:e}");
    }
  };
  check(&DiscountCurve::from_arrays(
    ndarray::aview1(&UNEVEN),
    factors.view(),
    method,
  ));
  check(&bootstrap(BootstrapSpec::new(&quotes, method)).unwrap());
}
