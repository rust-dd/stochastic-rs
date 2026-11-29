//! The global solve on the pillars `0.5, 1, 1.5, 2, 29.5, 30`, where Gauss–Seidel sweeps
//! oscillate: every ladder that has a curve builds, and one that has none names the solve.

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

/// `2^10·ε`, the move of a node that ends either solve.
const TOLERANCE: f64 = 1024.0 * f64::EPSILON;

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
/// 1,800 bp there, and the sweeps settle on 5 (cubic) and 32 (monotone convex).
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
  let swaps = [
    (1.0, 0.0724),
    (1.5, 0.0722),
    (2.0, 0.0714),
    (29.5, 0.0717),
    (30.0, 0.0727),
  ];
  let deposit = BootstrapInstrument::Deposit {
    maturity: 0.5,
    rate: 0.0735,
  };
  let quotes = std::iter::once(deposit)
    .chain(swaps.map(|(maturity, rate)| BootstrapInstrument::Swap {
      maturity,
      rate,
      frequency: Frequency::SemiAnnual,
    }))
    .collect::<Vec<_>>();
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
