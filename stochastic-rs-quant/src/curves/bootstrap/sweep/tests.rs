//! The global solve against the first pass on the fuzz ladders with 2 to 30 bp of noise over
//! 1y–30y and out to 50y pillars: whatever the first pass builds, it builds and reprices.

use super::super::bootstrap;
use super::super::ladders::GLOBAL;
use super::super::ladders::Lcg;
use super::super::ladders::first_pass_builds;
use super::super::ladders::implied;
use super::super::ladders::ladder;
use super::settles;
use crate::calendar::Frequency;
use crate::curves::bootstrap::BootstrapSpec;
use crate::curves::discount_curve::DiscountCurve;
use crate::curves::types::BootstrapInstrument;
use crate::curves::types::CurvePoint;
use crate::curves::types::InterpolationMethod;
use crate::traits::RealExt;

#[test]
fn the_global_solve_builds_and_reprices_every_ladder_the_first_pass_builds() {
  let mut failures = Vec::new();
  for method in GLOBAL {
    let mut rng = Lcg(7);
    for case in 0..1800 {
      let ladder = ladder(&mut rng, case);
      if ladder.uneven || ladder.noise >= 0.01 {
        continue;
      }
      let quotes = ladder.quotes;
      let spec = BootstrapSpec::new(&quotes, method);
      if !first_pass_builds(spec) {
        continue;
      }
      match bootstrap(spec) {
        Ok(curve) => {
          for quote in &quotes {
            let (implied, rate) = implied(&curve, quote);
            let miss = (implied - rate).abs();
            if miss.is_nan() || miss >= 1e-13 {
              failures.push(format!(
                "{method:?} case {case}: {quote:?} implies {implied:e}"
              ));
            }
          }
        }
        Err(error) => failures.push(format!("{method:?} case {case}: {error}")),
      }
    }
  }
  assert!(
    failures.is_empty(),
    "{} failures: {:#?}",
    failures.len(),
    &failures[..failures.len().min(8)]
  );
}

/// 50y quarterly and 20y monthly ladders: 200 and 240 coupons a residual, the most rounding a
/// re-solve carries.
#[test]
fn long_quarterly_and_monthly_ladders_settle_and_reprice() {
  let mut rng = Lcg(11);
  for method in GLOBAL {
    for (frequency, maturities) in [
      (
        Frequency::Quarterly,
        vec![1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
      ),
      (
        Frequency::Monthly,
        vec![1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0],
      ),
    ] {
      for _ in 0..4 {
        let mut rate = 0.08 * rng.uniform();
        let mut quotes = vec![BootstrapInstrument::Deposit {
          maturity: 0.25,
          rate,
        }];
        for &maturity in &maturities {
          rate += 0.003 * (rng.uniform() - 0.5) * 2.0;
          quotes.push(BootstrapInstrument::Swap {
            maturity,
            rate,
            frequency,
          });
        }
        let curve = bootstrap(BootstrapSpec::new(&quotes, method)).unwrap();
        for quote in &quotes {
          let (implied, rate) = implied(&curve, quote);
          assert!(
            (implied - rate).abs() < 1e-13,
            "{method:?} {quote:?}: {implied:e}"
          );
        }
      }
    }
  }
}

/// The same rule in `f32`, where the node solve and the sweep stop at `f32`'s own epsilon.
#[test]
fn an_f32_ladder_settles_wherever_its_first_pass_builds() {
  let mut worst = 0.0_f32;
  let mut built = 0;
  for method in GLOBAL {
    let mut rng = Lcg(7);
    for case in 0..240 {
      let ladder = ladder(&mut rng, case);
      if ladder.uneven || ladder.noise >= 0.01 {
        continue;
      }
      let quotes = ladder
        .quotes
        .iter()
        .map(|quote| match *quote {
          BootstrapInstrument::Deposit { maturity, rate } => BootstrapInstrument::Deposit {
            maturity: maturity as f32,
            rate: rate as f32,
          },
          BootstrapInstrument::Swap {
            maturity,
            rate,
            frequency,
          } => BootstrapInstrument::Swap {
            maturity: maturity as f32,
            rate: rate as f32,
            frequency,
          },
          _ => unreachable!("the fuzz ladders hold deposits and swaps"),
        })
        .collect::<Vec<_>>();
      let spec = BootstrapSpec::new(&quotes, method);
      if !first_pass_builds(spec) {
        continue;
      }
      let curve = bootstrap(spec).unwrap_or_else(|e| panic!("{method:?} case {case}: {e}"));
      built += 1;
      for quote in &quotes {
        let (implied, rate) = match *quote {
          BootstrapInstrument::Deposit { maturity, rate } => (
            (1.0 / curve.discount_factor(maturity) - 1.0) / maturity,
            rate,
          ),
          BootstrapInstrument::Swap {
            maturity,
            rate,
            frequency,
          } => (curve.par_rate(maturity, frequency), rate),
          _ => unreachable!("the fuzz ladders hold deposits and swaps"),
        };
        worst = worst.max_or_nan((implied - rate).abs());
      }
    }
  }
  println!("f32: {built} curves, worst miss {worst:e}");
  assert!(worst < 1e-6, "{worst:e}");
}

/// A large discount scales the last bit of the floating leg above the PV limit.
/// The nearest forecast pillar cannot move any closer.
#[test]
fn a_stationary_sweep_with_a_large_residual_hands_over_to_newton() {
  let method = InterpolationMethod::MonotoneConvex;
  let discount = DiscountCurve::new(vec![CurvePoint::new(1.0, 4096.0)], method);
  let swap = BootstrapInstrument::swap_on_times(0.1, vec![1.0], vec![1.0]);
  let mut points = [CurvePoint::new(1.0, 1.0 / 1.1)];
  let tolerance = 1024.0 * f64::EPSILON;
  assert!(!settles(
    &mut points,
    &[(&swap, 0)],
    Some(&discount),
    method,
    tolerance
  ));
}
