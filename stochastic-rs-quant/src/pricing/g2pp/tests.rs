//! Reference prices integrate the two OU kernels at 60 digits and condition on rotated
//! independent normals under the expiry-forward measure (Brigo & Mercurio, §4.2).

use super::*;
use InterestRateOptionKind::{Cap, Floor};
use SwaptionDirection::{Payer, Receiver};

const TIMES: [f64; 5] = [1.5, 2.0, 2.9, 3.8, 5.0];
const ACCRUALS: [f64; 5] = [0.25, 0.5, 0.875, 0.91, 1.15];

fn pricer(phi: f64) -> G2ppPricer {
  G2ppPricer::new(G2ppParams::new(0.1, 0.3, 0.01, 0.015, -0.65, phi))
}

fn close(got: f64, expected: f64) {
  assert!((got - expected).abs() < 2e-14, "{got} vs {expected}");
}

#[test]
fn irregular_swaptions_match_independent_quadrature_on_both_sides_of_zero() {
  for (shift, strike, payer, receiver) in [
    (0.025, 0.027, 0.007713226717555943, 0.013065874208829762),
    (-0.008, -0.01, 0.014293367944912804, 0.008269425456128076),
  ] {
    let model = pricer(shift);
    for (direction, expected) in [(Payer, payer), (Receiver, receiver)] {
      close(
        model.price_swaption(direction, strike, 1.25, &TIMES, &ACCRUALS),
        expected,
      );
    }
  }
}

#[test]
fn the_first_caplet_can_reset_today() {
  let model = pricer(0.025);
  let times = [0.25, 0.75, 1.0, 1.8, 3.0];
  let accruals = [0.25, 0.5, 0.25, 0.8, 1.2];
  let price = |side, n| model.price_cap_floor(side, 0.02, 0.0, &times[..n], &accruals[..n]);
  close(price(Cap, 1), 0.0012613418568664133);
  assert_eq!(price(Floor, 1), 0.0);
  close(price(Cap, 5), 0.01900592057335405);
  close(price(Floor, 5), 0.004285607924883372);
}

#[test]
fn a_negative_rate_cap_and_floor_use_the_given_accruals() {
  let model = pricer(-0.008);
  let times = [0.375, 0.875, 1.75, 2.4];
  let accruals = [0.245, 0.49, 0.9, 0.625];
  let price = |side| model.price_cap_floor(side, -0.01, 0.125, &times, &accruals);
  close(price(Cap), 0.00987783789662351);
  close(price(Floor), 0.005561271311049296);
  assert_eq!(
    model.price_cap_floor(Floor, -2.0, 0.0, &[0.5, 1.5], &[0.5, 1.0]),
    0.0
  );
}

#[test]
fn zero_speed_and_perfect_driver_correlation_match_the_forward_measure() {
  for (a, b, rho, phi, strike, expected) in [
    (0.0, 3.0, -0.75, 0.035, 0.02, 0.0525798656207161),
    (3.0, 0.0, -0.75, 0.035, 0.02, 0.054949304791682245),
    (0.1, 0.3, -1.0, 0.025, 0.027, 0.00003281279382352526),
  ] {
    let model = G2ppPricer::new(G2ppParams::new(a, b, 0.01, 0.015, rho, phi));
    close(
      model.price_swaption(Payer, strike, 1.25, &TIMES, &ACCRUALS),
      expected,
    );
  }
}

#[test]
fn equal_speeds_include_exact_and_near_cancellation() {
  let params = G2ppParams::new(0.1, 0.1, 0.01, 0.01, -1.0, 0.0);
  let model = G2ppPricer::new(params);
  let price = |pricer: G2ppPricer, strike| {
    pricer.price_swaption(
      Payer,
      strike,
      2.0,
      &[2.5, 3.0, 4.0, 6.0],
      &[0.5, 0.5, 1.0, 2.0],
    )
  };
  assert_eq!(price(model, 0.0), 0.0);
  assert_eq!(model.zero_coupon_price(6.0), 1.0);
  let mut almost = model.params();
  almost.rho = -0.999999999999;
  close(price(model.with_params(almost), 0.0), 2.388053393291355e-8);
  let x = G2ppPricer::new(G2ppParams::new(0.1, 0.6, 0.02, 0.0, -0.4, 0.02));
  let y = G2ppPricer::new(G2ppParams::new(0.6, 0.1, 0.0, 0.02, 0.75, 0.02));
  let both = G2ppPricer::new(G2ppParams::new(0.1, 0.1, 0.01, 0.01, 1.0, 0.02));
  assert!(price(x, 0.025) > 0.0);
  close(price(x, 0.025), price(y, 0.025));
  close(price(x, 0.025), price(both, 0.025));
}

#[test]
fn swap_and_cap_floor_parities_share_the_same_bonds() {
  let model = pricer(0.025);
  let annuity = TIMES
    .iter()
    .zip(ACCRUALS)
    .map(|(&t, a)| a * model.zero_coupon_price(t))
    .sum::<f64>();
  for strike in [-2.0, -0.01, 0.0, 0.025, 0.1] {
    for start in [0.0, 1.25] {
      let swap = model.zero_coupon_price(start) - model.zero_coupon_price(5.0) - strike * annuity;
      let swaption = |d| model.price_swaption(d, strike, start, &TIMES, &ACCRUALS);
      let cap_floor = |kind| model.price_cap_floor(kind, strike, start, &TIMES, &ACCRUALS);
      close(swaption(Payer) - swaption(Receiver), swap);
      close(cap_floor(Cap) - cap_floor(Floor), swap);
      if start == 0.0 {
        close(swaption(Payer), swap.max(0.0));
      }
    }
  }
}

#[test]
fn invalid_queries_return_nan() {
  let model = pricer(0.025);
  for (strike, start, times, accruals) in [
    (0.02, 1.0, &[][..], &[][..]),
    (0.02, 1.0, &[2.0], &[]),
    (0.02, 1.0, &[2.0, 2.0], &[1.0, 1.0]),
    (0.02, 1.0, &[1.0], &[0.5]),
    (0.02, 1.0, &[2.0], &[0.0]),
    (0.02, 1.0, &[2.0], &[f64::NAN]),
    (0.02, -0.1, &[2.0], &[1.0]),
    (0.02, f64::NAN, &[2.0], &[1.0]),
    (0.02, 1.0, &[f64::INFINITY], &[1.0]),
    (f64::NAN, 1.0, &[2.0], &[1.0]),
  ] {
    assert!(
      model
        .price_swaption(Payer, strike, start, times, accruals)
        .is_nan()
    );
    assert!(
      model
        .price_cap_floor(Cap, strike, start, times, accruals)
        .is_nan()
    );
  }
  for t in [-1.0, f64::NAN, f64::INFINITY] {
    assert!(model.zero_coupon_price(t).is_nan());
  }
}

#[test]
#[should_panic(expected = "rho")]
fn a_replacement_checks_the_correlation_again() {
  let model = pricer(0.025);
  let mut params = model.params();
  params.rho = f64::NAN;
  let _ = model.with_params(params);
}

#[test]
fn nearly_identical_factor_loadings_retain_the_residual_variance() {
  for (speed, rho, payer, cap) in [
    (0.1, -1.0, 0.004105074368211928, 0.007292172224974125),
    (0.1, 1.0, 0.024999953030201076, 0.04105993816954554),
    (1.5, -1.0, 0.000005167083354909756, 0.000817118726709615),
    (1.5, 1.0, 0.001729286490025716, 0.009147652009280134),
  ] {
    let model = G2ppPricer::new(G2ppParams::new(
      speed,
      speed + 1e-8,
      0.01,
      0.015,
      rho,
      0.025,
    ));
    close(
      model.price_swaption(Payer, 0.027, 1.25, &TIMES, &ACCRUALS),
      payer,
    );
    close(
      model.price_cap_floor(Cap, 0.027, 1.25, &TIMES, &ACCRUALS),
      cap,
    );
  }
  let offset = G2ppPricer::new(G2ppParams::new(0.1, 0.1 + 1e-8, 0.01, 0.01, -1.0, 0.0));
  close(
    offset.price_cap_floor(Cap, 0.0, 1.25, &TIMES, &ACCRUALS),
    3.8001495695708564e-10,
  );
}

#[test]
fn a_long_negative_strike_swaption_is_invariant_to_factor_order() {
  let times = std::array::from_fn::<_, 40, _>(|i| 15.5 + 0.5 * i as f64);
  let price =
    |params| G2ppPricer::new(params).price_swaption(Payer, -0.05, 15.0, &times, &[0.5; 40]);
  let xy = price(G2ppParams::new(0.005, 3.0, 0.01, 0.015, 0.8, 0.03));
  let yx = price(G2ppParams::new(3.0, 0.005, 0.015, 0.01, 0.8, 0.03));
  assert!(xy > 0.0);
  close(xy, yx);
}
