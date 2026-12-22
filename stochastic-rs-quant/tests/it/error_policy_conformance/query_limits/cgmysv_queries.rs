//! CGMYSV pricing at expiry, at a barrier and outside the query domain.

use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_quant::OptionType;
use stochastic_rs_quant::pricing::barrier::BarrierType;
use stochastic_rs_quant::pricing::cgmysv::CgmysvParams;
use stochastic_rs_quant::pricing::cgmysv::CgmysvPricer;
use stochastic_rs_quant::pricing::exotic::BarrierOption;
use stochastic_rs_stochastic::mc::McEstimate;

const K: f64 = 100.0;
const R: f64 = 0.05;
const Q: f64 = 0.02;
const TAU: f64 = 1.0;
const TYPES: [OptionType; 2] = [OptionType::Call, OptionType::Put];

fn cgmysv() -> CgmysvPricer<Deterministic> {
  CgmysvPricer::new(
    CgmysvParams::new(
      0.5184, 25.4592, 4.6040, 1.0029, 0.0711, 0.3443, -2.0283, 0.01115,
    ),
    16,
    8,
    16,
  )
  .with_seed(Deterministic::new(7))
}

/// §14: a `0.0` is never a sentinel, so an off-domain query is a NaN estimate from no path.
#[test]
fn the_cgmysv_entry_points_are_nan_for_a_query_off_their_domain() {
  let (nan, inf) = (f64::NAN, f64::INFINITY);
  let model = cgmysv();
  let mut priced = Vec::new();
  for (s, k, r, tau) in [
    (nan, K, R, TAU),
    (110.0, nan, R, TAU),
    (110.0, K, nan, TAU),
    (0.0, K, R, TAU),
    (-5.0, K, R, TAU),
    (110.0, 0.0, R, TAU),
    (110.0, -5.0, R, TAU),
    (110.0, K, R, inf),
    (110.0, nan, R, 0.0),
    (inf, K, R, TAU),
    (110.0, inf, R, TAU),
    (110.0, K, inf, TAU),
    (110.0, K, -inf, TAU),
  ] {
    for leg in TYPES {
      let barrier =
        |h, kind| model.price_barrier(&BarrierOption::new(k, h, 0.0, kind, leg), s, r, Q, tau);
      let estimates: [(&str, McEstimate<f64>); 5] = [
        ("European", model.price_european(s, k, r, Q, tau, leg)),
        ("American", model.price_american(s, k, r, Q, tau, leg)),
        ("Asian", model.price_asian(s, k, r, Q, tau, leg)),
        ("up-and-out", barrier(120.0, BarrierType::UpAndOut)),
        ("down-and-in", barrier(105.0, BarrierType::DownAndIn)),
      ];
      for (what, estimate) in estimates {
        if !(estimate.mean.is_nan() && estimate.std_err.is_nan() && estimate.n_samples == 0) {
          priced.push(format!(
            "{what} {leg:?} at ({s}, {k}, {r}, {tau}): {estimate}"
          ));
        }
      }
    }
  }
  assert!(priced.is_empty(), "{priced:#?}");
  for (h, rebate) in [(nan, 0.0), (120.0, nan)] {
    let option = BarrierOption::new(K, h, rebate, BarrierType::UpAndOut, TYPES[0]);
    let barrier = model.price_barrier(&option, 110.0, R, Q, TAU);
    assert!(barrier.mean.is_nan() && barrier.n_samples == 0, "{barrier}");
  }
}

#[test]
fn cgmysv_monitors_the_spot_and_settles_expiry_without_paths() {
  use BarrierType::*;
  let model = cgmysv();
  let vanilla = model.price_european(110.0, K, R, Q, TAU, OptionType::Call);
  for (out, inside) in [(UpAndOut, UpAndIn), (DownAndOut, DownAndIn)] {
    let price = |kind, tau| {
      let option = BarrierOption::new(K, 110.0, 3.0, kind, OptionType::Call);
      model.price_barrier(&option, 110.0, R, Q, tau)
    };
    let knocked_out = price(out, TAU);
    assert_eq!((knocked_out.mean, knocked_out.n_samples), (3.0, 0));
    let knocked_in = price(inside, TAU);
    assert_eq!(knocked_in.mean, vanilla.mean);
    assert_eq!(knocked_in.std_err, vanilla.std_err);
    for (kind, payoff) in [(out, 3.0), (inside, 10.0)] {
      let expired = price(kind, 0.0);
      assert_eq!(
        (expired.mean, expired.std_err, expired.n_samples),
        (payoff, 0.0, 0)
      );
    }
  }
}

#[test]
fn cgmysv_discounting_distinguishes_the_first_hit_from_a_missed_knock_in() {
  // A zero clock leaves S(t) = 100 exp(0.1t). On the quarterly grid it crosses 104 at t = 0.5.
  let params = CgmysvParams::new(0.8, 3.0, 4.0, 1.5, 0.0, 0.3, -2.0, 0.0);
  let model = cgmysv()
    .with_params(params)
    .with_n_paths(4)
    .with_n_steps(4)
    .with_n_jumps(0);
  assert_eq!(
    (model.n_paths(), model.n_steps(), model.n_jumps()),
    (4, 4, 0)
  );
  for (kind, h, paid_at) in [
    (BarrierType::UpAndOut, 104.0, 0.5_f64),
    (BarrierType::UpAndIn, 120.0, 1.0),
  ] {
    let option = BarrierOption::new(K, h, 3.0, kind, OptionType::Call);
    let price = model.price_barrier(&option, K, 0.12, Q, TAU);
    assert!((price.mean - 3.0 * (-0.12 * paid_at).exp()).abs() < 1e-14);
    assert_eq!((price.std_err, price.n_samples), (0.0, 4));
  }
  let out = BarrierOption::new(K, 101.0, 3.0, BarrierType::UpAndOut, OptionType::Call);
  let first = model.price_barrier(&out, K, 1000.0, 999.9, TAU);
  assert_eq!(first.mean, 3.0 * (-250.0_f64).exp());
  assert_eq!(first.std_err, 0.0);
}

#[test]
fn an_undefined_clock_cannot_turn_into_a_rebate() {
  let params = cgmysv().params().clone().with_lambda_plus(0.5);
  let model = cgmysv().with_params(params);
  for kind in [BarrierType::UpAndIn, BarrierType::UpAndOut] {
    let option = BarrierOption::new(K, 120.0, 3.0, kind, OptionType::Call);
    let price = model.price_barrier(&option, K, 0.12, Q, TAU);
    assert!(price.mean.is_nan() && price.std_err.is_nan());
  }
  let out = BarrierOption::new(K, K, 3.0, BarrierType::UpAndOut, OptionType::Call);
  let settled = model.price_barrier(&out, K, 0.12, Q, TAU);
  assert_eq!((settled.mean, settled.n_samples), (3.0, 0));
}

#[test]
#[should_panic(expected = "n_paths must satisfy")]
fn cgmysv_rejects_an_empty_path_set_on_update() {
  let _ = cgmysv().with_n_paths(0);
}

#[test]
#[should_panic(expected = "n_steps must satisfy")]
fn cgmysv_rejects_an_empty_time_grid_on_update() {
  let _ = cgmysv().with_n_steps(0);
}

#[test]
#[should_panic(expected = "n_jumps must satisfy")]
fn cgmysv_needs_room_for_the_initial_arrival() {
  let _ = cgmysv().with_n_jumps(usize::MAX);
}
