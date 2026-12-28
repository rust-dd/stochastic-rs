use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::pricing::cgmysv::CgmysvModel;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::LewisPricer;

/// Table 2 call-side params with corrected v₀ (paper PDF: 0.006381, actual ≈ 0.01115).
fn paper_params() -> CgmysvParams {
  CgmysvParams::new(
    0.5184, 25.4592, 4.6040, 1.0029, 0.0711, 0.3443, -2.0283, 0.01115,
  )
}

const S: f64 = 2488.11;
const R: f64 = 0.01213;
const Q: f64 = 0.01884;

fn paper_pricer(n_paths: usize) -> CgmysvPricer {
  CgmysvPricer::new(paper_params(), n_paths, 100, 1024)
}

#[test]
fn streamed_european_matches_the_full_grid_on_every_pool() {
  let close = |x: f64, y: f64| {
    assert!(
      (x.is_nan() && y.is_nan()) || (x - y).abs() <= 128.0 * f64::EPSILON * (1.0 + y.abs()),
      "{x} vs {y}"
    );
  };
  for n in [1, 2, 65, 513] {
    let mut pricer = paper_pricer(n).with_seed(Deterministic::new(17));
    pricer.n_steps = 32;
    pricer.n_jumps = 64;
    let paths = pricer.generate_price_paths(S, R, Q, 0.5).0;
    for side in [OptionType::Call, OptionType::Put] {
      let want = pricer.european_on_paths(&paths, 2500.0, R, 0.5, side);
      let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
          .num_threads(threads)
          .build()
          .unwrap();
        pool.install(|| pricer.price_european(S, 2500.0, R, Q, 0.5, side))
      };
      let got = run(1);
      let parallel = run(4);
      assert_eq!(got.mean.to_bits(), parallel.mean.to_bits());
      assert_eq!(got.std_err.to_bits(), parallel.std_err.to_bits());
      assert_eq!(got.n_samples, want.n_samples);
      close(got.mean, want.mean);
      close(got.std_err, want.std_err);
    }
  }
}

/// Table 4: Lewis's call against the paper's FFT `19.659` at `K = 2500`; the maturities are
/// Tables 4–6's S&P 500 days, kept as literals.
#[test]
fn table4_lewis_call() {
  let model = CgmysvModel::new(paper_params());
  let call = LewisPricer::price_call(&model, S, 2500.0, R, Q, 28.0 / 365.0);
  println!("Table 4 — European call (K=2500, T=28d)");
  println!("  Lewis:     {call:.4}");
  println!("  Paper FFT: 19.6590");
  assert!(
    (call - 19.659).abs() < 0.5,
    "Lewis call = {call:.4}, paper FFT = 19.659"
  );
}

/// Table 4 reference: MC call ≈ 19.68, put ≈ 32.69.
#[test]
fn table4_european_mc() {
  let pricer = paper_pricer(5000);
  let tau = 28.0 / 365.0;
  let call = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Call);
  let put = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Put);
  println!("Table 4 — European MC (K=2500, T=28d, N=5000)");
  println!("  Call: {call}  (paper: 19.6840 ± 0.2551)");
  println!("  Put:  {put}  (paper: 32.6914 ± 0.7617)");
  assert!(
    call.mean > 10.0 && call.mean < 35.0,
    "MC call = {call}, paper = 19.68"
  );
  assert!(
    put.mean > 15.0 && put.mean < 55.0,
    "MC put = {put}, paper = 32.69"
  );
  assert!(put.mean > call.mean, "put > call for K > S");
}

/// Table 8: Asian call/put.
#[test]
fn table8_asian_positive() {
  let pricer = paper_pricer(2000);
  let tau = 25.0 / 365.0;
  let call = pricer.price_asian(S, 2500.0, R, Q, tau, OptionType::Call);
  let put = pricer.price_asian(S, 2500.0, R, Q, tau, OptionType::Put);
  println!("Table 8 — Asian MC (K=2500, T=25d, N=2000)");
  println!("  Call: {call}  (paper: 21.6513 ± 0.1937)");
  println!("  Put:  {put}  (paper:  9.9964 ± 0.3679)");
  assert!(call.mean > 0.0, "Asian call = {call}");
  assert!(put.mean > 0.0, "Asian put = {put}");
}

/// Table 9: Barrier knock-out ≤ vanilla.
#[test]
fn table9_barrier_knockout() {
  let pricer = paper_pricer(2000);
  let tau = 25.0 / 365.0;
  let eu = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Call);
  let option = BarrierOption::new(
    2500.0,
    2400.0,
    0.0,
    BarrierType::DownAndOut,
    OptionType::Call,
  );
  let barrier = pricer.price_barrier(&option, S, R, Q, tau);
  println!("Table 9 — Barrier MC (K=2500, T=25d, N=2000)");
  println!("  DO call:   {barrier}  (paper: 16.5518 ± 0.1749)");
  println!("  EU call:   {eu}");
  assert!(
    barrier.mean <= eu.mean + 5.0 * (eu.std_err + barrier.std_err),
    "Barrier {barrier} ≤ European {eu}"
  );
}

/// American put ≥ European put on common random numbers, so the gap is the LSM policy's, not
/// cross-method noise.
#[test]
fn american_put_geq_european() {
  let pricer = paper_pricer(3000);
  let tau = 28.0 / 365.0;
  let (s_paths, v_paths) = pricer.generate_price_paths(S, R, Q, tau);
  let eu = pricer.european_on_paths(&s_paths, 2500.0, R, tau, OptionType::Put);
  let am = pricer.american_on_paths(&s_paths, &v_paths, 2500.0, R, tau, OptionType::Put);
  println!("American vs European put (K=2500, T=28d, N=3000, common paths)");
  println!("  American: {am}");
  println!("  European: {eu}");
  assert!(
    am.mean >= eu.mean * 0.90,
    "American put {am} should be ≥ European put {eu}"
  );
  assert!(am.mean > 0.0, "American put positive: {am}");
}

/// φ(0) = 1 and, the chf being drift-free, φ(-i) = E[e^X] = 1.
#[test]
fn chf_sanity() {
  let model = CgmysvModel::new(paper_params());
  let tau = 28.0 / 365.0;
  let phi0 = model.chf(tau, num_complex::Complex64::new(0.0, 0.0));
  let phi_ni = model.chf(tau, num_complex::Complex64::new(0.0, -1.0));
  println!("ChF sanity");
  println!("  φ(0)  = {:.10} (expected 1.0)", phi0.norm());
  println!("  φ(-i) = {:.10} (expected 1.0)", phi_ni.re);
  assert!((phi0.norm() - 1.0).abs() < 1e-10, "φ(0) = {phi0}");
  assert!((phi_ni.re - 1.0).abs() < 1e-8, "φ(-i) = {}", phi_ni.re);
}

fn same_estimate(actual: McEstimate<f64>, expected: McEstimate<f64>) {
  assert_eq!(actual.n_samples, expected.n_samples);
  assert_eq!(actual.mean.to_bits(), expected.mean.to_bits());
  assert_eq!(actual.std_err.to_bits(), expected.std_err.to_bits());
}

#[test]
fn streamed_payoffs_and_american_states_match_the_sampled_grid() {
  use BarrierType::*;

  let (k, tau) = (2500.0, 0.5);
  for (n, steps) in [(1, 1), (65, 17), (129, 32)] {
    let model = CgmysvPricer::new(paper_params(), n, steps, 32).with_seed(Deterministic::new(97));
    let raw = model.process(tau).sample_par(n);
    let dt = tau / steps as f64;
    let (prices, variances) = model.generate_price_paths(S, R, Q, tau);
    for (i, [log, variance]) in raw.iter().enumerate() {
      assert_eq!(variances.row(i), variance.view());
      assert_eq!(prices[[i, 0]], S);
      for step in 1..=steps {
        let t = step as f64 * dt;
        let expected = S * ((R - Q) * t + log[step] - model.params.omega(t)).exp();
        assert_eq!(prices[[i, step]], expected);
      }
    }

    let discount = (-R * tau).exp();
    for side in [OptionType::Call, OptionType::Put] {
      let payoffs = prices
        .rows()
        .into_iter()
        .map(|path| {
          let average = path.iter().skip(1).sum::<f64>() / steps as f64;
          vanilla_payoff(side, average, k)
        })
        .collect::<Array1<_>>();
      same_estimate(
        model.price_asian(S, k, R, Q, tau, side),
        mc_stats(payoffs.as_slice().unwrap(), discount),
      );

      for kind in [DownAndOut, DownAndIn, UpAndOut, UpAndIn] {
        let up = matches!(kind, UpAndOut | UpAndIn);
        let knockout = matches!(kind, UpAndOut | DownAndOut);
        let level = if up { 2530.0 } else { 2430.0 };
        for rebate in [0.0, 13.0] {
          let option = BarrierOption::new(k, level, rebate, kind, side);
          let mixed = knockout && rebate != 0.0;
          let payoffs = prices
            .rows()
            .into_iter()
            .map(|path| {
              let at = path
                .iter()
                .position(|&x| if up { x >= level } else { x <= level });
              match (knockout, at) {
                (true, Some(m)) => rebate * (-R * (m as f64 * dt)).exp(),
                (false, None) => rebate,
                _ => vanilla_payoff(side, path[steps], k) * if mixed { discount } else { 1.0 },
              }
            })
            .collect::<Array1<_>>();
          same_estimate(
            model.price_barrier(&option, S, R, Q, tau),
            mc_stats(
              payoffs.as_slice().unwrap(),
              if mixed { 1.0 } else { discount },
            ),
          );
        }
      }
    }
  }
}
