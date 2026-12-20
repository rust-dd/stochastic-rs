//! Monte Carlo of the rough and the lifted Heston models against their characteristic functions.

use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_distributions::special::norm_cdf;
use stochastic_rs_quant::pricing::fourier::RoughHeston;
use stochastic_rs_quant::pricing::fourier::RoughHestonCf;
use stochastic_rs_quant::pricing::fourier::RoughHestonParams;
use stochastic_rs_quant::traits::ModelPricer;
use stochastic_rs_stochastic::rough::LiftedHeston;
use stochastic_rs_stochastic::rough::RlHeston;
use stochastic_rs_stochastic::traits::ProcessExt;

const STRIKES: [f64; 3] = [0.9, 1.0, 1.1];
const TAU: f64 = 0.5;
const PATHS: usize = 40_000;

const P: RoughHestonParams = RoughHestonParams {
  v0: 0.04,
  kappa: 1.0,
  theta: 0.04,
  nu: 0.15,
  rho: -0.7,
  hurst: 0.1,
};

/// Each strike's mean call payoff and its standard error.
fn estimates(terminal: &[f64], deltas: [f64; 3]) -> [(f64, f64); 3] {
  let m = terminal.len() as f64;
  std::array::from_fn(|i| {
    let payoff = |s: &f64| (s - STRIKES[i]).max(0.0) - deltas[i] * (s - 1.0);
    let mean = terminal.iter().map(payoff).sum::<f64>() / m;
    let square = terminal
      .iter()
      .map(|s| (payoff(s) - mean).powi(2))
      .sum::<f64>();
    (mean, (square / (m - 1.0) / m).sqrt())
  })
}

fn assert_within_error_bars(what: &str, terminal: &[f64], model: &RoughHeston, deltas: [f64; 3]) {
  for ((mean, se), k) in estimates(terminal, deltas).into_iter().zip(STRIKES) {
    let want = model.price_call(1.0, k, 0.0, 0.0, TAU);
    let bound = 4.0 * se;
    assert!(
      (mean - want).abs() < bound,
      "{what} at {k}: {mean} ± {se} vs {want}"
    );
  }
}

/// The forward has mean one. A fixed Black delta removes its sampling noise at each strike.
#[test]
fn rl_heston_paths_price_as_the_adams_characteristic_function() {
  const POINTS: usize = 257;
  let model = RoughHeston::new(P, RoughHestonCf::Adams { steps: 100 });
  let seed = Deterministic::new(20_261_123);
  let process = RlHeston::new(
    P.hurst,
    1.0,
    P.v0,
    P.kappa,
    P.theta,
    P.nu,
    P.rho,
    0.0,
    POINTS,
    Some(TAU),
    None,
    seed,
  );
  let terminal = process.sample_map(2 * PATHS, |[s, _]| s[POINTS - 1]);
  let total_vol = (P.theta * TAU).sqrt();
  let deltas = STRIKES.map(|k| norm_cdf(-k.ln() / total_vol + 0.5 * total_vol));
  assert_within_error_bars("RlHeston", &terminal, &model, deltas);
}

/// The public simulation against the lifted characteristic function at three strikes.
/// Reference: Abi Jaber (2019), eqs. (C.3)–(C.4), DOI 10.1080/14697688.2019.1615113
#[test]
fn the_lifted_scheme_s_paths_price_as_the_lifted_characteristic_function() {
  let model = RoughHeston::new(P, RoughHestonCf::LIFTED);
  const STEPS: usize = 200;
  let process = LiftedHeston::new(
    P.hurst,
    1.0,
    P.v0,
    P.kappa,
    P.theta,
    P.nu,
    P.rho,
    0.0,
    STEPS + 1,
    Some(TAU),
    20,
    2.5,
    Deterministic::new(47),
  );
  let terminal = process.sample_map(PATHS / 2, |[s, _]| s[STEPS]);
  assert_within_error_bars("LiftedHeston", &terminal, &model, [0.0; 3]);
}
