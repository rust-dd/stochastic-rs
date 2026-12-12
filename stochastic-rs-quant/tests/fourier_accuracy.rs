//! The characteristic-function pricers against references computed outside the crate (mpmath, and
//! one Monte Carlo of the `Cgmy` process), each value written beside its cell.

use stochastic_rs_quant::OptionType;
use stochastic_rs_quant::pricing::fourier::BsmFourier;
use stochastic_rs_quant::pricing::fourier::CarrMadanPricer;
use stochastic_rs_quant::pricing::fourier::CgmyFourier;
use stochastic_rs_quant::pricing::fourier::CosEngine;
use stochastic_rs_quant::pricing::fourier::FrftCarrMadanPricer;
use stochastic_rs_quant::pricing::fourier::GilPelaezPricer;
use stochastic_rs_quant::pricing::fourier::HestonFourier;
use stochastic_rs_quant::pricing::fourier::HkdeFourier;
use stochastic_rs_quant::pricing::fourier::HkdeParams;
use stochastic_rs_quant::pricing::fourier::LewisPricer;
use stochastic_rs_quant::pricing::fourier::MertonJdFourier;
use stochastic_rs_quant::pricing::fourier::VarianceGammaFourier;
use stochastic_rs_quant::pricing::heston::HestonParams;
use stochastic_rs_quant::pricing::heston::HestonPricer;
use stochastic_rs_quant::traits::ModelPricer;

const MERTON: MertonJdFourier = MertonJdFourier {
  sigma: 0.15,
  lambda: 0.5,
  mu_j: -0.1,
  sigma_j: 0.2,
};

const VARIANCE_GAMMA: VarianceGammaFourier = VarianceGammaFourier {
  sigma: 0.12,
  theta: -0.14,
  nu: 0.2,
};

/// `ρσ ≥ κ`: the share measure's variance explodes, `E₁[∫v] = 4.0e7` at `τ = 10`.
const EXPLODING: HestonParams = HestonParams {
  v0: 0.04,
  kappa: 1.0,
  theta: 0.25,
  sigma: 3.0,
  rho: 1.0,
};

fn assert_within(name: &str, got: f64, want: f64, tolerance: f64) {
  assert!(
    (got - want).abs() < tolerance,
    "{name}: {got:e} vs {want:e}, off by {:e}",
    got - want
  );
}

/// Merton's series of Black prices at a maturity of hours, where a walk that stops on the chf's
/// envelope truncates the jump part.
#[test]
fn lewis_and_gil_pelaez_hold_a_short_dated_jump_price() {
  let (s, k, r, q, tau) = (100.0, 101.0, 0.05, 0.01, 1e-3);
  let want = 0.005_306_410_568_564_315_2;
  assert_within("blanket", MERTON.price_call(s, k, r, q, tau), want, 1e-13);
  let lewis = LewisPricer::price_call(&MERTON, s, k, r, q, tau);
  assert_within("lewis", lewis, want, 1e-13);
  let gil_pelaez = GilPelaezPricer::price_call(&MERTON, s, k, r, q, tau);
  assert_within("gil-pelaez", gil_pelaez, want, 1e-12);
}

/// Variance Gamma's gamma mixture, deep out of the money: a price of `2.4e-6` on a spot of 100.
#[test]
fn lewis_and_gil_pelaez_hold_a_deep_out_of_the_money_price() {
  let (s, k, r, q, tau) = (100.0, 150.0, 0.05, 0.01, 0.25);
  let want = 2.449_722_647_811_250_4e-6;
  assert_within(
    "blanket",
    VARIANCE_GAMMA.price_call(s, k, r, q, tau),
    want,
    1e-13,
  );
  let lewis = LewisPricer::price_call(&VARIANCE_GAMMA, s, k, r, q, tau);
  assert_within("lewis", lewis, want, 1e-13);
  let gil_pelaez = GilPelaezPricer::price_call(&VARIANCE_GAMMA, s, k, r, q, tau);
  assert_within("gil-pelaez", gil_pelaez, want, 5e-12);
}

/// Lewis's integral and `Se^{−qτ}P₁ − Ke^{−rτ}P₂` agree on the reference to 20 digits.
#[test]
fn every_pricer_holds_a_price_whose_share_measure_explodes() {
  let (s, k, r, q, tau) = (100.0, 100.0, 0.03, 0.01, 10.0);
  let want = 58.504_753_668_889_02;
  let model = HestonFourier::new(EXPLODING);
  assert_within("blanket", model.price_call(s, k, r, q, tau), want, 1e-11);
  let lewis = LewisPricer::price_call(&model, s, k, r, q, tau);
  assert_within("lewis", lewis, want, 1e-11);
  let gil_pelaez = GilPelaezPricer::price_call(&model, s, k, r, q, tau);
  assert_within("gil-pelaez", gil_pelaez, want, 1e-11);
  let closed = HestonPricer::new(EXPLODING).price_call(s, k, r, q, tau);
  assert_within("heston", closed, want, 1e-11);
}

/// `ρσ ≥ κ` at `τ = 15`, where the share measure's chf has its structure near `u = 1e-8`.
fn hkde_past_its_share_measure() -> HkdeFourier {
  HkdeFourier::new(HkdeParams {
    v0: 0.09,
    kappa: 0.2,
    theta: 0.01,
    sigma: 1.5,
    rho: 0.95,
    lambda: 1.0,
    p_up: 0.4,
    eta1: 10.0,
    eta2: 5.0,
  })
}

/// Calls at `(s, r, q, τ) = (100, 0.03, 0.01, 15)` by Lewis quadrature at 40 digits (mpmath); the
/// third strike is the forward, where `κ = 0`.
const HKDE_CALLS: [(f64, f64); 5] = [
  (100.0, 40.091_698_837_618_03),
  (80.0, 46.355_092_420_111_84),
  (134.985_880_757_600_3, 31.704_182_907_960_47),
  (60.0, 53.946_237_851_884_24),
  (250.0, 17.921_940_384_218_78),
];

/// The jumps' compensator turns the integrand's phase 0.83 radians per unit `u` beside `κ`'s 0.3,
/// and the walk hands over to the tail rule on the sum.
#[test]
fn lewis_holds_a_price_whose_compensator_turns_its_phase() {
  let model = hkde_past_its_share_measure();
  let (s, r, q, tau) = (100.0, 0.03, 0.01, 15.0);
  for (k, want) in HKDE_CALLS {
    let name = format!("k = {k}");
    assert_within(&name, model.price_call(s, k, r, q, tau), want, 1e-11);
    let lewis = LewisPricer::price_call(&model, s, k, r, q, tau);
    assert_within(&name, lewis, want, 1e-11);
  }
}

/// `P₁`'s head reads `φ(u − i)` down to `u = 1e-16`, where `e^{−iuκ}` is 1: an error of the chf
/// near `1e-8` is the same error in the price at every strike.
#[test]
fn gil_pelaez_holds_a_share_measure_with_structure_near_1e_8() {
  let model = hkde_past_its_share_measure();
  let (s, r, q, tau) = (100.0, 0.03, 0.01, 15.0);
  for (k, want) in HKDE_CALLS {
    let gil_pelaez = GilPelaezPricer::price_call(&model, s, k, r, q, tau);
    assert_within(&format!("k = {k}"), gil_pelaez, want, 2e-12);
  }
}

/// An ordinary set whose reach, 12.23, falls inside the walk's second panel, `[9, 25]`: the panel
/// ends at the reach, or its 24 radians pass the rule's test unresolved.
#[test]
fn every_pricer_holds_a_price_whose_reach_falls_inside_a_panel() {
  let p = HestonParams {
    v0: 0.194_779_246_267_201_67,
    kappa: 1.315_287_479_158_480_5,
    theta: 0.039_367_491_782_947_184,
    sigma: 0.230_791_385_737_688,
    rho: 0.694_633_511_616_932_9,
  };
  let (s, k) = (100.0, 97.704_591_549_406_44);
  let (r, q, tau) = (
    0.073_498_654_012_610_65,
    0.038_008_315_124_199_77,
    10.928_313_122_938_823,
  );
  let want = 28.909_883_340_891_092;
  let model = HestonFourier::new(p);
  let lewis = LewisPricer::price_call(&model, s, k, r, q, tau);
  assert_within("lewis", lewis, want, 1e-12);
  let gil_pelaez = GilPelaezPricer::price_call(&model, s, k, r, q, tau);
  assert_within("gil-pelaez", gil_pelaez, want, 1e-12);
  let closed = HestonPricer::new(p).price_call(s, k, r, q, tau);
  assert_within("heston", closed, want, 1e-12);
}

/// `(k, τ)` and Black–Scholes's call at `σ = 0.2`, `(s, r, q) = (100, 0.05, 0)`.
const BLACK_SCHOLES: [(f64, f64, f64); 3] = [
  (80.0, 0.1, 20.399_215_828_168_058),
  (100.0, 1.0, 10.450_583_572_185_567),
  (120.0, 5.0, 20.578_973_389_573_955),
];

/// What the trapezoid rule leaves is its image, `Se^{−2πα/η} = 6.5e-7` at the default `α` and `η`.
#[test]
fn carr_madan_is_off_by_the_trapezoid_rules_image_alone() {
  let model = BsmFourier { sigma: 0.2 };
  for (k, tau, want) in BLACK_SCHOLES {
    let got = CarrMadanPricer::default().price_call(&model, 100.0, k, 0.05, 0.0, tau);
    assert_within(&format!("k = {k}, tau = {tau}"), got, want, 1e-6);
  }
}

/// The fractional transform interpolates between its nodes, which leaves `3.7e-5` at worst here.
#[test]
fn the_fractional_transform_is_off_by_its_interpolation_alone() {
  let model = BsmFourier { sigma: 0.2 };
  for (k, tau, want) in BLACK_SCHOLES {
    let got = FrftCarrMadanPricer::default().price_call(&model, 100.0, k, 0.05, 0.0, tau);
    assert_within(&format!("k = {k}, tau = {tau}"), got, want, 5e-5);
  }
}

/// `(C, Y, K)` and the Lewis call from `(s, r, q, τ) = (100, 0.03, 0.01, 1)` at `G = 5`, `M = 10`:
/// mpmath at 40 digits, the tail beside `Y = 0` by its oscillatory quadrature.
const CGMY_CALLS: [(f64, f64, f64, f64); 36] = [
  (1.0, 0.0, 90.0, 15.193753953322101),
  (1.0, 0.0, 100.0, 8.600618860917619),
  (1.0, 0.0, 110.0, 4.019474267668862),
  (1.0, 1e-9, 90.0, 15.193753957398638),
  (1.0, 1e-9, 100.0, 8.60061886736796),
  (1.0, 1e-9, 110.0, 4.0194742750941135),
  (1.0, -1e-9, 90.0, 15.193753949245565),
  (1.0, -1e-9, 100.0, 8.600618854467276),
  (1.0, -1e-9, 110.0, 4.01947426024361),
  (1.0, 1e-7, 90.0, 15.193754360975815),
  (1.0, 1e-7, 100.0, 8.600619505951814),
  (1.0, 1e-7, 110.0, 4.019475010194042),
  (1.0, -1e-7, 90.0, 15.193753545668457),
  (1.0, -1e-7, 100.0, 8.600618215883493),
  (1.0, -1e-7, 110.0, 4.01947352514375),
  (0.3, 1.0, 90.0, 17.68433875230059),
  (0.3, 1.0, 100.0, 12.266114184107169),
  (0.3, 1.0, 110.0, 8.205493389274228),
  (0.3, 0.999999999, 90.0, 17.684338740213814),
  (0.3, 0.999999999, 100.0, 12.266114169605892),
  (0.3, 0.999999999, 110.0, 8.205493374218273),
  (0.3, 1.000000001, 90.0, 17.684338764387366),
  (0.3, 1.000000001, 100.0, 12.266114198608447),
  (0.3, 1.000000001, 110.0, 8.205493404330184),
  (0.3, 0.9999999, 90.0, 17.684337543623222),
  (0.3, 0.9999999, 100.0, 12.266112733979597),
  (0.3, 0.9999999, 110.0, 8.205491883678897),
  (0.3, 1.0000001, 90.0, 17.684339960978225),
  (0.3, 1.0000001, 100.0, 12.266115634235003),
  (0.3, 1.0000001, 110.0, 8.205494894869833),
  (0.3, 0.999, 90.0, 17.672265286149266),
  (0.3, 0.999, 100.0, 12.25162601003393),
  (0.3, 0.999, 110.0, 8.190451143884545),
  (0.3, 1.001, 90.0, 17.696438857457046),
  (0.3, 1.001, 100.0, 12.28062858710326),
  (0.3, 1.001, 110.0, 8.220563077244755),
];

fn cgmy(c: f64, y: f64) -> CgmyFourier {
  CgmyFourier {
    c,
    g: 5.0,
    m: 10.0,
    y,
  }
}

/// Through the poles of `Γ(−Y)` at 0 and 1, the neighbours meeting each limit; Lewis holds 6e-12.
#[test]
fn lewis_prices_cgmy_through_the_poles_of_its_gamma() {
  let failures = CGMY_CALLS
    .into_iter()
    .filter_map(|(c, y, k, want)| {
      let got = cgmy(c, y).price_call(100.0, k, 0.03, 0.01, 1.0);
      let held = (got - want).abs() < 1e-9;
      (!held).then(|| format!("Y = {y}, K = {k}: {got} vs {want}"))
    })
    .collect::<Vec<_>>();
  assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// COS takes its range from `c1`; at each pole and beside it its K 100 call is the table's, within
/// 1e-9 by `Y = 1` and 1e-7 by `Y = 0`, where its 2,048 terms leave 3.2e-8 of the `u⁻²` chf.
#[test]
fn cos_prices_cgmy_at_and_beside_the_poles_of_its_gamma() {
  let failures = [
    (1.0, 0.0, 8.600618860917619, 1e-7),
    (1.0, 1e-9, 8.60061886736796, 1e-7),
    (1.0, -1e-9, 8.600618854467276, 1e-7),
    (0.3, 1.0, 12.266114184107169, 1e-9),
    (0.3, 0.999999999, 12.266114169605892, 1e-9),
    (0.3, 1.000000001, 12.266114198608447, 1e-9),
  ]
  .into_iter()
  .filter_map(|(c, y, want, tolerance)| {
    let cos = CosEngine::default();
    let got = cos.price(&cgmy(c, y), 100.0, 100.0, 0.03, 0.01, 1.0, OptionType::Call);
    let held = (got - want).abs() < tolerance;
    (!held).then(|| format!("Y = {y}: {got} vs {want}"))
  })
  .collect::<Vec<_>>();
  assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// The `Cgmy` process at `Y = 1` under `S_T = F_T e^{0.164239T + X_T}`: six Monte Carlo calls at
/// K 100 (10⁵ to 10⁶ paths, 512 or 1,024 series terms), each within four of its standard errors.
#[test]
fn the_cgmy_call_at_y_one_is_its_process_monte_carlo() {
  let call = cgmy(0.3, 1.0).price_call(100.0, 100.0, 0.03, 0.01, 1.0);
  for (mean, se) in [
    (12.227519, 0.031459),
    (12.336095, 0.063172),
    (12.237473, 0.063005),
    (12.246147, 0.019986),
    (12.294597, 0.020014),
    (12.229752, 0.019963),
  ] {
    assert!((call - mean).abs() < 4.0 * se, "{call} vs {mean} ± {se}");
  }
}
