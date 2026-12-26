use num_complex::Complex64;

use super::SvjParams;
use super::loss::bates_call_price;
use super::loss::bates_cf;
use crate::pricing::fourier::BatesFourier;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::heston::HestonParams;
use crate::pricing::heston::HestonPricer;
use crate::traits::ModelPricer;

#[test]
fn zero_jump_svj_matches_heston_at_short_maturity() {
  let params = SvjParams {
    v0: 0.04,
    kappa: 1.5,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.7,
    lambda: 0.0,
    mu_j: 0.0,
    sigma_j: 0.1,
  };
  for (k, tau) in [(95.0, 0.01), (100.0, 0.005), (105.0, 0.01)] {
    let svj = bates_call_price(&params, 100.0, k, 0.05, 0.0, tau);
    let heston = HestonPricer::new(HestonParams {
      v0: params.v0,
      kappa: params.kappa,
      theta: params.theta,
      sigma: params.sigma,
      rho: params.rho,
    })
    .price_call(100.0, k, 0.05, 0.0, tau);

    assert!(
      (svj - heston).abs() < 2e-3,
      "K={k}, τ={tau}: zero-jump SVJ={svj}, Heston={heston}"
    );
  }
}

const BATES: SvjParams = SvjParams {
  v0: 0.04,
  kappa: 20.0,
  theta: 0.3,
  sigma: 0.01,
  rho: -0.7,
  lambda: 0.45,
  mu_j: -0.08,
  sigma_j: 0.16,
};

fn check_cf(p: SvjParams, t: f64, u: Complex64, want: Complex64) {
  let fit = bates_cf(&p, 1.0, 0.0, 0.0, t, u);
  let model = BatesFourier::new(p).chf(t, u);
  for got in [fit, model] {
    assert!(
      (got - want).norm() < 5e-14,
      "{p:?}, t={t}, u={u}: {got} vs {want}"
    );
  }
}

/// Heston's hyperbolic form plus compensated lognormal jumps, mpmath at 100 digits.
/// Reference: Cui et al. (2017), eqs. (14)–(16), DOI 10.1016/j.ejor.2017.05.018
#[test]
fn the_bates_exponent_keeps_small_volatility_of_variance_on_both_contours() {
  for (sigma, shift, re, im) in [
    (
      0.01,
      0.0,
      0.474_643_433_888_644_1,
      -0.245_750_868_172_954_72,
    ),
    (
      0.01,
      -1.0,
      0.476_368_148_076_028_2,
      0.248_656_479_050_529_68,
    ),
    (1e-8, 0.0, 0.474_675_056_365_281_6, -0.245_927_519_998_863),
    (
      1e-8,
      -1.0,
      0.476_200_153_064_453_24,
      0.248_503_159_687_382_43,
    ),
  ] {
    let p = SvjParams { sigma, ..BATES };
    check_cf(p, 2.4, Complex64::new(1.3, shift), Complex64::new(re, im));
  }
}

/// The same hyperbolic reference with carry on the shifted contour.
#[test]
fn the_calibration_exponent_includes_the_forward_once() {
  let p = SvjParams {
    kappa: 2.0,
    theta: 0.04,
    sigma: 0.3,
    rho: -0.9,
    lambda: 0.3,
    mu_j: -0.05,
    sigma_j: 0.15,
    ..BATES
  };
  let got = bates_cf(&p, 100.0, 0.05, 0.01, 5.0, Complex64::new(0.75, -1.0));
  let want = Complex64::new(-98.916_157_319_560_81, -60.063_026_315_827_32);
  assert!((got - want).norm() < 5e-14 * want.norm(), "{got}");
}

#[test]
fn both_bates_contours_are_normalized_even_when_the_share_drift_changes_sign() {
  for kappa in [0.1, 0.2, 0.3] {
    let p = SvjParams {
      kappa,
      sigma: 0.4,
      rho: 0.5,
      ..BATES
    };
    for t in [0.0, 1.0, 10_000.0] {
      for u in [Complex64::ZERO, -Complex64::i()] {
        check_cf(p, t, u, Complex64::ONE);
      }
    }
  }
}

/// The terms in the denominator are comparable near −i and their squares underflow at t = 155.
/// The hyperbolic reference uses 800 digits for the subnormal denominator at t = 250.
#[test]
fn the_share_contour_resolves_the_transition_near_its_origin() {
  let p = SvjParams {
    kappa: 0.6,
    theta: 0.04,
    sigma: 4.0,
    rho: 0.9,
    ..BATES
  };
  let want = Complex64::new(0.999_607_513_282_837_3, 0.002_735_163_073_599_541);
  check_cf(p, 15.0, Complex64::new(1e-20, -1.0), want);
  let want = Complex64::new(0.974_315_583_958_546_4, 0.004_888_426_130_408_34);
  check_cf(p, 155.0, Complex64::new(1e-200, -1.0), want);
  let want = Complex64::new(0.885_879_646_992_444_6, 0.004_174_640_388_016_887);
  check_cf(p, 250.0, Complex64::new(1e-310, -1.0), want);
}

#[test]
fn subnormal_variance_terms_keep_the_gaussian_limit() {
  for (sigma, u) in [
    (2e-162, Complex64::new(0.0, -0.5)),
    (1e-150, Complex64::from(1e-30)),
  ] {
    let p = SvjParams {
      kappa: 0.0,
      sigma,
      rho: 0.0,
      lambda: 0.0,
      ..BATES
    };
    let want = (-0.5 * p.v0 * u * (u + Complex64::i())).exp();
    check_cf(p, 1.0, u, want);
  }
}

/// With both κ and σ at rounding scale, integrated variance is v₀t to the same precision.
#[test]
fn the_bates_variance_path_tends_to_a_constant_at_weak_mean_reversion() {
  let u = Complex64::new(1.3, -1.0);
  for sigma in [1e-16, 1e-180] {
    let p = SvjParams {
      kappa: 0.4 * sigma,
      sigma,
      rho: 0.9,
      lambda: 0.0,
      ..BATES
    };
    let want = (-0.5 * p.v0 * 2.4 * u * (u + Complex64::i())).exp();
    check_cf(p, 2.4, u, want);
  }
}

/// At λE[J²] = 1 these jump laws have the unit-variance Gaussian limit up to O(10⁻¹⁶).
#[test]
fn small_jumps_keep_their_aggregate_variance_and_drift() {
  for (lambda, mu_j, sigma_j) in [(1e16, 0.0, 1e-8), (1e32, 1e-16, 0.0)] {
    let p = SvjParams {
      v0: 0.0,
      theta: 0.0,
      lambda,
      mu_j,
      sigma_j,
      ..BATES
    };
    for u in [Complex64::ONE, Complex64::new(1.0, -1.0)] {
      let want = (-0.5 * u * (u + Complex64::i())).exp();
      check_cf(p, 1.0, u, want);
    }
    let mean = BatesFourier::new(p).cumulants(1.0).c1;
    assert!((mean + 0.5).abs() < 1e-15, "{mean}");
  }
}

/// With v₀ = 0 the O(t²) variance drift sets the whole exponent. Hyperbolic form at 100 digits.
#[test]
fn short_expiry_keeps_the_variance_drift_at_frequencies_of_order_one_over_t() {
  let p = SvjParams {
    v0: 0.0,
    kappa: 1.5,
    theta: 0.04,
    sigma: 1e-16,
    lambda: 0.0,
    ..BATES
  };
  let want = Complex64::new(0.687_289_278_791_101_1, -5.151_662_700_335_972e-14);
  check_cf(p, 1e-12, Complex64::from(5e12), want);
}
