//! The `volatility/` slice of the reproducibility guard. `Fheston::new` does not take `rho`, so
//! the guard sets the public field before sampling.

use stochastic_rs_stochastic::params::Drift;
use stochastic_rs_stochastic::params::VarianceBoundary;
use stochastic_rs_stochastic::traits::Expr;
use stochastic_rs_stochastic::volatility::HestonPow;
use stochastic_rs_stochastic::volatility::bergomi::Bergomi;
use stochastic_rs_stochastic::volatility::bns::Bns;
use stochastic_rs_stochastic::volatility::double_heston::DoubleHeston;
use stochastic_rs_stochastic::volatility::fbates_svj::FbatesSvj;
use stochastic_rs_stochastic::volatility::fheston::Fheston;
use stochastic_rs_stochastic::volatility::heston::Heston;
use stochastic_rs_stochastic::volatility::heston_hull_white_2f::HestonHullWhite2F;
use stochastic_rs_stochastic::volatility::heston_log::HestonLog;
use stochastic_rs_stochastic::volatility::heston_slv::HestonSlv;
use stochastic_rs_stochastic::volatility::heston2d::Heston2D;
use stochastic_rs_stochastic::volatility::hkde::Hkde;
use stochastic_rs_stochastic::volatility::multifactor_heston::MultifactorHeston;
use stochastic_rs_stochastic::volatility::multifactor_sabr::MultifactorSabr;
use stochastic_rs_stochastic::volatility::rough_bergomi::RoughBergomi;
use stochastic_rs_stochastic::volatility::sabr::Sabr;
use stochastic_rs_stochastic::volatility::svcgmy::Svcgmy;

use super::common::J;
use super::common::LAMBDA;
use super::common::N;
use super::common::check_stream;
use super::common::guard;

guard!(bergomi, "Bergomi", |s| Bergomi::new(
  0.4,
  0.2,
  100.0,
  0.01,
  -0.6,
  N,
  Some(1.0),
  s
));

guard!(bns, "Bns", |s| Bns::new(
  100.0,
  0.04,
  0.1,
  0.0,
  LAMBDA,
  1.0,
  N,
  Some(1.0),
  s
));

guard!(double_heston, "DoubleHeston", |s| DoubleHeston::new(
  100.0,
  0.02,
  0.02,
  3.0,
  0.02,
  0.4,
  -0.6,
  0.5,
  0.02,
  0.2,
  -0.3,
  0.05,
  N,
  Some(1.0),
  VarianceBoundary::Reflect,
  s
));

guard!(f_bates_svj, "FbatesSvj", |s| FbatesSvj::new(
  0.1,
  0.05,
  100.0,
  0.04,
  0.04,
  2.0,
  0.3,
  -0.7,
  0.5,
  -0.01,
  0.1,
  N,
  Some(1.0),
  s
));

guard!(fheston, "Fheston", |s| {
  let mut m = Fheston::new(0.1, 0.04, 0.04, 1.5, 0.3, None, None, Some(1.0), N, s);
  m.rho = -0.6;
  m
});

guard!(heston, "Heston", |s| Heston::new(
  100.0,
  0.04,
  2.0,
  0.04,
  0.3,
  -0.7,
  0.05,
  N,
  Some(1.0),
  HestonPow::Sqrt,
  VarianceBoundary::FullTruncation,
  s
));

fn flat_drift_target(_t: f64) -> f64 {
  0.033
}

guard!(heston_hull_white_2f, "HestonHullWhite2F", |s| {
  HestonHullWhite2F::new(
    1.0,
    0.2,
    0.8,
    0.2,
    0.2,
    flat_drift_target as fn(f64) -> f64,
    1.1,
    0.01,
    0.015,
    0.8,
    ndarray::array![
      [1.0, -0.3, 0.35, 0.08],
      [-0.3, 1.0, 0.0, 0.0],
      [0.35, 0.0, 1.0, -0.4],
      [0.08, 0.0, -0.4, 1.0],
    ],
    Some(0.03),
    N,
    Some(1.0),
    s,
  )
});

guard!(heston2d, "Heston2D", |s| Heston2D::new(
  [0.0, 0.0],
  [0.4, 0.4],
  [0.0, 0.0],
  [0.4, 0.4],
  [2.0, 2.0],
  [1.0, 1.0],
  [0.5, -0.5, 0.0, 0.0, -0.5, 0.5],
  N,
  Some(1.0),
  VarianceBoundary::FullTruncation,
  s
));

guard!(heston_log, "HestonLog", |s| HestonLog::new(
  Drift::Mu(0.05),
  1.5,
  0.04,
  0.3,
  -0.7,
  N,
  100.0,
  0.04,
  Some(1.0),
  VarianceBoundary::FullTruncation,
  s
));

guard!(heston_slv, "HestonSlv", |s| HestonSlv::new(
  100.0,
  0.04,
  2.0,
  0.04,
  0.3,
  -0.7,
  0.05,
  0.6,
  (Expr::lit(0.8) + Expr::x() * 0.002).compile().unwrap(),
  N,
  Some(1.0),
  s
));

guard!(hkde, "Hkde", |s| Hkde::new(
  0.05,
  1.5,
  0.04,
  0.3,
  -0.7,
  0.04,
  0.5,
  0.4,
  5.0,
  5.0,
  N,
  100.0,
  Some(1.0),
  VarianceBoundary::FullTruncation,
  s
));

guard!(multifactor_heston, "MultifactorHeston", |s| {
  MultifactorHeston::new(
    100.0,
    [0.04, 0.04],
    [1.5, 1.5],
    [0.04, 0.04],
    [0.3, 0.3],
    [-0.5, -0.5],
    0.0,
    N,
    Some(1.0),
    s,
  )
});

guard!(multifactor_sabr, "MultifactorSabr", |s| {
  MultifactorSabr::new(
    Some(100.0),
    Some(0.3),
    vec![0.5],
    vec![0.5, 0.5],
    vec![0.0, 0.0],
    vec![0.3, 0.3],
    N,
    Some(1.0),
    s,
  )
});

guard!(rough_bergomi, "RoughBergomi", |s| RoughBergomi::new(
  0.1,
  0.4,
  0.2,
  100.0,
  0.01,
  -0.6,
  N,
  Some(1.0),
  s
));

guard!(sabr, "Sabr", |s| Sabr::new(
  0.4,
  0.7,
  -0.3,
  N,
  Some(1.0),
  Some(0.3),
  Some(1.0),
  s
));

guard!(svcgmy, "Svcgmy", |s| Svcgmy::new(
  1.0,
  1.0,
  0.5,
  2.0,
  0.04,
  0.2,
  0.0,
  N,
  J,
  Some(0.0),
  0.04,
  Some(1.0),
  s
));

#[test]
fn heston_euler_odd_grid_f32_stream() {
  check_stream::<f32, _>(
    |s| {
      Heston::new(
        100.0,
        0.04,
        0.5,
        0.06,
        1.3,
        0.45,
        0.03,
        257,
        Some(1.0),
        HestonPow::Sqrt,
        VarianceBoundary::FullTruncation,
        s,
      )
    },
    |process| process.seed(),
    |m| m.min(64),
  );
}
