use super::*;

/// One probe per two-component family.
pub(super) fn every_two_component_family() -> Vec<SystemProbe<2>> {
  let heston = |rho, pow_v| (0.03, 2.0, 0.04, 0.3, rho, pow_v);
  let (mu, kappa, theta, sigma, rho, pow_v) = heston(-0.7, 0.5);
  let rough = crate::rough::RlHeston::new(
    0.3_f32,
    100.0,
    0.04,
    2.0,
    0.04,
    0.3,
    -0.6,
    0.03,
    N,
    None,
    None,
    Deterministic::new(1),
  );
  let lift = rough.lift_spec().unwrap();
  vec![
    SystemProbe {
      spec: EulerSpec::CheyetteLocalVol { kappa: 0.5 },
      x0: [0.0, 0.0],
      lift: None,
      program: Some(ProbePrograms::pair()),
    },
    // The SLV spot under the probes' first program as its leverage, started
    // at one so the program stays a moderate coefficient.
    SystemProbe {
      spec: HestonSpec::HestonSlv {
        boundary: crate::params::VarianceBoundary::default(),
        mu,
        kappa,
        theta,
        sigma,
        rho,
      }
      .into(),
      x0: [1.0, 0.04],
      lift: None,
      program: Some(ProbePrograms::pair()),
    },
    SystemProbe {
      spec: EulerSpec::HawkesEvents2 {
        mu: [1.0, 0.7],
        alpha: [0.3, 0.2, 0.1, 0.4],
        beta: [1.5, 2.0],
      },
      x0: [0.0, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::Heston {
        mu,
        kappa,
        theta,
        sigma,
        rho,
        pow_v,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::HestonReflected {
        mu,
        kappa,
        theta,
        sigma,
        rho,
        pow_v,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: VolatilitySpec::Sabr {
        beta: 0.5,
        rho: -0.4,
        nu: 0.4,
        half_nu_sq: 0.08,
      }
      .into(),
      x0: [100.0, 0.2],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::TwoScaleOrnsteinUhlenbeck {
        kappa: 1.0,
        theta: 0.0,
        eps: 0.3,
        alpha: 0.0,
        eps_inv: 4.0,
        sqrt_eps_inv: 2.0,
      },
      x0: [0.5, 0.5],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::LogHeston {
        drift: 0.03,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::KouJumpHeston {
        drift_c: 0.02,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::KouJumpHestonReflected {
        drift_c: 0.02,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::AndersenQe {
        theta: 0.04,
        e_kd: 0.9689,
        c1: 0.0436,
        k0: -0.00022,
        c2: 0.0009,
        k1: -2.3355,
        k2: 2.3323,
        k34: 0.001008,
        mu: 0.02,
      }
      .into(),
      x0: [(100.0_f32).ln(), 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::BatesJump {
        drift_c: 0.02,
        alpha: 0.08,
        beta: 2.0,
        sigma: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::BatesJumpReflected {
        drift_c: 0.02,
        alpha: 0.08,
        beta: 2.0,
        sigma: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::HawkesJumpDiffusion {
        drift_c: 0.02,
        sigma: 0.2,
        alpha: 0.5,
        beta: 2.0,
        mu_lambda: 1.0,
        jump_mu: -0.02,
        jump_sigma: 0.05,
      },
      x0: [0.0, 1.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::BarndorffNielsenShephard {
        decay: 0.99,
        mu: 0.02,
      },
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::RiemannLiouvilleOu {
        kappa: 2.0,
        mu: 0.05,
        nu: 0.3,
      },
      x0: [0.02, 0.0],
      lift: Some(probe_lift(1.0 / (N - 1) as f32)),
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::RiemannLiouvilleBlackScholes {
        s0: 100.0,
        sigma: 0.2,
      },
      x0: [100.0, 0.0],
      lift: Some(probe_lift(1.0 / (N - 1) as f32)),
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::LiftedHeston {
        mu,
        kappa,
        nu: sigma,
        rho,
      }
      .into(),
      x0: [1.0, 0.04],
      lift: Some(probe_lift(1.0 / (N - 1) as f32)),
      program: None,
    },
    SystemProbe {
      spec: rough.euler_spec(),
      x0: [rough.s0(), rough.v0()],
      lift: Some(ProbeLift {
        decay: lift.decay.to_vec(),
        weight: lift.weight.to_vec(),
        drift_scale: lift.drift_scale.to_vec(),
        db: lift.drift_boundary,
        fb: lift.diffusion_boundary,
        x0: lift.x0,
      }),
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::Bates1996 {
        drift_c: 0.03,
        alpha: 0.08,
        beta: 2.0,
        sigma: 0.3,
        rho: -0.6,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: VolatilitySpec::StochasticVolatilityCgmy {
        rate0: 0.25,
        inv_alpha: 2.0,
        lambda_plus: 3.0,
        lambda_minus: 3.0,
        bcoef: -0.1,
        twoc: 400.0,
        ek: 0.98,
        rho: 0.3,
        gcut: 40.0,
        cnorm: 0.4,
        gamma2: 0.886_226_9,
        kappa1: -0.772_453_8,
      }
      .into(),
      x0: [0.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::Bates1996Reflected {
        drift_c: 0.03,
        alpha: 0.08,
        beta: 2.0,
        sigma: 0.3,
        rho: -0.6,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::RoughHestonMemory {
        mu: 0.03,
        theta: 0.04,
        ek: 0.99,
        nu: 0.3,
        c1: 1.0,
        c2: 1.0,
        inv_g: -0.17,
        rho: -0.6,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::FractionalBatesMemory {
        mu_c: 0.02,
        theta: 0.04,
        ek: 0.99,
        xi: 0.3,
        inv_g: -0.17,
        rho: -0.6,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: VolatilitySpec::RoughBergomiMemory {
        r: 0.02,
        a: 0.9,
        v0sq: 0.04,
        residual_sd: 0.01,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::CorrelatedInnovation { rho: -0.5 },
      x0: [0.0, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::CorrelatedFractionalMotion { rho: 0.3 },
      x0: [0.0, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: VolatilitySpec::DynamicSabr.into(),
      x0: [0.04, 0.3],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: VolatilitySpec::WuZhang {
        boundary: crate::params::VarianceBoundary::default(),
        alpha: 0.04,
        beta: 1.5,
        nu: 0.3,
        lambda: 0.8,
      }
      .into(),
      x0: [0.03, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::RegimeSwitching {
        mu: 0.03,
        sigma: [0.1, 0.25, 0.4, 0.0],
        thresholds: [
          [0.9, 0.97, 1.0],
          [0.05, 0.92, 1.0],
          [0.02, 0.1, 1.0],
          [1.0, 1.0, 1.0],
        ],
      },
      x0: [100.0, 1.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::ComplexFractionalOu {
        lambda: 1.5,
        omega: 0.8,
        scale: 0.4,
      },
      x0: [0.1, -0.1],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::MovingAverage {
        theta: 0.4,
        sigma: 0.2,
      },
      x0: [0.0, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::CorrelatedBrownian { rho: -0.5 },
      x0: [0.0, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::TwoFactorHullWhite {
        a: 1.0,
        b: 0.5,
        sigma1: 0.01,
        sigma2: 0.005,
        rho: -0.4,
      },
      x0: [0.02, 0.0],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::TwoFactorSquareRoot {
        theta1: 2.0,
        mu1: 0.03,
        sigma1: 0.1,
        theta2: 1.0,
        mu2: 0.01,
        sigma2: 0.05,
        sym1: 0.0,
        sym2: 1.0,
      },
      x0: [0.03, 0.01],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::DuffieKanJump {
        a1: -0.5,
        b1: 0.1,
        c1: 0.02,
        sigma1: 0.1,
        a2: 0.05,
        b2: -0.3,
        c2: 0.01,
        sigma2: 0.08,
        alpha: 0.5,
        beta: 0.2,
        gamma: 0.1,
        rho: -0.3,
      },
      x0: [0.03, 0.01],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::DuffieKan {
        a1: -0.5,
        b1: 0.1,
        c1: 0.02,
        sigma1: 0.1,
        a2: 0.05,
        b2: -0.3,
        c2: 0.01,
        sigma2: 0.08,
        alpha: 0.5,
        beta: 0.2,
        gamma: 0.1,
        rho: -0.3,
      },
      x0: [0.03, 0.01],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::LogHestonReflected {
        drift: 0.03,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.3,
        rho: -0.7,
      }
      .into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    // Sub-Feller, so the signed variance of the full-truncation families goes below zero.
    SystemProbe {
      spec: HestonSpec::HestonFullTruncation([0.03, 0.5, 0.04, 1.0, -0.7, 0.5]).into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::LogHestonFullTruncation([0.03, 0.5, 0.04, 1.0, -0.7]).into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::BatesJumpFullTruncation([0.02, 0.02, 0.5, 1.0, -0.7]).into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::Bates1996FullTruncation([0.03, 0.02, 0.5, 1.0, -0.6]).into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: HestonSpec::KouJumpHestonFullTruncation([0.02, 0.5, 0.04, 1.0, -0.7]).into(),
      x0: [100.0, 0.04],
      lift: None,
      program: None,
    },
    SystemProbe {
      spec: EulerSpec::TwoFactorSquareRootSchemes([0.5, 0.03, 1.0, 1.0, 0.01, 0.5, 0.0, 2.0]),
      x0: [0.03, 0.01],
      lift: None,
      program: None,
    },
  ]
}
