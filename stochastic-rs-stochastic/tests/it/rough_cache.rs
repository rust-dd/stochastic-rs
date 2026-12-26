use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_stochastic::euler::EulerCoefficients;
use stochastic_rs_stochastic::rough::LiftedHeston;
use stochastic_rs_stochastic::rough::RlBlackScholes;
use stochastic_rs_stochastic::rough::RlFbm;
use stochastic_rs_stochastic::rough::RlFou;
use stochastic_rs_stochastic::rough::RlHeston;
use stochastic_rs_stochastic::traits::ProcessExt;
use stochastic_rs_stochastic::volterra::ExponentialKernel;
use stochastic_rs_stochastic::volterra::GammaKernel;
use stochastic_rs_stochastic::volterra::GaussianPolynomialVolatility;
use stochastic_rs_stochastic::volterra::Volterra;
use stochastic_rs_stochastic::volterra::VolterraKernel;
use stochastic_rs_stochastic::volterra::VolterraKernelSpec;
use stochastic_rs_stochastic::volterra::VolterraLift;
use stochastic_rs_stochastic::volterra::VolterraSde;
use stochastic_rs_stochastic::volterra::VolterraSquareRoot;

fn seed() -> Deterministic {
  Deterministic::new(73)
}

fn assert_lift_tables<M: EulerCoefficients<f64>>(edited: &M, fresh: &M) {
  let a = edited.lift_spec().unwrap();
  let b = fresh.lift_spec().unwrap();
  assert_eq!(a.decay, b.decay);
  assert_eq!(a.weight, b.weight);
  assert_eq!(a.drift_scale, b.drift_scale);
  assert_eq!(a.drift_boundary, b.drift_boundary);
  assert_eq!(a.diffusion_boundary, b.diffusion_boundary);
  assert_eq!(a.x0, b.x0);
}

#[test]
fn the_rl_grid_rebuilds_at_the_current_stream_position() {
  let model = RlFbm::new(0.1_f64, 32, Some(0.5), Some(14), seed());
  let _ = model.sample();
  let next = model.seed().clone();
  let changed = model.with_hurst(0.3);
  assert_eq!(changed.seed().current(), next.current());
  let fresh = RlFbm::new(0.3, 32, Some(0.5), Some(14), next);
  assert_eq!(changed.sample(), fresh.sample());
  assert_eq!(changed.sample_par(3), fresh.sample_par(3));

  let changed = changed.with_horizon(None).with_degree(None).with_points(67);
  assert_eq!(
    (changed.n(), changed.t(), changed.degree()),
    (67, None, None)
  );
  let fresh = RlFbm::new(0.3, 67, None, None, fresh.seed().clone());
  assert_eq!(changed.sample(), fresh.sample());
}

#[test]
fn embedded_lifts_follow_the_edited_grid() {
  let bs = RlBlackScholes::new(0.1, 100.0, 0.02, 0.2, 32, None, None, seed())
    .with_degree(Some(9))
    .with_hurst(0.2)
    .with_points(21)
    .with_horizon(Some(0.3));
  let fresh = RlBlackScholes::new(0.2, 100.0, 0.02, 0.2, 21, Some(0.3), Some(9), seed());
  assert_lift_tables(&bs, &fresh);
  assert_eq!(bs.sample(), fresh.sample());
  let fou = RlFou::new(0.1, 1.0, 0.2, 0.3, 32, None, None, None, seed())
    .with_hurst(0.2)
    .with_degree(Some(9))
    .with_horizon(Some(0.3))
    .with_points(21);
  let fresh = RlFou::new(0.2, 1.0, 0.2, 0.3, 21, None, Some(0.3), Some(9), seed());
  assert_lift_tables(&fou, &fresh);
  assert_eq!(fou.sample(), fresh.sample());
}

#[test]
fn changing_payoff_and_drift_inputs_preserves_the_advanced_seed() {
  let bs = RlBlackScholes::new(0.2, 100.0, 0.02, 0.2, 32, None, None, seed());
  let _ = bs.sample();
  let next = bs.seed().clone();
  let bs = bs.with_s0(96.0).with_sigma(0.35).with_r(-0.02);
  let fresh = RlBlackScholes::new(0.2, 96.0, -0.02, 0.35, 32, None, None, next);
  assert_lift_tables(&bs, &fresh);
  assert_eq!(bs.sample(), fresh.sample());

  let fou = RlFou::new(0.2, 1.0, 0.2, 0.3, 32, None, None, None, seed());
  let _ = fou.sample();
  let next = fou.seed().clone();
  let fou = fou
    .with_kappa(0.4)
    .with_mu(-0.3)
    .with_nu(-0.2)
    .with_x0(Some(0.4));
  let fresh = RlFou::new(0.2, 0.4, -0.3, -0.2, 32, Some(0.4), None, None, next);
  assert_lift_tables(&fou, &fresh);
  assert_eq!(fou.sample(), fresh.sample());
}

#[test]
fn both_heston_lifts_use_the_new_grid_and_keep_the_same_stream() {
  let rough = RlHeston::new(
    0.1,
    100.,
    0.04,
    1.5,
    0.04,
    0.3,
    -0.6,
    0.,
    25,
    None,
    None,
    seed(),
  );
  let _ = rough.sample();
  let next = rough.seed().clone();
  let rough = rough
    .with_hurst(0.3)
    .with_degree(Some(11))
    .with_points(37)
    .with_horizon(Some(0.25))
    .with_s0(98.)
    .with_v0(0.05)
    .with_kappa(1.3)
    .with_theta(0.06)
    .with_nu(0.2)
    .with_rho(-0.4)
    .with_mu(0.01);
  let fresh = RlHeston::new(
    0.3,
    98.,
    0.05,
    1.3,
    0.06,
    0.2,
    -0.4,
    0.01,
    37,
    Some(0.25),
    Some(11),
    next,
  );
  assert_eq!(rough.sample(), fresh.sample());
  assert!(rough.device_fallback().is_none());

  let lifted = LiftedHeston::new(
    0.1,
    100.,
    0.04,
    1.5,
    0.04,
    0.3,
    -0.6,
    0.,
    25,
    None,
    3,
    2.,
    seed(),
  );
  let _ = lifted.sample();
  let next = lifted.seed().clone();
  let lifted = lifted
    .with_hurst(0.25)
    .with_points(37)
    .with_horizon(Some(0.25))
    .with_ratio(1.7)
    .with_factors(5);
  let fresh = LiftedHeston::new(
    0.25,
    100.,
    0.04,
    1.5,
    0.04,
    0.3,
    -0.6,
    0.,
    37,
    Some(0.25),
    5,
    1.7,
    next,
  );
  assert_eq!(lifted.sample(), fresh.sample());
  assert!(lifted.device_fallback().is_none());
}

#[test]
fn exact_and_tempered_kernel_tables_match_their_analytic_parameters() {
  let exp = ExponentialKernel::new(0.5_f64, 1.0)
    .with_beta(1.5)
    .with_c(-0.4);
  assert_eq!(exp.nodes(), &array![exp.beta()]);
  assert_eq!(exp.weights(), &array![exp.c()]);
  let gamma = GammaKernel::new(0.1_f32, 0.5, 12).with_hurst(0.3);
  let fresh = GammaKernel::new(0.3, 0.5, 12);
  assert_eq!(gamma.nodes(), fresh.nodes());
  assert_eq!(gamma.weights(), fresh.weights());
  let gamma = gamma.with_lambda(2.0);
  let fresh = GammaKernel::new(0.3, 2.0, 12);
  assert_eq!(gamma.nodes(), fresh.nodes());
  assert_eq!(gamma.weights(), fresh.weights());
  let gamma = gamma.with_degree(19);
  let fresh = GammaKernel::new(0.3, 2.0, 19);
  assert_eq!(gamma.nodes(), fresh.nodes());
  assert_eq!(gamma.weights(), fresh.weights());
  assert_eq!(gamma.evaluate(0.01), fresh.evaluate(0.01));
  assert_eq!(
    gamma.integral_from_zero(0.01),
    fresh.integral_from_zero(0.01)
  );
}

#[test]
fn changing_the_step_or_the_kernel_recomputes_the_lift_boundary_terms() {
  let exp = ExponentialKernel::new(0.5, 1.);
  let edited = VolterraLift::new(exp.clone(), 0.1).with_kernel(exp.with_beta(1.5));
  let fresh = VolterraLift::new(ExponentialKernel::new(1.5, 1.), 0.05);
  let path = |lift: &VolterraLift<f64, _>| {
    lift.simulate(0.2, |t, x| t - x, |_, x| x + 0.3, &[0.2, -0.4, 0.3])
  };
  assert_eq!(
    path(&edited),
    path(&VolterraLift::new(ExponentialKernel::new(1.5, 1.), 0.1))
  );
  let edited = edited.with_dt(0.05);
  assert_eq!(edited.dt(), fresh.dt());
  assert_eq!(edited.kernel().beta(), fresh.kernel().beta());
  assert_eq!(path(&edited), path(&fresh));
}

#[test]
fn gaussian_volterra_switches_between_convolution_and_the_markov_lift() {
  let p = Volterra::new(
    VolterraKernelSpec::Exponential { beta: 0.5 },
    32,
    None,
    seed(),
  );
  let _ = p.sample();
  let next = p.seed().clone();
  let kernel = VolterraKernelSpec::FractionalBM { h: 0.2 };
  let lifted = p.with_kernel(kernel);
  assert_lift_tables(&lifted, &Volterra::new(kernel, 32, None, seed()));
  let lifted = lifted.with_points(53).with_horizon(Some(0.5));
  let fresh = Volterra::new(kernel, 53, Some(0.5), next);
  assert_lift_tables(&lifted, &fresh);
  assert_eq!(lifted.sample(), fresh.sample());
  let kernel = VolterraKernelSpec::PowerLaw { gamma: -0.1 };
  let direct = lifted.with_kernel(kernel);
  assert!(direct.lift_spec().is_none());
  assert_eq!(
    direct.sample(),
    Volterra::new(kernel, 53, Some(0.5), fresh.seed().clone()).sample()
  );
}

#[test]
fn the_three_generic_solvers_accept_a_replacement_kernel() {
  let old = ExponentialKernel::new(0.5, 1.0);
  let new = ExponentialKernel::new(1.3, 0.8);
  let poly = GaussianPolynomialVolatility::new(old.clone(), array![0.4, 0.5], 13, None, seed())
    .with_kernel(new.clone());
  assert_lift_tables(
    &poly,
    &GaussianPolynomialVolatility::new(new.clone(), array![0.4, 0.5], 13, None, seed()),
  );
  let poly = poly.with_points(25).with_horizon(Some(0.3));
  let fresh =
    GaussianPolynomialVolatility::new(new.clone(), array![0.4, 0.5], 25, Some(0.3), seed());
  assert_lift_tables(&poly, &fresh);
  assert_eq!(poly.sample(), fresh.sample());

  let root = VolterraSquareRoot::new(old.clone(), 1.2, 0.04, 0.3, 25, 0.05, None, seed())
    .with_kernel(new.clone());
  let fresh = VolterraSquareRoot::new(new.clone(), 1.2, 0.04, 0.3, 25, 0.05, None, seed());
  assert_lift_tables(&root, &fresh);
  assert_eq!(root.sample(), fresh.sample());

  let drift: fn(f64, f64) -> f64 = |_, x| 0.4 - x;
  let diffusion: fn(f64, f64) -> f64 = |_, x| x + 0.1;
  let sde =
    VolterraSde::new(old, drift, diffusion, 13, None, None, seed()).with_kernel(new.clone());
  assert_lift_tables(
    &sde,
    &VolterraSde::new(new.clone(), drift, diffusion, 13, None, None, seed()),
  );
  let sde = sde.with_points(25).with_horizon(Some(0.3));
  assert_eq!(sde.drift().call(0., 0.1), drift(0., 0.1));
  assert_eq!(sde.diffusion().call(0., 0.1), diffusion(0., 0.1));
  let fresh = VolterraSde::new(new, drift, diffusion, 25, None, Some(0.3), seed());
  assert_lift_tables(&sde, &fresh);
  assert_eq!(sde.sample(), fresh.sample());
}

#[test]
#[should_panic(expected = "degree must satisfy")]
fn an_invalid_degree_cannot_be_installed_after_construction() {
  let _ = RlFbm::new(0.2, 25, None, None, seed()).with_degree(Some(0));
}

#[test]
#[should_panic(expected = "rho must satisfy")]
fn a_rough_heston_edit_checks_the_correlation_domain() {
  let _ = RlHeston::new(
    0.1,
    100.,
    0.04,
    1.5,
    0.04,
    0.3,
    -0.6,
    0.,
    25,
    None,
    None,
    seed(),
  )
  .with_rho(1.1);
}

#[test]
#[should_panic(expected = "beta must satisfy")]
fn an_exponential_kernel_edit_requires_positive_decay() {
  let _ = ExponentialKernel::new(0.5, -0.3).with_beta(0.);
}

#[test]
#[should_panic(expected = "lambda must satisfy")]
fn a_tempering_edit_requires_a_finite_rate() {
  let _ = GammaKernel::new(0.1, 0.5, 12).with_lambda(f64::INFINITY);
}

#[test]
#[should_panic(expected = "dt must satisfy")]
fn a_lift_edit_requires_a_positive_step() {
  let _ = VolterraLift::new(ExponentialKernel::new(0.5, 1.), 0.1).with_dt(0.);
}

#[cfg(metal_backend)]
#[test]
fn editing_a_lift_after_device_selection_preserves_the_handle_and_seed() {
  use stochastic_rs_stochastic::device::Metal;
  let backend = Metal::new(3).with_batch_budget(12345);
  let model = RlFbm::new(0.2_f32, 24, None, None, seed())
    .with_backend(backend.clone())
    .with_hurst(0.3)
    .with_points(32)
    .with_degree(Some(12));
  assert_eq!(model.backend(), &backend);
  assert_eq!(model.seed().current(), seed().current());
  let vol = Volterra::new(
    VolterraKernelSpec::FractionalBM { h: 0.2_f32 },
    24,
    None,
    seed(),
  )
  .with_backend(backend.clone())
  .with_kernel(VolterraKernelSpec::Exponential { beta: 0.8 });
  assert_eq!(vol.backend(), &backend);
  assert_eq!(vol.seed().current(), seed().current());
}
