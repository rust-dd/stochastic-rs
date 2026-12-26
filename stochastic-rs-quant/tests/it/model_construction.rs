use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_quant::OptionType;
use stochastic_rs_quant::pricing::BatesFourier;
use stochastic_rs_quant::pricing::CgmysvModel;
use stochastic_rs_quant::pricing::CgmysvParams;
use stochastic_rs_quant::pricing::CgmysvPricer;
use stochastic_rs_quant::pricing::HestonParams;
use stochastic_rs_quant::pricing::HkdeFourier;
use stochastic_rs_quant::pricing::HkdeParams;
use stochastic_rs_quant::pricing::SvjParams;
use stochastic_rs_quant::pricing::malliavin_thalmaier::AssetParams;
use stochastic_rs_quant::pricing::malliavin_thalmaier::MultiHestonParams;

#[test]
fn the_hybrid_models_share_the_diffusion_and_keep_their_own_jump_laws() {
  let heston = HestonParams::new(0.03, 1.4, 0.05, 0.6, -0.75);
  let kou = HkdeFourier::new(HkdeParams::new(heston, 0.7, 0.35, 3.2, 4.1)).params();
  let bates = BatesFourier::new(SvjParams::new(heston, 0.4, -0.15, 0.25)).params();
  let diffusion = (
    heston.v0(),
    heston.kappa(),
    heston.theta(),
    heston.sigma(),
    heston.rho(),
  );
  assert_eq!(
    (kou.v0(), kou.kappa(), kou.theta(), kou.sigma(), kou.rho()),
    diffusion
  );
  assert_eq!(
    (
      bates.v0(),
      bates.kappa(),
      bates.theta(),
      bates.sigma(),
      bates.rho()
    ),
    diffusion
  );
  assert_eq!(
    (kou.lambda(), kou.p_up(), kou.eta1(), kou.eta2()),
    (0.7, 0.35, 3.2, 4.1)
  );
  assert_eq!(
    (bates.lambda(), bates.mu_j(), bates.sigma_j()),
    (0.4, -0.15, 0.25)
  );
}

#[test]
fn the_cgmysv_coupling_is_not_a_correlation_and_expiry_uses_no_draws() {
  let params = CgmysvParams::new(0.8, 3.0, 4.0, 1.5, 0.04, 0.3, -2.0, 0.05);
  let model = CgmysvModel::new(params.clone());
  assert_eq!(
    (model.params().lambda_plus(), model.params().lambda_minus()),
    (3.0, 4.0)
  );
  assert_eq!(
    (
      model.params().kappa(),
      model.params().eta(),
      model.params().zeta()
    ),
    (1.5, 0.04, 0.3)
  );
  assert_eq!(
    (
      model.params().alpha(),
      model.params().rho(),
      model.params().v0()
    ),
    (0.8, -2.0, 0.05)
  );
  let pricer = CgmysvPricer::new(params, 16, 8, 4).with_seed(Deterministic::new(73));
  assert_eq!(
    (pricer.n_paths(), pricer.n_steps(), pricer.n_jumps()),
    (16, 8, 4)
  );
  assert_eq!(
    pricer
      .price_european(101.0, 100.0, 0.03, 0.02, 0.0, OptionType::Call)
      .mean,
    1.0
  );
  assert!(
    pricer
      .price_european(101.0, 0.0, 0.03, 0.02, 1.0, OptionType::Call)
      .mean
      .is_nan()
  );
  assert_eq!(pricer.seed.current(), 73);
}

#[test]
fn a_mismatched_correlation_matrix_still_fails_at_validation() {
  let asset = AssetParams::new(101.0_f32, 0.03, 1.4, 0.05, 0.6, -0.75);
  let model = MultiHestonParams::new(vec![asset.clone()], array![[1.0, 0.0]], 0.02, 1.0, 64);
  assert!(model.validate().is_err());
  let model = MultiHestonParams::new(vec![asset], array![[1.0]], 0.02, 1.0, 64);
  assert!(model.validate().is_ok());
  assert_eq!((model.assets[0].s, model.assets[0].rho), (101.0_f32, -0.75));
}

#[test]
fn the_fixed_heston_grid_uses_the_same_order_as_the_calibration_vector() {
  const P: HestonParams = HestonParams::from_array([0.03, 1.4, 0.05, 0.6, -0.75]);
  assert_eq!(P, HestonParams::new(0.03, 1.4, 0.05, 0.6, -0.75));
  assert_eq!(P, HestonParams::from(array![0.03, 1.4, 0.05, 0.6, -0.75]));
  let trial = HestonParams::from_array([0.04, 1.0, 0.04, 0.0, 0.1]);
  assert_eq!(trial.sigma(), 0.0);
}

#[test]
fn the_frequency_and_cosine_grids_keep_their_own_resolution() {
  use stochastic_rs_quant::pricing::CarrMadanPricer;
  use stochastic_rs_quant::pricing::regime_switching::CosPricer;

  let fft = CarrMadanPricer::new(1024, 0.7).with_eta(0.125);
  assert_eq!((fft.n(), fft.alpha, fft.eta()), (1024, 0.7, 0.125));
  let fixed = CosPricer::new(Some(256), 15.0);
  assert_eq!((fixed.n(), fixed.l()), (Some(256), 15.0));
  let adaptive = CosPricer::new(None, 11.0);
  assert_eq!((adaptive.n(), adaptive.l()), (None, 11.0));
}

#[test]
#[should_panic(expected = "q_matrix must satisfy")]
fn a_regime_generator_needs_one_row_and_column_per_volatility() {
  use stochastic_rs_quant::pricing::regime_switching::RegimeSwitchingModel;
  let _ = RegimeSwitchingModel::new(array![[0.0]], array![0.2, 0.3], 0);
}

#[test]
#[should_panic(expected = "eta1 must satisfy")]
fn kou_requires_a_finite_exponential_moment() {
  use stochastic_rs_quant::pricing::KouFourier;
  let _ = KouFourier::new(0.2, 0.5, 0.3, 1.0, 7.0);
}

#[test]
#[should_panic(expected = "y must satisfy")]
fn the_cgmy_activity_cannot_reach_two() {
  use stochastic_rs_quant::pricing::CgmyFourier;
  let _ = CgmyFourier::new(1.0, 5.0, 10.0, 2.0);
}

#[test]
fn the_levy_moment_boundaries_are_inclusive_when_the_moment_exists() {
  use stochastic_rs_quant::pricing::CgmyFourier;
  use stochastic_rs_quant::pricing::fourier::FourierModelExt;
  use stochastic_rs_quant::pricing::fourier::NigFourier;

  let cgmy = CgmyFourier::new(0.7, 4.0, 1.0, 1.0);
  let nig = NigFourier::new(1.5, 0.5, 0.8);
  assert!(cgmy.cumulants(1.0).c1.is_finite());
  assert!(nig.cumulants(1.0).c1.is_finite());
  let clock = CgmysvParams::new(0.8, 1.0, 4.0, 1.5, 0.04, 0.3, -2.0, 0.05);
  assert!(clock.omega(1.0).is_nan());
}

#[test]
fn the_generator_allows_roundoff_in_balanced_rows() {
  use stochastic_rs_quant::pricing::regime_switching::RegimeSwitchingModel;
  let q = array![[-0.3, 0.1, 0.2], [0.0, 0.0, 0.0], [1.0, 2.0, -3.0]];
  let regimes = RegimeSwitchingModel::new(q.clone(), array![0.1, 0.0, 0.3], 2);
  assert_eq!(regimes.q_matrix(), q);
  assert_eq!(regimes.initial_state(), 2);
}

#[test]
#[should_panic(expected = "row sum must satisfy")]
fn an_unbalanced_generator_is_rejected() {
  use stochastic_rs_quant::pricing::regime_switching::RegimeSwitchingModel;
  let _ = RegimeSwitchingModel::new(array![[-0.3, 0.1], [1.0, -1.0]], array![0.2, 0.3], 0);
}

#[test]
#[should_panic(expected = "n_steps must satisfy")]
fn the_clock_needs_room_for_the_initial_step() {
  let params = CgmysvParams::new(0.8, 3.0, 4.0, 1.5, 0.04, 0.3, -2.0, 0.05);
  let _ = CgmysvPricer::new(params, 16, usize::MAX, 4);
}

#[test]
#[should_panic(expected = "sigma must satisfy")]
fn invalid_diffusion_parameters_are_checked_before_jump_inputs() {
  let heston = HestonParams::from_array([0.03, 1.4, 0.05, 0.0, -0.75]);
  let _ = HkdeParams::new(heston, -0.2, 0.35, 3.2, 4.1);
}

#[test]
#[should_panic(expected = "sigma_j must satisfy")]
fn bates_rechecks_the_jump_volatility_of_raw_coordinates() {
  let params = SvjParams::from(array![0.03, 1.4, 0.05, 0.6, -0.75, 0.4, -0.15, -0.2]);
  let _ = BatesFourier::new(params);
}

#[test]
fn custom_derivatives_are_inputs_independent_of_finite_differences() {
  use stochastic_rs_quant::pricing::breeden_litzenberger::BreedenLitzenberger;
  use stochastic_rs_quant::pricing::dupire::Dupire;
  let strikes = vec![100.0];
  let density = BreedenLitzenberger::new(strikes.clone(), vec![8.0], 0.0, 1.0, Some(vec![0.02]));
  assert_eq!(
    density.try_density_from_custom_derivatives().unwrap(),
    vec![0.02]
  );
  assert!(density.density()[0].is_nan());

  let mut surface = Dupire::new(
    strikes,
    vec![1.0],
    array![[8.0]],
    0.0,
    0.0,
    1e-10,
    Some(array![[-0.5]]),
    Some(array![[0.02]]),
    Some(array![[4.0]]),
  );
  let vol = surface
    .try_local_vol_surface_from_custom_derivatives()
    .unwrap();
  assert_eq!(vol, array![[0.2]]);
  surface.dc_dt = Some(array![[4.0, 5.0]]);
  assert!(
    surface
      .try_local_vol_surface_from_custom_derivatives()
      .is_err()
  );
}

#[test]
fn kou_does_not_require_a_moment_from_an_inactive_upward_jump_law() {
  use stochastic_rs_quant::pricing::KouFourier;
  use stochastic_rs_quant::pricing::fourier::FourierModelExt;
  use stochastic_rs_quant::traits::ModelPricer;

  for (lambda, p_up) in [(0.8, 0.0), (0.0, 0.3)] {
    let model = |eta1| KouFourier::new(0.2, lambda, p_up, eta1, 7.0);
    let price = |eta1| model(eta1).price_call(100.0, 100.0, 0.03, 0.01, 1.0);
    assert!(price(0.75).is_finite());
    assert_eq!(price(0.75), price(2.5));
    assert_eq!(model(0.75).eta1(), 0.75);
    let a = model(0.75).cumulants(1.0);
    let b = model(2.5).cumulants(1.0);
    assert_eq!((a.c1, a.c2, a.c4), (b.c1, b.c2, b.c4));
  }
}

#[test]
#[should_panic(expected = "eta1 must satisfy")]
fn an_inactive_upward_jump_still_cannot_hit_the_compensator_pole() {
  use stochastic_rs_quant::pricing::KouFourier;
  let _ = KouFourier::new(0.2, 0.8, 0.0, 1.0, 5.0);
}

#[test]
#[should_panic(expected = "eta1 must satisfy")]
fn hkde_keeps_its_strict_rate_domain_when_upward_jumps_are_inactive() {
  let heston = HestonParams::new(0.03, 1.4, 0.05, 0.6, -0.75);
  let _ = HkdeParams::new(heston, 0.8, 0.0, 0.75, 5.0);
}

#[test]
fn replacing_a_checked_input_preserves_independent_settings() {
  use stochastic_rs_quant::curves::NelsonSiegel;
  use stochastic_rs_quant::pricing::CarrMadanPricer;
  use stochastic_rs_quant::pricing::KirkSpreadPricer;

  let curve = NelsonSiegel::new(0.03, -0.02, 0.01, 1.0).with_lambda(2.5);
  assert_eq!(
    (curve.beta0(), curve.beta1(), curve.beta2(), curve.lambda()),
    (0.03, -0.02, 0.01, 2.5)
  );
  let grid = CarrMadanPricer::new(256, 1.75).with_eta(0.125).with_n(512);
  assert_eq!((grid.n(), grid.alpha, grid.eta()), (512, 1.75, 0.125));
  let kirk = KirkSpreadPricer::new(0.3, 0.2, 0.5).with_rho(-1.0);
  assert_eq!((kirk.sigma1(), kirk.sigma2(), kirk.rho()), (0.3, 0.2, -1.0));
}

#[test]
fn replacing_an_input_checks_the_joint_domain() {
  use stochastic_rs_quant::pricing::CgmyFourier;
  use stochastic_rs_quant::pricing::GeometricBasketPricer;

  let cgmy = CgmyFourier::new(0.2, 4.0, 1.0, 0.5);
  assert!(std::panic::catch_unwind(|| cgmy.with_y(0.0)).is_err());

  let basket = GeometricBasketPricer::new(
    array![0.4, 0.6],
    array![0.1, 0.2],
    array![[1.0, -0.5], [-0.5, 1.0]],
  )
  .with_sigma(array![0.3, 0.2]);
  assert_eq!(basket.sigma(), &array![0.3, 0.2]);
  assert_eq!(basket.weights(), &array![0.4, 0.6]);
  assert!(std::panic::catch_unwind(|| basket.with_weights(array![1.0])).is_err());
}

#[test]
fn a_new_volatility_cannot_bypass_the_constructor() {
  use stochastic_rs_quant::pricing::BarrierPricer;
  use stochastic_rs_quant::pricing::BsmCoc;
  use stochastic_rs_quant::pricing::BsmPricer;
  use stochastic_rs_quant::pricing::LookbackPricer;

  let bsm = BsmPricer::new(0.2, BsmCoc::Merton1973);
  assert!(std::panic::catch_unwind(|| bsm.with_sigma(f64::INFINITY)).is_err());
  assert!(std::panic::catch_unwind(|| BarrierPricer::new(0.2).with_sigma(-0.2)).is_err());
  assert!(std::panic::catch_unwind(|| LookbackPricer::new(0.2).with_sigma(-0.2)).is_err());
}
