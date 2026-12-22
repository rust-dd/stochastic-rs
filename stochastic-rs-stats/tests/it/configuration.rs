use ndarray::array;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_stats::garch::GarchKind;
use stochastic_rs_stats::garch::GarchSpec;
use stochastic_rs_stats::garch::MeanSpec;
use stochastic_rs_stats::garch::fit_garch;
use stochastic_rs_stats::heston_nmle_cekf::HestonCekfConsistencyBounds;
use stochastic_rs_stats::heston_nmle_cekf::HestonCekfCorrection;
use stochastic_rs_stats::heston_nmle_cekf::HestonCekfFilterConfig;
use stochastic_rs_stats::heston_nmle_cekf::HestonNmleCekfConfig;
use stochastic_rs_stats::heston_nmle_cekf::HestonNmleCekfCorrection;
use stochastic_rs_stats::normality::shapiro_francia::ShapiroFranciaConfig;
use stochastic_rs_stats::normality::shapiro_francia::shapiro_francia_test;
use stochastic_rs_stats::spectral::PeriodogramConfig;
use stochastic_rs_stats::spectral::SpectrumSearchConfig;
use stochastic_rs_stats::spectral::periodogram_fft;
use stochastic_rs_stats::stationarity::Trend;
use stochastic_rs_stats::stationarity::leybourne_mccabe::LeybourneMcCabeConfig;

#[test]
fn clearing_the_fft_size_restores_automatic_padding() {
  let signal = array![1., 5., 3., 1., 2.];
  let periodogram = PeriodogramConfig::default()
    .with_sampling_rate(16.0)
    .with_nfft(Some(32));
  let search = SpectrumSearchConfig::default().with_periodogram(periodogram);
  let fixed = periodogram_fft(signal.view(), search.periodogram).unwrap();
  let automatic = periodogram_fft(signal.view(), periodogram.with_nfft(None)).unwrap();
  assert_eq!((fixed.nfft, fixed.resolution_hz), (32, 0.5));
  assert_eq!((automatic.nfft, automatic.resolution_hz), (8, 2.0));
}

#[test]
fn a_bootstrap_seed_survives_changes_to_the_test_level() {
  let sample = array![-1.3, -0.5, -0.3, 0., 0.1, 0.3, 0.5, 1.4];
  let config = ShapiroFranciaConfig::default()
    .with_bootstrap_seed(Deterministic::new(9_871))
    .with_bootstrap_samples(64);
  let first = shapiro_francia_test(sample.view(), config.clone()).unwrap();
  let changed = config.clone().with_alpha(0.1);
  let second = shapiro_francia_test(sample.view(), changed.clone()).unwrap();
  assert_eq!(
    (changed.bootstrap_seed.current(), changed.bootstrap_samples),
    (9_871, 64)
  );
  assert_eq!((config.alpha, changed.alpha), (0.05, 0.1));
  assert_eq!(first.p_value, second.p_value);
}

#[test]
fn changing_bootstrap_sources_retains_every_other_setting() {
  let normality = ShapiroFranciaConfig::default()
    .with_alpha(0.1)
    .with_bootstrap_samples(17)
    .with_bootstrap_seed(Unseeded);
  assert_eq!((normality.alpha, normality.bootstrap_samples), (0.1, 17));
  let stationarity = LeybourneMcCabeConfig::default()
    .with_trend(Trend::ConstantTrend)
    .with_ar_lags(2)
    .with_alpha(0.01)
    .with_bootstrap_samples(31)
    .with_bootstrap_seed(Unseeded)
    .with_bootstrap_seed(Deterministic::new(7));
  assert_eq!(
    (stationarity.trend, stationarity.ar_lags),
    (Trend::ConstantTrend, 2)
  );
  assert_eq!(
    (stationarity.alpha, stationarity.bootstrap_samples),
    (0.01, 31)
  );
  assert_eq!(stationarity.bootstrap_seed.current(), 7);
}

#[test]
fn changing_the_garch_family_retains_orders_and_mean() {
  let spec = GarchSpec::garch(1, 1)
    .with_mean(MeanSpec::Zero)
    .with_p(2)
    .with_q(0)
    .with_kind(GarchKind::GjrGarch);
  assert_eq!(spec, GarchSpec::gjr(2, 0).with_mean(MeanSpec::Zero));
  assert_eq!(
    spec.with_kind(GarchKind::Egarch),
    GarchSpec::egarch(2, 0).with_mean(MeanSpec::Zero)
  );
}

#[test]
fn both_cekf_entry_points_accept_the_same_prior_bounds() {
  let bounds = HestonCekfConsistencyBounds::new(1.0, 0.2, 0.5).with_max_abs_sigma(0.8);
  let filter =
    HestonCekfFilterConfig::default().with_correction(HestonCekfCorrection::Consistent { bounds });
  let batch =
    HestonNmleCekfConfig::default().with_correction(HestonNmleCekfCorrection::PriorBounds(bounds));
  assert_eq!(
    (
      bounds.max_abs_state_transition,
      bounds.max_abs_kappa_theta,
      bounds.max_abs_sigma
    ),
    (1.0, 0.2, 0.8)
  );
  assert_eq!(
    filter.correction,
    HestonCekfCorrection::Consistent { bounds }
  );
  assert_eq!(
    batch.correction,
    HestonNmleCekfCorrection::PriorBounds(bounds)
  );
}

#[test]
#[should_panic(expected = "max_abs_sigma must satisfy `max_abs_sigma >= 0.0`")]
fn negative_prior_bounds_are_rejected() {
  let _ = HestonCekfConsistencyBounds::new(1.0, 0.2, -0.1);
}

#[test]
#[should_panic(expected = "p must satisfy `p >= 1`")]
fn the_fit_checks_the_shock_order_after_a_change() {
  let spec = GarchSpec::egarch(1, 0).with_p(0);
  let _ = fit_garch(array![1., 2.].view(), spec);
}

#[test]
#[should_panic(expected = "param_damping must satisfy `0.0 <= param_damping <= 1.0`")]
fn the_weight_of_a_cekf_refit_cannot_exceed_one() {
  let _ = HestonNmleCekfConfig::default().with_param_damping(1.1);
}
