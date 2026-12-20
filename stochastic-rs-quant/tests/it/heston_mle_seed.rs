use ndarray::array;
use stochastic_rs_quant::calibration::HestonCalibrator;
use stochastic_rs_quant::calibration::HestonMleSeed;
use stochastic_rs_quant::calibration::heston::HestonMleSeedMethod;
use stochastic_rs_stats::heston_nmle_cekf::HestonNmleCekfConfig;

#[test]
fn observed_series_use_nmle_and_the_calibrators_rate_by_default() {
  let seed = HestonMleSeed::new(array![100.0, 101.0], array![0.03, 0.04]);
  assert_eq!(seed.s, array![100.0, 101.0]);
  assert_eq!(seed.v, array![0.03, 0.04]);
  assert_eq!(seed.method, HestonMleSeedMethod::Nmle);
  assert_eq!(seed.r, None);
  assert_eq!(seed.delta, None);
  assert!(seed.nmle_cekf.is_none());
}

#[test]
fn configuring_the_filter_keeps_the_method_explicit() {
  let mut config = HestonNmleCekfConfig::default();
  config.max_iters += 1;
  let max_iters = config.max_iters;
  let seed = HestonMleSeed::new(array![100.0, 101.0], array![0.04])
    .with_method(HestonMleSeedMethod::Pmle)
    .with_nmle_cekf_config(config)
    .with_r(-0.02)
    .with_delta(0.25);
  assert_eq!(seed.method, HestonMleSeedMethod::Pmle);
  let seed = seed.with_method(HestonMleSeedMethod::NmleCekf);
  let cal = HestonCalibrator::new(100.0, 0.03, 0.0, vec![]).with_mle_seed(seed);
  let stored = cal.mle_seed.unwrap();
  assert_eq!(stored.method, HestonMleSeedMethod::NmleCekf);
  assert_eq!(stored.r, Some(-0.02));
  assert_eq!(stored.delta, Some(0.25));
  assert_eq!(stored.nmle_cekf.unwrap().max_iters, max_iters);
}

#[test]
#[should_panic(expected = "seed.r must satisfy")]
fn a_non_finite_drift_is_rejected() {
  let _ = HestonMleSeed::default().with_r(f64::NAN);
}

#[test]
#[should_panic(expected = "seed.delta must satisfy")]
fn a_zero_step_is_rejected() {
  let _ = HestonMleSeed::default().with_delta(0.0);
}

#[test]
#[should_panic(expected = "seed.r must satisfy")]
fn attaching_a_seed_rechecks_edited_fields() {
  let mut seed = HestonMleSeed::new(array![100.0, 101.0], array![0.03, 0.04]);
  seed.r = Some(f64::INFINITY);
  let _ = HestonCalibrator::new(100.0, 0.03, 0.0, vec![]).with_mle_seed(seed);
}
