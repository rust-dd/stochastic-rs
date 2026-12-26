use ndarray::Array1;
use ndarray::array;
use stochastic_rs_stats::heston_nmle_cekf::HestonCekfFilterConfig;
use stochastic_rs_stats::heston_nmle_cekf::HestonNmleCekfParams;
use stochastic_rs_stats::heston_nmle_cekf::filter_heston_cekf;
use stochastic_rs_stats::log_realized_variance_qml::LogRealizedVarianceParameters;
use stochastic_rs_stats::log_realized_variance_qml::filter_log_realized_variance;
use stochastic_rs_stats::realized::HarFit;
use stochastic_rs_stats::realized::HarRv;
use stochastic_rs_stats::realized::har::MONTHLY_LAGS;

#[test]
fn an_external_har_fit_can_forecast_without_refitting() {
  let fit = HarFit::new(0.5, 0.125, 0.25, 0.5, 2.0, 100, 0.75);
  let model = HarRv::from(fit);
  let history = Array1::from_iter((1..=MONTHLY_LAGS).map(|k| k as f64));
  let forecast = model.forecast(history.view()).unwrap();
  assert_eq!(forecast, 0.5 + 0.125 * 22.0 + 0.25 * 20.0 + 0.5 * 11.5);
  assert_eq!(
    (model.fit.rss, model.fit.nobs, model.fit.r_squared),
    (2.0, 100, 0.75)
  );
}

#[test]
fn the_cekf_accepts_caller_supplied_parameters() {
  let params = HestonNmleCekfParams::new(1.5, 0.04, 0.4, -0.5);
  assert_eq!(params, HestonNmleCekfParams::default());
  let prices = array![100.0, 100.5, 100.25];
  let result =
    filter_heston_cekf(prices.view(), params, &HestonCekfFilterConfig::default()).unwrap();
  assert_eq!(result.step_diagnostics.len(), prices.len() - 1);
}

#[test]
fn latent_variance_parameters_reach_the_filter_unchanged() {
  let params = LogRealizedVarianceParameters::new(-2.0, -0.5, 0.25);
  let LogRealizedVarianceParameters { mu, phi, q, .. } = params;
  assert_eq!((mu, phi, q), (-2.0, -0.5, 0.25));
  let rv = array![0.1, 0.12, 0.09];
  let result = filter_log_realized_variance(rv.view(), 8, params).unwrap();
  assert_eq!(result.filtered_log_variance_path.len(), rv.len());
  assert!(result.log_likelihood.is_finite());
}

#[test]
#[should_panic(expected = "phi must satisfy")]
fn the_filter_rechecks_parameters_after_mutation() {
  let mut params = LogRealizedVarianceParameters::new(0.0, 0.5, 0.25);
  params.phi = 1.0;
  let _ = filter_log_realized_variance(array![0.1].view(), 8, params);
}

#[test]
#[should_panic(expected = "q must satisfy")]
fn latent_innovation_variance_must_be_positive() {
  LogRealizedVarianceParameters::new(-2.0, 0.5, 0.0);
}

#[test]
#[should_panic(expected = "rho must satisfy")]
fn the_cekf_constructor_rejects_invalid_correlation() {
  HestonNmleCekfParams::new(1.0, 0.02, 0.35, 1.1);
}
