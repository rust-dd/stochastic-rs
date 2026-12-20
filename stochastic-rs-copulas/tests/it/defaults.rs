//! A constructed copula samples finite pairs, and a clone is a plain value copy.

use stochastic_rs_copulas::BivariateExt;
use stochastic_rs_copulas::bivariate::frank::Frank;
use stochastic_rs_copulas::bivariate::gumbel::Gumbel;
use stochastic_rs_copulas::gof::GofConfig;
use stochastic_rs_core::simd_rng::Deterministic;

#[test]
fn defaults_sample_finite() {
  let frank = Frank::new(6.0);
  let out = frank.sample(16, &Deterministic::new(42)).unwrap();
  assert_eq!(out.nrows(), 16);
  assert!(out.iter().all(|x| x.is_finite()));

  let gumbel = Gumbel::new(2.0);
  let out = gumbel.sample(16, &Deterministic::new(42)).unwrap();
  assert_eq!(out.nrows(), 16);
  assert!(out.iter().all(|x| x.is_finite()));
}

/// `Frank` and `Gumbel` hold no seed state, so a clone draws exactly what the original draws under
/// the same `Deterministic` seed, unlike a `ProcessExt` clone.
#[test]
fn clone_is_a_plain_value_copy() {
  let frank = Frank::new(6.0);
  let cloned = frank.clone();
  assert_eq!(
    frank.sample(16, &Deterministic::new(42)).unwrap(),
    cloned.sample(16, &Deterministic::new(42)).unwrap()
  );

  let gumbel = Gumbel::new(2.0);
  let cloned = gumbel.clone();
  assert_eq!(
    gumbel.sample(16, &Deterministic::new(42)).unwrap(),
    cloned.sample(16, &Deterministic::new(42)).unwrap()
  );
}

#[test]
fn goodness_of_fit_options_can_be_set_independently() {
  let cfg = GofConfig::default();
  assert_eq!((cfg.replications, cfg.alpha), (200, 0.05));
  let smaller = cfg.with_replications(16);
  assert_eq!((smaller.replications, smaller.alpha), (16, 0.05));
  let tuned = smaller.with_alpha(0.1);
  assert_eq!((tuned.replications, tuned.alpha), (16, 0.1));
}

#[test]
#[should_panic(expected = "replications must satisfy `replications > 0`")]
fn goodness_of_fit_requires_bootstrap_draws() {
  let _ = GofConfig::default().with_replications(0);
}

#[test]
#[should_panic(expected = "alpha must satisfy `0.0 < alpha < 1.0`")]
fn goodness_of_fit_requires_a_significance_level_in_the_open_unit_interval() {
  let _ = GofConfig::default().with_alpha(f64::NAN);
}
