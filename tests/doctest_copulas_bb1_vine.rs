// docs: copulas#bb1--bb7--two-parameter-tail-asymmetry
//! Backs the BB1 / vine-fitting example on the copulas catalog page.

use stochastic_rs::copulas::bivariate::BivariateFamily;
use stochastic_rs::copulas::bivariate::bb1::Bb1;
use stochastic_rs::copulas::gof::GofConfig;
use stochastic_rs::copulas::gof::gof_cramer_von_mises;
use stochastic_rs::copulas::gof::pseudo_observations;
use stochastic_rs::copulas::multivariate::fit::SelectionCriterion;
use stochastic_rs::copulas::multivariate::fit::VineStructure;
use stochastic_rs::copulas::multivariate::fit::fit_vine;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::traits::BivariateExt;

#[test]
fn bb1_fit_gof_and_vine_selection() {
  // BB1 with lower tail 2^{-1/(θδ)} and upper tail 2 - 2^{1/δ}: asymmetric tails.
  let truth = Bb1::new(0.8, 1.6);
  let tails = truth.tail_dependence().unwrap();
  assert!(tails.lower > 0.5 && tails.upper > 0.4 && tails.lower != tails.upper);
  // Every fit and test runs on pseudo-observations (normalised ranks), as with real data; `uv` is
  // `(2_000, 2)`.
  let uv = pseudo_observations(truth.sample(2_000, &Deterministic::new(42)).unwrap().view());

  // Maximum-likelihood fit of (θ, δ) recovers the generating pair.
  let mut fitted = Bb1::default();
  fitted.fit(uv.view()).unwrap();
  assert!((fitted.theta().unwrap() - 0.8).abs() < 0.25 && (fitted.delta() - 1.6).abs() < 0.25);

  // Parametric-bootstrap Cramér–von Mises test does not reject the true family.
  let gof = gof_cramer_von_mises(
    &fitted,
    uv.view(),
    GofConfig {
      replications: 20,
      alpha: 0.05,
    },
    &Deterministic::new(7),
    |c, x| c.fit(x),
  )
  .unwrap();
  assert!(gof.p_value > 0.05, "p = {}", gof.p_value);

  // A two-column D-vine fit selects a family on the single edge by AIC.
  let fit = fit_vine(
    uv.view(),
    VineStructure::DVine,
    BivariateFamily::VINE_CANDIDATES,
    SelectionCriterion::Aic,
  )
  .unwrap();
  assert_eq!(fit.families.len(), 1);
  assert!(fit.aic.is_finite() && fit.log_likelihood > 0.0);
}
