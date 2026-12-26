use ndarray::array;
use stochastic_rs::copulas::bivariate::independence::Independence;
use stochastic_rs::copulas::gof::gof_cramer_von_mises;
use stochastic_rs::prelude::HypothesisTest;
use stochastic_rs::simd_rng::Deterministic;
use stochastic_rs::stats::normality::jarque_bera::jarque_bera_test;

fn answers<T: HypothesisTest>(result: &T) -> (f64, Option<bool>) {
  (result.statistic(), result.null_rejected())
}

#[test]
fn a_stats_and_a_copula_result_answer_through_one_trait() {
  let skewed = array![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
  let jb = jarque_bera_test(skewed.view(), Default::default()).unwrap();

  // With two rows the opposite ranks attain the smallest bootstrap statistic.
  let ranks = array![[1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0]];
  let gof = gof_cramer_von_mises(
    &Independence::new(),
    ranks.view(),
    Default::default(),
    &Deterministic::new(42),
    |_, _| Ok(()),
  )
  .unwrap();
  assert_eq!(answers(&jb), (jb.statistic, Some(true)));
  assert_eq!(answers(&gof), (gof.statistic, Some(false)));
}
