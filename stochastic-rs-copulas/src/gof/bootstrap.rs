use ndarray::Array2;
use ndarray::ArrayView2;
use ndarray::parallel::prelude::*;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SeedExt;

use super::GofConfig;
use super::GofResult;
use super::cramer_von_mises_independence;
use super::finite;
use super::rank_columns;
use super::rosenblatt;
use crate::BivariateExt;
use crate::CopulaError;
use crate::bivariate::conditional::check_open;
use crate::bivariate::conditional::check_pairs;

fn observed<C: BivariateExt>(
  copula: &C,
  x: ArrayView2<f64>,
  config: GofConfig,
) -> Result<f64, CopulaError> {
  assert!(
    config.replications > 0,
    "replications must satisfy `replications > 0`, got replications = {:?}",
    config.replications
  );
  assert!(
    config.alpha > 0.0 && config.alpha < 1.0,
    "alpha must satisfy `0.0 < alpha < 1.0`, got alpha = {:?}",
    config.alpha
  );
  check_pairs(x)?;
  check_open(x)?;
  finite(
    cramer_von_mises_independence(rosenblatt(copula, x)?.view()),
    "data",
  )
}

fn result(config: GofConfig, statistic: f64, exceed: usize) -> GofResult {
  let p_value = (exceed + 1) as f64 / (config.replications + 1) as f64;
  GofResult {
    statistic,
    p_value,
    replications: config.replications,
    alpha: config.alpha,
    rejects_null: p_value < config.alpha,
  }
}

#[derive(Default)]
struct Ranks {
  sample: Array2<f64>,
  order: Vec<(u64, usize)>,
}

impl Ranks {
  fn statistic<C: BivariateExt + Clone>(
    &mut self,
    copula: &C,
    raw: ArrayView2<f64>,
    refit: &impl Fn(&mut C, ArrayView2<f64>) -> Result<(), CopulaError>,
  ) -> Result<f64, CopulaError> {
    if self.sample.dim() != raw.dim() {
      self.sample = Array2::zeros(raw.raw_dim());
    }
    rank_columns(raw, &mut self.sample, &mut self.order);
    let mut refitted = copula.clone();
    refit(&mut refitted, self.sample.view())?;
    finite(
      cramer_von_mises_independence(rosenblatt(&refitted, self.sample.view())?.view()),
      "bootstrap",
    )
  }
}

/// Bootstrap Cramér–von Mises test of `copula` on pseudo-observations `x`: `MarginalOnBoundary` at
/// a 0 or 1, `Numerical` on a non-finite statistic; asserts `0 < alpha < 1`, `replications > 0`.
pub fn gof_cramer_von_mises<C: BivariateExt + Clone, S: SeedExt>(
  copula: &C,
  x: ArrayView2<f64>,
  config: GofConfig,
  seed: &S,
  refit: impl Fn(&mut C, ArrayView2<f64>) -> Result<(), CopulaError>,
) -> Result<GofResult, CopulaError> {
  let statistic = observed(copula, x, config)?;
  let mut ranks = Ranks::default();
  let mut exceed = 0;
  for _ in 0..config.replications {
    let raw = copula.sample(x.nrows(), seed)?;
    exceed += usize::from(ranks.statistic(copula, raw.view(), &refit)? >= statistic);
  }
  Ok(result(config, statistic, exceed))
}

/// As [`gof_cramer_von_mises`] with a fresh deterministic seed and independent refits.
/// Refits may run out of order. The first error in draw order wins. The same preconditions apply.
pub fn gof_cramer_von_mises_parallel<C: BivariateExt + Clone + Sync>(
  copula: &C,
  x: ArrayView2<f64>,
  config: GofConfig,
  seed: u64,
  refit: impl Fn(&mut C, ArrayView2<f64>) -> Result<(), CopulaError> + Sync,
) -> Result<GofResult, CopulaError> {
  let seed = Deterministic::new(seed);
  if config.replications < 4 || x.nrows().saturating_mul(config.replications) < 1024 {
    return gof_cramer_von_mises(copula, x, config, &seed, refit);
  }
  let statistic = observed(copula, x, config)?;
  let mut exceed = 0;
  // Sampling stays serial because a family can consume more than one stream per draw.
  const BATCH: usize = 16;
  let mut batch = Vec::with_capacity(BATCH);
  let mut scores = Vec::with_capacity(BATCH);
  for start in (0..config.replications).step_by(BATCH) {
    for _ in 0..(config.replications - start).min(BATCH) {
      let draw = copula.sample(x.nrows(), &seed);
      let failed = draw.is_err();
      batch.push(draw);
      if failed {
        break;
      }
    }
    batch
      .par_iter()
      .map_init(Ranks::default, |ranks, draw| {
        let raw = draw.as_ref().map_err(Clone::clone)?;
        ranks.statistic(copula, raw.view(), &refit)
      })
      .collect_into_vec(&mut scores);
    batch.clear();
    for score in scores.drain(..) {
      exceed += usize::from(score? >= statistic);
    }
  }
  Ok(result(config, statistic, exceed))
}

#[cfg(test)]
mod tests {
  use std::cell::Cell;

  use ndarray::s;

  use super::*;
  use crate::bivariate::clayton::Clayton;
  use crate::gof::pseudo_observations;

  #[test]
  fn empirical_counts_include_ties_in_both_columns_in_input_order() {
    for n in [0, 1, 23, 255, 256, 257, 601] {
      let x = Array2::from_shape_fn((n, 4), |(i, j)| ((37 * i + j) % (9 + j)) as f64 / 12.0);
      let r = x.slice(s![..;-1, ..;2]);
      let mut expected = 0.0;
      for row in r.rows() {
        let count = r
          .rows()
          .into_iter()
          .filter(|p| p[0] <= row[0] && p[1] <= row[1])
          .count();
        expected += (count as f64 / n as f64 - row[0] * row[1]).powi(2);
      }
      assert_eq!(
        cramer_von_mises_independence(r).to_bits(),
        expected.to_bits()
      );
    }
  }

  #[test]
  fn independent_refits_match_the_advancing_stream_across_partial_batches() {
    let c = Clayton::new(1.7);
    let x = pseudo_observations(c.sample(257, &Deterministic::new(17)).unwrap().view());
    for replications in [1, 15, 16, 17, 35] {
      let config = GofConfig {
        replications,
        alpha: 0.2,
      };
      let seq = gof_cramer_von_mises(&c, x.view(), config, &Deterministic::new(3), |m, r| {
        m.fit(r)
      })
      .unwrap();
      let par = gof_cramer_von_mises_parallel(&c, x.view(), config, 3, |m, r| m.fit(r)).unwrap();
      assert_eq!(seq, par);
    }
  }

  #[test]
  fn the_first_failed_refit_wins_and_serial_callbacks_stop_there() {
    let c = Clayton::new(1.7);
    let x = pseudo_observations(c.sample(55, &Deterministic::new(4)).unwrap().view());
    let config = GofConfig {
      replications: 31,
      alpha: 0.05,
    };
    let calls = Cell::new(0);
    let fail =
      |sample: ArrayView2<f64>| Err(CopulaError::Numerical(format!("{:?}", sample.column(0))));
    let seq = gof_cramer_von_mises(&c, x.view(), config, &Deterministic::new(14), |_, r| {
      calls.set(calls.get() + 1);
      fail(r)
    });
    let par = gof_cramer_von_mises_parallel(&c, x.view(), config, 14, |_, r| fail(r));
    assert_eq!(calls.get(), 1);
    assert_eq!(seq.unwrap_err(), par.unwrap_err());
  }
}
