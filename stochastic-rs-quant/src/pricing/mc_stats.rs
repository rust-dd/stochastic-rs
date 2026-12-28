//! Input checks, draws and standard errors shared by the Monte Carlo pricers.

use ndarray::Array2;
use ndarray::ArrayView2;
use rayon::prelude::*;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::linalg::spd_cholesky_lower;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::mc::McEstimate;

use crate::QuantError;
use crate::error::check_grid_shape;

/// The Cholesky solver reads only the lower triangle. Check both halves before factoring.
pub(super) fn correlation_factor(
  rho: ArrayView2<'_, f64>,
  assets: usize,
  lengths: &[(&'static str, usize)],
) -> Result<Array2<f64>, QuantError> {
  const WHAT: &str = "the correlation matrix rho";

  check_grid_shape(
    ["rho rows, one per asset", "rho columns, one per asset"],
    (assets, assets),
    rho.dim(),
  )?;
  if assets == 0 {
    return Err(QuantError::invalid(WHAT, "at least one asset is required"));
  }
  for &(what, got) in lengths {
    if got != assets {
      return Err(QuantError::DimensionMismatch {
        what,
        expected: assets,
        got,
      });
    }
  }
  for i in 0..assets {
    let diagonal = rho[[i, i]];
    if !diagonal.is_finite() || (diagonal - 1.0).abs() > 1e-12 {
      return Err(QuantError::invalid(
        WHAT,
        format!("expected a unit diagonal, got rho[{i}, {i}] = {diagonal}"),
      ));
    }
    for j in 0..i {
      let (lower, upper) = (rho[[i, j]], rho[[j, i]]);
      if !lower.is_finite() || !upper.is_finite() || (lower - upper).abs() > 1e-12 {
        return Err(QuantError::invalid(
          WHAT,
          format!(
            "expected finite symmetric entries, got rho[{i}, {j}] = {lower}, rho[{j}, {i}] = {upper}"
          ),
        ));
      }
    }
  }
  spd_cholesky_lower(rho).ok_or(QuantError::NotPositiveDefinite { what: WHAT })
}

/// Paths per chunk, a constant rather than the thread count, so the bits ignore the pool.
const CHUNK: usize = 256;

/// The estimate of `n` payoffs: chunks summed in parallel and folded in order, so one seed gives
/// one value on any pool; `scale` (a discount, a notional) multiplies both moments.
#[cfg(test)]
fn par_estimate(
  n: usize,
  scale: f64,
  payoff: impl Fn(usize) -> f64 + Sync + Send,
) -> McEstimate<f64> {
  par_estimate_with(n, scale, || (), |_, i| payoff(i))
}

pub(crate) fn par_estimate_with<W>(
  n: usize,
  scale: f64,
  init: impl Fn() -> W + Sync,
  payoff: impl Fn(&mut W, usize) -> f64 + Sync,
) -> McEstimate<f64> {
  let sums = moments(n, (-0.0, -0.0), init, payoff);
  estimate(n, scale, sums)
}

fn moments<W>(
  n: usize,
  start: (f64, f64),
  init: impl Fn() -> W + Sync,
  payoff: impl Fn(&mut W, usize) -> f64 + Sync,
) -> (f64, f64) {
  let add = |(sum, sum_sq): (f64, f64), (s, q): (f64, f64)| (sum + s, sum_sq + q);
  let partials = (0..n.div_ceil(CHUNK))
    .into_par_iter()
    .map(|chunk| {
      let mut work = init();
      (chunk * CHUNK..n.min((chunk + 1) * CHUNK))
        .map(|i| payoff(&mut work, i))
        .fold((-0.0, -0.0), |acc, y| add(acc, (y, y * y)))
    })
    .collect::<Vec<_>>();
  partials.into_iter().fold(start, add)
}

#[inline]
pub(crate) fn par_estimate_normals(
  n: usize,
  dim: usize,
  scale: f64,
  seed: &impl SeedExt,
  payoff: impl Fn(&[f64]) -> f64 + Sync,
) -> McEstimate<f64> {
  let mut normal = SimdNormal::new(0.0, 1.0).seeded(&seed.clone());
  // Target 2 MiB of normals, retaining at least one full chunk on wide paths.
  let chunks = ((1 << 18) / dim.max(1) / CHUNK).max(1);
  par_estimate_draws(n, dim, chunks, scale, |out| normal.fill_slice(out), payoff)
}

/// Draw in stream order and parallelise payoffs. Only the last batch may end inside a chunk.
#[inline]
pub(crate) fn par_estimate_draws(
  n: usize,
  dim: usize,
  chunks: usize,
  scale: f64,
  mut fill: impl FnMut(&mut [f64]) + Send,
  payoff: impl Fn(&[f64]) -> f64 + Sync,
) -> McEstimate<f64> {
  let overlap = chunks >= 2 && n >= CHUNK * (chunks + 1) && rayon::current_num_threads() > 1;
  let batch = CHUNK * if overlap { chunks / 2 } else { chunks.max(1) };
  // A short final normal fill switches to scalar draws. Keep it with the preceding batch.
  let take = |left| if left < batch + CHUNK { left } else { batch };
  let reduce = |count, sums, block: &[f64]| {
    moments(
      count,
      sums,
      || (),
      |_, i| payoff(&block[i * dim..(i + 1) * dim]),
    )
  };
  let mut draws = ndarray::Array1::zeros(n.min(batch + CHUNK - 1) * dim);
  let mut spare = overlap.then(|| ndarray::Array1::zeros(draws.len()));
  let mut count = take(n);
  let mut sums = (-0.0, -0.0);
  let mut left = n - count;
  if count > 0 {
    fill(&mut draws.as_slice_mut().unwrap()[..count * dim]);
  }
  while left > 0 {
    let next = take(left);
    if let Some(spare) = &mut spare {
      // Only the producer touches the RNG. The consumer folds one complete batch at a time.
      let (_, done) = rayon::join(
        || fill(&mut spare.as_slice_mut().unwrap()[..next * dim]),
        || reduce(count, sums, draws.as_slice().unwrap()),
      );
      sums = done;
      std::mem::swap(&mut draws, spare);
    } else {
      sums = reduce(count, sums, draws.as_slice().unwrap());
      fill(&mut draws.as_slice_mut().unwrap()[..next * dim]);
    }
    left -= next;
    count = next;
  }
  estimate(n, scale, reduce(count, sums, draws.as_slice().unwrap()))
}

fn estimate(n: usize, scale: f64, (sum, sum_sq): (f64, f64)) -> McEstimate<f64> {
  McEstimate::new(
    scale * sum / n as f64,
    scale.abs() * std_err_from_sums(sum, sum_sq, n),
    n,
  )
}

/// Whether a Monte Carlo query has no price: a NaN coordinate, `tau < 0`, or one of `positive` (the
/// spots, and a strike the payoff needs positive) that is not positive before expiry.
pub(crate) fn off_domain(positive: &[f64], others: &[f64], tau: f64) -> bool {
  let nan = positive.iter().chain(others).any(|x| x.is_nan()) || tau.is_nan();
  nan || tau < 0.0 || (tau > 0.0 && positive.iter().any(|&x| x <= 0.0))
}

/// The estimate of a query no path is simulated for: exact for a number, NaN for a NaN.
pub(crate) fn pathless(mean: f64) -> McEstimate<f64> {
  McEstimate::new(mean, 0.0 * mean, 0)
}

/// Undiscounted `sqrt(((sum_sq − sum²/n)/(n − 1))/n)` (Glasserman 2003, §1.1): NaN for a NaN sum or
/// `n < 2`, a cancellation's tiny negative variance floored at zero.
pub(crate) fn std_err_from_sums(sum: f64, sum_sq: f64, n: usize) -> f64 {
  if n < 2 {
    return f64::NAN;
  }
  let nf = n as f64;
  let var = (sum_sq - sum * sum / nf) / (nf - 1.0);
  if var.is_nan() {
    return f64::NAN;
  }
  (var.max(0.0) / nf).sqrt()
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  #[test]
  fn batched_normals_match_one_fill_including_the_next_draw() {
    let stream = || SimdNormal::<f64>::new(0.0, 1.0).seeded(&Deterministic::new(4));
    let payoff = |row: &[f64]| row.iter().sum::<f64>().max(0.0);
    for dim in [1, 2, 3, 8, 63] {
      for n in [0, 1, 15, 257, 8191, 8192, 8193, 8447, 8448, 16387] {
        let (mut full, mut split) = (stream(), stream());
        let mut draws = ndarray::Array1::zeros(n * dim);
        full.fill_slice(draws.as_slice_mut().unwrap());
        let z = draws.as_slice().unwrap();
        let want = par_estimate(n, 0.98, |i| payoff(&z[i * dim..(i + 1) * dim]));
        let got = par_estimate_draws(n, dim, 32, 0.98, |out| split.fill_slice(out), payoff);
        let bits = |e: McEstimate<f64>| (e.mean.to_bits(), e.std_err.to_bits(), e.n_samples);
        assert_eq!(bits(got), bits(want), "{n} paths × {dim} assets");
        assert_eq!(split.sample(), full.sample(), "{n} paths × {dim} assets");
      }
    }
  }

  #[test]
  fn overlapping_odd_batches_match_a_single_worker_at_partial_chunk_boundaries() {
    let run = |threads| {
      rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
          let mut rng = SimdNormal::new(0.0, 1.0).seeded(&Deterministic::new(91));
          [1, 3, 5, 12].map(|chunks| {
            [2049, 4095, 4096, 4097].map(|n| {
              let estimate = par_estimate_draws(
                n,
                65,
                chunks,
                1.0,
                |z| rng.fill_slice(z),
                |row| row.iter().sum(),
              );
              (
                estimate.mean.to_bits(),
                estimate.std_err.to_bits(),
                rng.sample().to_bits(),
              )
            })
          })
        })
    };
    assert_eq!(run(1), run(4));
  }

  /// Cross-checked against the two-pass definition on the same data.
  #[test]
  fn matches_the_two_pass_definition() {
    let xs = [1.0_f64, 2.0, 4.0, 8.0, 16.0];
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let want = (var / n).sqrt();
    let sum = xs.iter().sum::<f64>();
    let sum_sq = xs.iter().map(|x| x * x).sum::<f64>();
    let got = std_err_from_sums(sum, sum_sq, xs.len());
    assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
  }

  #[test]
  fn a_poisoned_sum_stays_nan() {
    assert!(std_err_from_sums(f64::NAN, 1.0, 10).is_nan());
    assert!(std_err_from_sums(1.0, f64::NAN, 10).is_nan());
  }

  #[test]
  fn fewer_than_two_samples_have_no_estimate() {
    assert!(std_err_from_sums(1.0, 1.0, 1).is_nan());
  }

  /// Identical samples cancel to a tiny negative variance in floating
  /// point; the floor keeps the error at exactly zero.
  #[test]
  fn constant_payoffs_report_zero_error() {
    let sum = 0.1_f64 * 3.0;
    let sum_sq = 0.1_f64 * 0.1 * 3.0;
    assert_eq!(std_err_from_sums(sum, sum_sq, 3), 0.0);
  }

  #[test]
  fn the_chunks_fold_in_order_on_every_pool() {
    let n = 5 * CHUNK + 17;
    let payoff = |i: usize| (i as f64 * 0.618_033_988_749_895).fract() - 0.25;
    let (mut sum, mut sum_sq) = (-0.0, -0.0);
    for start in (0..n).step_by(CHUNK) {
      let chunk = (start..n.min(start + CHUNK)).map(payoff);
      let (s, q) = chunk.fold((-0.0, -0.0), |(s, q), y| (s + y, q + y * y));
      (sum, sum_sq) = (sum + s, sum_sq + q);
    }
    let want = (
      2.0 * sum / n as f64,
      2.0 * std_err_from_sums(sum, sum_sq, n),
    );
    let bits = |e: McEstimate<f64>| (e.mean.to_bits(), e.std_err.to_bits());
    for threads in [1, 4] {
      let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
      let got = pool.install(|| par_estimate(n, 2.0, payoff));
      assert_eq!(
        bits(got),
        (want.0.to_bits(), want.1.to_bits()),
        "{threads} threads"
      );
    }
    let got = par_estimate(n, 2.0, payoff);
    assert_eq!(
      bits(got),
      (want.0.to_bits(), want.1.to_bits()),
      "the global pool"
    );
  }
}
