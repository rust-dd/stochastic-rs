//! Crate-level test support: the goodness-of-fit and moment helpers the laws' unit tests share.

use ndarray::Array1;
use ndarray::ArrayView1;
use num_complex::Complex64;
use num_traits::ToPrimitive;
use rand::distr::Distribution;
use stochastic_rs_core::simd_rng::Deterministic;
use stochastic_rs_core::simd_rng::SimdRng;
use stochastic_rs_stats::goodness_of_fit::chi_square::ChiSquareGofConfig;
use stochastic_rs_stats::goodness_of_fit::chi_square::bin_observed;
use stochastic_rs_stats::goodness_of_fit::chi_square::chi_square_gof_test;
use stochastic_rs_stats::goodness_of_fit::chi_square::pool_integer_bins;
use stochastic_rs_stats::goodness_of_fit::kolmogorov_smirnov::KolmogorovSmirnovConfig;
use stochastic_rs_stats::goodness_of_fit::kolmogorov_smirnov::kolmogorov_smirnov_test;

pub(crate) fn holds(got: f64, want: f64, rel: f64) -> bool {
  if want == 0.0 || want.is_infinite() {
    return got == want;
  }
  (got - want).abs() <= (rel * want.abs()).max(f64::from_bits(1))
}

/// Best KS p-value of 20 000 honest `Distribution::sample` draws over three seeds, so one unlucky
/// seed cannot fail a law.
pub(crate) fn scalar_ks_best_p<D: Distribution<f64>>(d: &D, cdf: impl Fn(f64) -> f64) -> f64 {
  [2718u64, 999, 42]
    .into_iter()
    .map(|seed| {
      let mut rng = SimdRng::from_seed(seed);
      let xs = (0..20_000).map(|_| d.sample(&mut rng)).collect::<Vec<_>>();
      kolmogorov_smirnov_test(
        ArrayView1::from(&xs),
        &cdf,
        KolmogorovSmirnovConfig::default(),
      )
      .unwrap()
      .p_value
      .unwrap()
    })
    .fold(0.0_f64, f64::max)
}

/// Best pooled-bin chi-square p-value (Cochran's `min_expected = 5`) of 20 000 honest integer draws
/// over three seeds.
pub(crate) fn scalar_chi_square_best_p<T: ToPrimitive, D: Distribution<T>>(
  d: &D,
  (k_lo, k_hi): (i64, i64),
  cdf: impl Fn(i64) -> f64,
) -> f64 {
  const N: usize = 20_000;
  let (edges, probs) = pool_integer_bins(N as u64, k_lo, k_hi, &cdf, 5.0);
  [2718u64, 999, 42]
    .into_iter()
    .map(|seed| {
      let mut rng = SimdRng::from_seed(seed);
      let xs = (0..N)
        .map(|_| d.sample(&mut rng).to_i64().expect("draw fits i64"))
        .collect::<Vec<_>>();
      let observed = bin_observed(ArrayView1::from(&xs), ArrayView1::from(&edges));
      chi_square_gof_test(
        ArrayView1::from(&observed),
        ArrayView1::from(&probs),
        ChiSquareGofConfig::default(),
      )
      .unwrap()
      .p_value
      .unwrap()
    })
    .fold(0.0_f64, f64::max)
}

pub(crate) fn scalar_draws<D: Distribution<f64>>(d: &D, seed: u64, n: usize) -> Vec<f64> {
  let mut rng = SimdRng::from_seed(seed);
  (0..n).map(|_| d.sample(&mut rng)).collect()
}

pub(crate) fn assert_mean_within(values: &[f64], want: f64, k: f64, what: &str) {
  let n = values.len() as f64;
  let mean = values.iter().sum::<f64>() / n;
  let se = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
  assert!(
    (mean - want).abs() < k * se,
    "{what}: {mean} vs {want}, {} standard errors",
    (mean - want).abs() / se
  );
}

/// Mean, variance and the optional third central moment, each through its influence function so the
/// standard error accounts for the estimated mean.
pub(crate) fn assert_moments_within(
  xs: &[f64],
  mean: f64,
  var: f64,
  m3: Option<f64>,
  k: f64,
  what: &str,
) {
  let n = xs.len() as f64;
  let xbar = xs.iter().sum::<f64>() / n;
  assert_mean_within(xs, mean, k, &format!("{what} mean"));
  let squares = xs.iter().map(|x| (x - xbar).powi(2)).collect::<Vec<_>>();
  assert_mean_within(&squares, var, k, &format!("{what} variance"));
  if let Some(m3) = m3 {
    let m2 = squares.iter().sum::<f64>() / n;
    let cubes = xs
      .iter()
      .map(|x| (x - xbar).powi(3) - 3.0 * m2 * (x - xbar))
      .collect::<Vec<_>>();
    assert_mean_within(&cubes, m3, k, &format!("{what} third central moment"));
  }
}

/// The empirical characteristic function at `u ∈ {0.5, 1, 2}`, real and imaginary parts within 5
/// CLT standard errors of `cf`.
pub(crate) fn assert_ecf_matches(xs: &[f64], cf: impl Fn(f64) -> Complex64, what: &str) {
  for u in [0.5, 1.0, 2.0] {
    let want = cf(u);
    let re = xs.iter().map(|x| (u * x).cos()).collect::<Vec<_>>();
    let im = xs.iter().map(|x| (u * x).sin()).collect::<Vec<_>>();
    assert_mean_within(&re, want.re, 5.0, &format!("{what} Re φ({u})"));
    assert_mean_within(&im, want.im, 5.0, &format!("{what} Im φ({u})"));
  }
}

/// Count both scalar and bulk draws below the reference quantiles. The rank's binomial
/// standard error is independent of the density, even when the law concentrates near α = 1.
pub(crate) fn assert_quantile_ranks(
  law: impl crate::traits::distribution::SimdKernel<Item = f64> + Distribution<f64> + Copy,
  quantiles: [f64; 3],
) {
  use crate::traits::DistributionSampler;

  const N: usize = 100_000;
  let mut rng = SimdRng::from_seed(2718);
  let scalar = Array1::from_shape_simple_fn(N, || law.sample(&mut rng));
  let bulk = law.seeded(&Deterministic::new(42)).sample_n(N);
  for xs in [scalar, bulk] {
    assert!(xs.iter().all(|x| x.is_finite()));
    for (p, q) in [0.1_f64, 0.5, 0.9].into_iter().zip(quantiles) {
      let rank = xs.iter().filter(|&&x| x <= q).count() as f64 / N as f64;
      let se = (p * (1.0 - p) / N as f64).sqrt();
      assert!((rank - p).abs() <= 5.0 * se, "q={q}: rank={rank}, want={p}");
    }
  }
}
