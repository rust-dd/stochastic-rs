//! Stratified standard normals, one uniform per stratum, each column of a sample on its own.
//!
//! $$
//! Z_k = \Phi^{-1}\\!\left(\frac{k-1+U_k}{K}\right),\quad
//! U_k\sim\mathrm{Unif}(0,1),\\;k=1,\dots,K
//! $$
//!
//! In multiple dimensions, independently permute each additional column's strata. Matching
//! ranks across columns would give them nearly perfect positive correlation.
//!
//! Reference: Glasserman (2003), Springer, §4.3, DOI 10.1007/978-0-387-21617-1

use ndarray::Array1;
use ndarray::Array2;
use rand::RngExt;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::derive_fork_seed;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::special::ndtri;
use stochastic_rs_distributions::uniform::SimdUniform;

use super::McEstimate;
use super::Welford;
use super::estimate_from_samples;
use crate::traits::FloatExt;

/// `n` standard normals, `Φ⁻¹` of one uniform from `seed` in each of `n` equal strata of `[0, 1]`.
pub fn stratified_normals_1d<T: FloatExt, S: SeedExt>(n: usize, seed: &S) -> Array1<T> {
  let mut uniform = SimdUniform::<f64>::new(0.0, 1.0).seeded(seed);
  let u = uniform.sample_n(n);
  Array1::from_iter(strata(u.as_slice().expect("contiguous uniforms")))
}

/// Use `f64` for `k + u` since `f32` would retain only seven bits of `u` at k = 10⁵.
fn strata<T: FloatExt>(values: &[f64]) -> impl Iterator<Item = T> + '_ {
  let n = values.len() as f64;
  values
    .iter()
    .enumerate()
    .map(move |(k, &u)| stratum(k, u, n))
}

#[inline]
fn stratum<T: FloatExt>(k: usize, u: f64, n: f64) -> T {
  let p = (k as f64 + u) / n;
  T::from_f64_fast(ndtri(p.clamp(1e-10, 1.0 - 1e-10)))
}

// A Feistel permutation of the next power of four. Each round is reversible because the
// unchanged half determines the update to the other half. Cycle walking restricts the result
// to [0, n). The final independent rotation makes each row uniform even for small n.
#[derive(Default)]
struct Order {
  half: u32,
  keys: [u64; 6],
  rotation: usize,
  n: usize,
}

impl Order {
  fn index(&self, i: usize) -> usize {
    if self.half == 0 {
      return i;
    }
    let mask = (1 << self.half) - 1;
    let (mut left, mut right) = (i >> self.half, i & mask);
    loop {
      for key in self.keys {
        let update = derive_fork_seed(key, right as u64) as usize & mask;
        (left, right) = (right, left ^ update);
      }
      let rank = (left << self.half) | right;
      if rank < self.n {
        return (rank + self.rotation) % self.n;
      }
    }
  }
}

fn orders(n: usize, dim: usize, seed: &impl SeedExt) -> impl Iterator<Item = Order> {
  let mut rng = (dim > 1 && n > 1).then(|| seed.rng());
  (0..dim).map(move |j| {
    if j != 0
      && let Some(rng) = &mut rng
    {
      return Order {
        half: (n - 1).ilog2() / 2 + 1,
        keys: rng.random(),
        rotation: rng.random_range(0..n),
        n,
      };
    }
    Order::default()
  })
}

/// `(n_samples, dim)` standard normals. The first column is in stratum order. Each additional
/// column visits every stratum once in a separately randomized order.
pub fn stratified_normals<T: FloatExt, S: SeedExt>(
  n_samples: usize,
  dim: usize,
  seed: &S,
) -> Array2<T> {
  let mut uniform = SimdUniform::<f64>::new(0.0, 1.0).seeded(seed);
  let mut out = Array2::<T>::zeros((n_samples, dim));
  let mut scratch = Array1::zeros(n_samples);
  let values = scratch.as_slice_mut().expect("contiguous uniforms");
  for (mut col, order) in out
    .columns_mut()
    .into_iter()
    .zip(orders(n_samples, dim, seed))
  {
    uniform.fill_slice(values);
    for (i, (dst, &u)) in col.iter_mut().zip(values.iter()).enumerate() {
      *dst = stratum(order.index(i), u, n_samples as f64);
    }
  }
  out
}

/// The mean of `payoff` over [`stratified_normals`] from `seed`. The reported standard error
/// uses sample dispersion. Use independent replicates to measure uncertainty across designs.
pub fn estimate<T, F, S>(n_paths: usize, dim: usize, payoff: F, seed: &S) -> McEstimate<T>
where
  T: FloatExt,
  F: Fn(&Array1<T>) -> T,
  S: SeedExt,
{
  if n_paths >= 1024 && dim > 0 {
    return estimate_blocks(n_paths, dim, payoff, seed);
  }
  let samples = stratified_normals::<T, S>(n_paths, dim, seed);

  let mut draw = Array1::zeros(dim);
  estimate_from_samples(samples.rows().into_iter().map(|row| {
    draw.assign(&row);
    payoff(&draw)
  }))
}

fn estimate_blocks<T: FloatExt, S: SeedExt>(
  n: usize,
  dim: usize,
  payoff: impl Fn(&Array1<T>) -> T,
  seed: &S,
) -> McEstimate<T> {
  const BLOCK: usize = 128;
  // All interior boundaries are SIMD-aligned. Keep the last 128..255 draws on the bulk path.
  let blocks = (0..n / BLOCK).map(|i| {
    let start = i * BLOCK;
    let left = n - start;
    (start, if left < 2 * BLOCK { left } else { BLOCK })
  });
  let mut stream = SimdUniform::<f64>::unit().seeded(seed);
  let mut uniforms = [0.0; 2 * BLOCK];
  let mut draw = Array1::zeros(dim);
  let mut acc = Welford::default();
  if dim == 1 {
    for (start, len) in blocks {
      stream.fill_slice(&mut uniforms[..len]);
      for (i, &u) in uniforms[..len].iter().enumerate() {
        draw[0] = stratum(start + i, u, n as f64);
        acc.push(payoff(&draw));
      }
    }
    return McEstimate::from(&acc);
  }

  // Snapshot each column's start in the original single stream before visiting rows by block.
  let mut columns = Vec::with_capacity(dim);
  for (j, order) in orders(n, dim, seed).enumerate() {
    columns.push((stream.clone(), order));
    if j + 1 < dim {
      for (_, len) in blocks.clone() {
        stream.fill_slice(&mut uniforms[..len]);
      }
    }
  }
  let mut tile = Array2::zeros((2 * BLOCK, dim));
  for (start, len) in blocks {
    for ((stream, order), mut col) in columns.iter_mut().zip(tile.columns_mut()) {
      stream.fill_slice(&mut uniforms[..len]);
      for (i, (dst, &u)) in col.iter_mut().zip(&uniforms[..len]).enumerate() {
        *dst = stratum(order.index(start + i), u, n as f64);
      }
    }
    for row in tile.rows().into_iter().take(len) {
      draw.assign(&row);
      acc.push(payoff(&draw));
    }
  }
  McEstimate::from(&acc)
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  /// Stratified normals should have mean ≈ 0 and variance ≈ 1.
  #[test]
  fn stratified_normals_have_correct_moments() {
    let n = 10_000;
    let z = stratified_normals_1d::<f64, _>(n, &Deterministic::new(6));
    let mean = z.sum() / n as f64;
    let var = z.mapv(|x| (x - mean) * (x - mean)).sum() / n as f64;
    assert!(mean.abs() < 0.05, "mean = {mean:.4}");
    assert!((var - 1.0).abs() < 0.1, "var = {var:.4}");
  }

  /// Stratified sampling should give the correct mean for E[exp(Z)].
  #[test]
  fn stratified_estimate_correct() {
    let n = 10_000;
    let dim = 1;
    let payoff = |z: &Array1<f64>| z[0].exp();

    let strat = estimate(n, dim, payoff, &Deterministic::new(7));
    let expected = (0.5_f64).exp();

    assert!(
      (strat.mean - expected).abs() < 3.0 * strat.std_err + 0.02,
      "Stratified mean {:.4} far from expected {expected:.4}",
      strat.mean
    );
  }

  fn check_blocks<T: FloatExt>() {
    for dim in [1, 5] {
      for n in [1023, 1024, 1025, 1039, 1040, 1151, 1152, 8195] {
        let a = Deterministic::new(407);
        let b = a.clone();
        let matrix = stratified_normals::<T, _>(n, dim, &a);
        let index = std::cell::Cell::new(0);
        let result = estimate(
          n,
          dim,
          |draw: &Array1<T>| {
            let i = index.get();
            assert_eq!(draw.view(), matrix.row(i));
            index.set(i + 1);
            draw[0] + draw[dim - 1]
          },
          &b,
        );
        let reference = estimate_from_samples(matrix.rows().into_iter().map(|z| z[0] + z[dim - 1]));
        assert_eq!(index.get(), n);
        assert_eq!(result, reference);
        assert_eq!(a.next_seed(), b.next_seed());
      }
    }
  }

  #[test]
  fn blocked_draws_match_every_stratum_and_column_in_order() {
    check_blocks::<f32>();
    check_blocks::<f64>();
  }

  #[test]
  fn column_orders_are_bijective_on_the_requested_size() {
    for n in [0, 1, 2, 3, 5, 16, 17, 127, 128, 129, 1025] {
      for order in orders(n, 6, &Deterministic::new(77)) {
        let mut cells = (0..n).map(|i| order.index(i)).collect::<Vec<_>>();
        cells.sort_unstable();
        assert_eq!(cells, (0..n).collect::<Vec<_>>());
      }
    }
  }

  #[test]
  fn periodic_payoffs_do_not_lock_together_across_columns() {
    use stochastic_rs_distributions::special::norm_cdf;

    for (n, seed) in [(1024, 197), (8192, 50)] {
      let frequency = n as f64 * std::f64::consts::PI;
      let estimate = estimate(
        n,
        2,
        |z: &Array1<f64>| (frequency * norm_cdf(z[0])).sin() * (frequency * norm_cdf(z[1])).sin(),
        &Deterministic::new(seed),
      );
      // The product has mean zero and variance 1/4 under independent uniforms.
      assert!(estimate.mean.abs() < 3. / (n as f64).sqrt(), "{estimate:?}");
    }
  }

  #[test]
  fn independent_coordinates_cover_both_signs_and_each_stratum() {
    for n in [1022, 1024, 8192] {
      let seed = || Deterministic::new(42);
      let est = estimate(n, 2, |z: &Array1<f64>| f64::from(z[0] * z[1] < 0.), &seed());
      assert!((est.mean - 0.5).abs() < 0.08, "{n}: {est:?}");
      let draws = stratified_normals::<f64, _>(n, 2, &seed());
      let product = draws.column(0).dot(&draws.column(1)) / n as f64;
      assert!(product.abs() < 0.12, "{n}: {product}");
      for col in draws.columns() {
        let mut occupied = vec![false; n];
        for &v in col {
          let cell = (stochastic_rs_distributions::special::norm_cdf(v) * n as f64) as usize;
          assert!(!occupied[cell]);
          occupied[cell] = true;
        }
      }
    }
  }
}
